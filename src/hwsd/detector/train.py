"""Training + evaluation loop for the detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import HandwritingDataset, collect_samples, split_by_writer
from .model import build_detector


@dataclass
class TrainConfig:
    data: str = "data"
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    out: str = "checkpoints/detector.pt"
    num_workers: int = 2
    seed: int = 0


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """True-positive rate at a fixed false-positive rate.

    The metric that matters for this use case: of all REAL handwriting, at most 1%
    gets flagged as AI. Accuracy hides this; a detector can be 95% accurate and
    still accuse 1 in 10 honest students.
    """
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).squeeze(1).cpu())
        ys.append(y)
    y = torch.cat(ys).numpy()
    p = torch.cat(ps).numpy()
    out = {"acc": accuracy_score(y, p > 0.5)}
    if len(np.unique(y)) == 2:  # AUC undefined if the split has one class only
        out["auc"] = roc_auc_score(y, p)
        out["tpr@1%fpr"] = tpr_at_fpr(y, p)
    return out


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples = collect_samples(cfg.data)
    if not samples:
        raise SystemExit(f"No images found under {cfg.data}/real or {cfg.data}/fake")
    train_s, test_s = split_by_writer(samples, seed=cfg.seed)
    print(f"train {len(train_s)} | test {len(test_s)} | device {device}")

    train_dl = DataLoader(HandwritingDataset(train_s, train=True), cfg.batch_size,
                          shuffle=True, num_workers=cfg.num_workers, pin_memory=device == "cuda")
    test_dl = DataLoader(HandwritingDataset(test_s, train=False), cfg.batch_size,
                         num_workers=cfg.num_workers)

    model = build_detector().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Cosine decay: big steps early to adapt ImageNet features, small steps late
    # to settle. No manual LR schedule tuning needed for a baseline.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # Mixed precision roughly halves VRAM and speeds up training on RTX 20-series
    # tensor cores.
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_auc, metrics = -1.0, {}
    for epoch in range(cfg.epochs):
        model.train()
        for x, y in tqdm(train_dl, desc=f"epoch {epoch + 1}/{cfg.epochs}"):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        metrics = evaluate(model, test_dl, device)
        print(f"epoch {epoch + 1}: {metrics}")
        if metrics.get("auc", metrics["acc"]) > best_auc:
            best_auc = metrics.get("auc", metrics["acc"])
            Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), cfg.out)
    return metrics
