"""Training + evaluation loop for the detector."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import HandwritingDataset, collect_presplit, collect_samples, split_by_writer
from .model import build_detector


@dataclass
class TrainConfig:
    data: str = "data"
    epochs: int = 10
    res_aug: float = 0.0  # prob. of random down/up-scaling per training line (both classes)
    photo_aug: float = 0.0  # prob. of simulated print+photo+binarise per training line (both classes)
    photo_grey_aug: float = 0.0  # same capture chain, kept grey (for grey-mode scoring)
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    out: str = "checkpoints/detector.pt"
    metrics_out: str = "outputs/m4/metrics.json"
    num_workers: int = 2
    seed: int = 0
    init: str = ""       # start from these weights instead of ImageNet's
    ema: float = 0.0     # > 0: keep a running average of the weights (e.g. 0.999) and use that as the model


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """True-positive rate at a fixed false-positive rate.

    The metric that matters for this use case: of all REAL handwriting, at most 1%
    gets flagged as AI. Accuracy hides this; a detector can be 95% accurate and
    still accuse 1 in 10 honest students.
    """
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).squeeze(1).float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """Score threshold that flags at most target_fpr of REAL samples.

    Chosen on validation, then applied unchanged to test: picking it on test would
    quietly tune to the test set and overstate how well it works.
    """
    real = np.sort(scores[y_true == 0])
    if real.size == 0:
        return 0.5
    return float(real[min(real.size - 1, int(np.ceil((1 - target_fpr) * real.size)))])


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    y, p = predict(model, loader, device)
    out = {"acc": accuracy_score(y, p > 0.5)}
    if len(np.unique(y)) == 2:  # AUC undefined if the split has one class only
        out["auc"] = roc_auc_score(y, p)
        out["tpr@1%fpr"] = tpr_at_fpr(y, p)
    return out


def _one_thread(_):
    """In a loader worker. OpenCV would otherwise start a thread per core in every worker."""
    import cv2
    cv2.setNumThreads(1)


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root = Path(cfg.data)
    if (root / "train" / "real").exists():
        # M3 layout: model selection on val, one final look at test.
        train_s = collect_presplit(root, "train")
        val_s = collect_presplit(root, "val")
        test_s = collect_presplit(root, "test")
    else:
        samples = collect_samples(cfg.data)
        if not samples:
            raise SystemExit(f"No images found under {cfg.data}")
        train_s, test_s = split_by_writer(samples, seed=cfg.seed)
        val_s = test_s
    print(f"train {len(train_s)} | val {len(val_s)} | test {len(test_s)} | device {device}")

    train_dl = DataLoader(HandwritingDataset(train_s, train=True, res_aug=cfg.res_aug, photo_aug=cfg.photo_aug, photo_grey_aug=cfg.photo_grey_aug), cfg.batch_size,
                          shuffle=True, num_workers=cfg.num_workers, pin_memory=device == "cuda", worker_init_fn=_one_thread,
                          persistent_workers=cfg.num_workers > 0)
    few = min(2, cfg.num_workers)      # the training workers stay alive meanwhile; memory is short on a 16 GB machine
    val_dl = DataLoader(HandwritingDataset(val_s, train=False), cfg.batch_size, num_workers=few, worker_init_fn=_one_thread)
    test_dl = DataLoader(HandwritingDataset(test_s, train=False), cfg.batch_size, num_workers=few, worker_init_fn=_one_thread)

    model = build_detector(pretrained=not cfg.init).to(device)
    if cfg.init:
        model.load_state_dict(torch.load(cfg.init, map_location=device, weights_only=True)); print("starting from", cfg.init)
    avg = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema), use_buffers=True) if cfg.ema else None
    best = avg.module if avg else model      # the network that is evaluated and saved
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
            if avg:
                avg.update_parameters(model)
        sched.step()

        metrics = evaluate(best, val_dl, device)
        print(f"epoch {epoch + 1} val: {metrics}", flush=True)
        if metrics.get("auc", metrics["acc"]) > best_auc:
            best_auc = metrics.get("auc", metrics["acc"])
            Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(best.state_dict(), cfg.out)

    # Final, single evaluation of the best checkpoint on the held-out test writers.
    model.load_state_dict(torch.load(cfg.out, map_location=device, weights_only=True))
    yv, pv = predict(model, val_dl, device)
    thr = threshold_at_fpr(yv, pv, 0.01)
    yt, pt = predict(model, test_dl, device)
    flagged = pt >= thr
    final = {
        "val_auc": float(roc_auc_score(yv, pv)),
        "test_auc": float(roc_auc_score(yt, pt)),
        "test_acc@0.5": float(accuracy_score(yt, pt > 0.5)),
        "threshold_1pct_fpr_from_val": thr,
        "test_fpr_at_that_threshold": float(flagged[yt == 0].mean()),
        "test_tpr_at_that_threshold": float(flagged[yt == 1].mean()),
        "n_train": len(train_s), "n_val": len(val_s), "n_test": len(test_s),
        "epochs": cfg.epochs,
    }
    Path(cfg.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.metrics_out).write_text(json.dumps(final, indent=2))
    np.savez(Path(cfg.metrics_out).with_suffix(".npz"), y_test=yt, p_test=pt,
             paths=np.array([str(s[0]) for s in test_s]))
    print("FINAL", json.dumps(final, indent=2), flush=True)
    return final
