"""Run CONSTANT (Le et al., WACV 2026) over a job list. Runs inside CONSTANT's own
Python 3.10 environment, NOT the hwsd venv:

    third_party/CONSTANT/.venv/Scripts/python.exe scripts/constant_driver.py \
        third_party/CONSTANT data/m5_constant/jobs.jsonl data/m5_constant/words

Each job line: {"id": ..., "style": <path to 64 px style crop>, "words": [...]}.
For each job, writes words/<id>/<k>.png (word k) and words/<id>/done.json.
Loads the model once and reuses CONSTANT's own single-style sampling function, so
preprocessing and sampling match the authors' code exactly. Resumable.
"""

import json
import os
import shutil
import sys
from pathlib import Path


def main():
    repo, jobs_path, out_dir = (Path(p).resolve() for p in sys.argv[1:4])
    start_dir = Path.cwd()  # job style paths are relative to where we were launched
    sys.path[:0] = [str(repo), str(repo / "src"), str(repo / "api")]
    os.chdir(repo)  # CONSTANT's configs use paths relative to the repo root

    # The dataset object is only used for its tokenizer vocabulary when generating
    # from a single style image, but its constructor insists on two JSON files.
    for rel in ("data/preprocess/IAM/transcriptions/train.json", "data/preprocess/IAM/writers_dict/train.json"):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text("{}")

    import src.data.tokenizer as tokmod
    import torch
    from cli_tool import DATASET_CONFIGS, test_writer_single_style
    from helpers import get_obj_from_str, initialize_from_config
    from omegaconf import OmegaConf
    from src.data.constant import MAX_LENGTH
    from src.data.tokenizer import Char_Tokenizer

    # eng.txt ends with a newline that gets counted as a 53rd "letter"; the released IAM
    # checkpoint was trained with the 52 letters only (embedding 53 = 52 + PAD).
    tokmod.vocab["base"] = tokmod.vocab["base"].strip()

    cfg = DATASET_CONFIGS["IAM"]
    config = OmegaConf.load(cfg["config_path"])
    dataset = initialize_from_config(config.dataset)
    tok = Char_Tokenizer(max_length=MAX_LENGTH, dset_name=getattr(dataset, "dset_name", "base"))
    if not hasattr(config.text_encoder.params, "input_size"):
        config.text_encoder.params.input_size = tok.vocab_size
    pipe = get_obj_from_str(config.pipeline.target)(
        vae_config=config.vae.pretrained_path, diffusion_config=config.diffusion,
        style_extractor_config=config.style_extractor, text_encoder_config=config.text_encoder)
    pipe.load_state_dict(cfg["ckpt_path"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe.eval()  # CONSTANT's pipeline.eval() returns None, unlike nn.Module.eval()
    pipe = pipe.to(device)
    print(f"CONSTANT loaded on {device}; vocab {len(tok.vocab)}; max len {MAX_LENGTH}", flush=True)

    jobs = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines() if line]
    torch.manual_seed(0)
    for n, job in enumerate(jobs):
        d = out_dir / job["id"]
        if (d / "done.json").exists():
            continue
        # CONSTANT's English vocabulary is letters only: strip punctuation/digits.
        words = ["".join(c for c in w if c in tok.str2idx) for w in job["words"]]
        words = [w for w in words if 0 < len(w) <= MAX_LENGTH]
        if not words:
            words = ["the"]
        tmp = d / "_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        log = test_writer_single_style((start_dir / job["style"]).resolve(), tok, pipe, config, text_corpus=words,
                                       save_dir=tmp, device=device, dataset_name="IAM")
        for k, name in enumerate(log["gen_name"]):
            shutil.move(str(tmp / name), str(d / f"{k:02d}.png"))
        shutil.rmtree(tmp, ignore_errors=True)
        (d / "done.json").write_text(json.dumps({"words": log["text"]}))
        if n % 25 == 0:
            print(f"{n}/{len(jobs)}", flush=True)
    print("CONSTANT_DONE", flush=True)


if __name__ == "__main__":
    main()
