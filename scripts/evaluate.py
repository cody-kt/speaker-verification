"""Evaluate a speaker model on a trial list and report EER and minDCF.

The data root comes from --root, or VOXCELEB_ROOT in the environment or .env.
Example: python scripts/evaluate.py configs/eval_ecapa_pretrained.yaml --limit 20
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from sv.eval.embeddings import EmbedFn, extract_embeddings
from sv.eval.metrics import compute_eer, compute_min_dcf, get_error_rates
from sv.eval.scoring import load_trials, score_trials

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_model(config: dict, device: torch.device) -> EmbedFn:
    """Return a function mapping a (1, samples) waveform to a (1, dim) embedding."""
    if config["type"] != "speechbrain":
        raise ValueError(f"Unknown model type: {config['type']}")

    from speechbrain.inference.speaker import EncoderClassifier  # slow import
    from speechbrain.utils.fetching import FetchConfig

    model = EncoderClassifier.from_hparams(
        config["source"],
        run_opts={"device": str(device)},
        fetch_config=FetchConfig(revision=config["revision"]),  # pinned version
    )
    model.eval()
    return lambda wav: model.encode_batch(wav).squeeze(1)  # (1, 1, dim) -> (1, dim)


def get_commit() -> str:
    """Return the git commit hash, marked '-dirty' if there are uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def main(config_path: Path, limit: int | None = None) -> None:
    """Run the evaluation; command-line arguments override the parameters."""
    load_dotenv(PROJECT_ROOT / ".env")  # existing env vars win
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("config", type=Path, nargs="?", default=config_path,
                        help=f"YAML config (default: {config_path.name})")
    parser.add_argument("--root", default=os.environ.get("VOXCELEB_ROOT"),
                        help="VoxCeleb1 folder (default: VOXCELEB_ROOT)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--limit", type=int, default=limit,
                        help="quick check: score only the first N trials, save nothing")
    args = parser.parse_args()
    if not args.root:
        parser.error("set VOXCELEB_ROOT in .env (see .env.example) or pass --root")
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(config["device"])
    commit = get_commit()  # before the run, so later edits don't affect it

    labels, pairs = load_trials(PROJECT_ROOT / config["trials"])
    labels, pairs = labels[:args.limit], pairs[:args.limit]
    keys = list(dict.fromkeys(key for pair in pairs for key in pair))  # unique, in order

    embed = load_model(config["model"], device)
    embeddings = extract_embeddings(embed, Path(args.root) / config["wav_dir"],
                                    tqdm(keys, desc="Embedding"), device)
    scores = score_trials(embeddings, pairs)

    fpr, fnr, _ = get_error_rates(scores, labels)
    results = {
        "eer_percent": 100 * compute_eer(fpr, fnr),
        "min_dcf": compute_min_dcf(fpr, fnr, **config["min_dcf"]),
        "mean_same": float(scores[labels == 1].mean()),
        "mean_different": float(scores[labels == 0].mean()),
        "trials": len(labels),
        "clips": len(keys),
        "commit": commit,
        "config": config,
    }
    print(json.dumps(results, indent=2))

    if args.limit is None:
        out = args.out / args.config.stem
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n",
                                          encoding="utf-8")
        np.savez(out / "scores.npz", scores=scores, labels=labels)
        print(f"Saved to {out}")


if __name__ == "__main__":
    # Edit these to run without command-line arguments
    main(
        config_path=PROJECT_ROOT / "configs" / "eval_ecapa_pretrained.yaml",
        limit=None,  # first N trials only, or None for all
    )
