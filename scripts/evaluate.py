"""Evaluate a speaker model on a trial list and report EER and minDCF.

Each run is saved in results/<config>/<commit>/. If that commit already has a run,
its saved results are used instead. Runs with uncommitted changes are never reused.
The data root comes from --root, or VOXCELEB_ROOT in the environment or .env.
Example: python scripts/evaluate.py configs/eval_ecapa_pretrained.yaml --limit 20
"""

import argparse
import json
import os
import subprocess
from datetime import datetime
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
    """Return the git commit hash, marked '-dirty' if there are uncommitted changes.

    results/ is ignored: saving a run must not make the next one dirty.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git(
        "status", "--porcelain", "--", ".", ":(exclude)results") else "")


def find_run(base: Path, commit: str, config: dict) -> tuple[Path, dict | None]:
    """Return (run folder, saved results), with None if a new run is needed."""
    out = base / commit[:7]
    dirty = commit.endswith("-dirty")
    if not dirty:
        if not (out / "metrics.json").exists():
            return out, None
        saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        if saved["commit"] == commit and saved["config"] == config:
            return out, saved
    # The commit alone does not identify this run, so add a timestamp
    suffix = "-dirty" if dirty else ""
    return base / f"{commit[:7]}{suffix}-{datetime.now():%Y%m%d-%H%M%S}", None


def print_results(results: dict) -> None:
    """Print rounded metrics; the saved file keeps full precision."""
    print(json.dumps({name: round(value, 3) if isinstance(value, float) else value
                      for name, value in results.items()}, indent=2))


def save_plots(out: Path, config: dict) -> None:
    """Plot the scores saved in a run folder."""
    from sv.eval.plots import plot_det, plot_scores  # matplotlib only if needed

    with np.load(out / "scores.npz") as data:
        scores, labels = data["scores"], data["labels"]
    fpr, fnr, _ = get_error_rates(scores, labels)
    plot_scores(scores, labels, out / "score_dist.png")
    plot_det(fpr, fnr, out / "det_curve.png", **config["min_dcf"])


def main(config_path: Path, limit: int | None = None, plots: bool = False) -> None:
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
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=plots,
                        help="also save score histogram and DET plots")
    args = parser.parse_args()
    if not args.root:
        parser.error("set VOXCELEB_ROOT in .env (see .env.example) or pass --root")
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2")
    if args.plots and args.limit is not None:
        parser.error("--plots needs a full run; --limit saves nothing")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(config["device"])
    commit = get_commit()  # before the run, so later edits don't affect it

    if args.limit is None:
        out, saved = find_run(args.out / args.config.stem, commit, config)
        if saved is not None:
            print_results(saved)
            if args.plots:
                save_plots(out, config)
            print(f"Already evaluated at this commit; using {out}")
            return

    labels, pairs = load_trials(PROJECT_ROOT / config["trials"])
    labels, pairs = labels[:args.limit], pairs[:args.limit]
    keys = list(dict.fromkeys(key for pair in pairs for key in pair))  # unique, in order

    embed = load_model(config["model"], device)
    embeddings = extract_embeddings(embed, Path(args.root) / config["wav_dir"],
                                    tqdm(keys, desc="Embedding"), device)
    scores = score_trials(embeddings, pairs)

    fpr, fnr, _ = get_error_rates(scores, labels)
    results = {
        "commit": commit,
        "num_trials": len(labels),
        "clips": len(keys),
        "config": config,
        "eer_percent": 100 * compute_eer(fpr, fnr),
        "min_dcf": compute_min_dcf(fpr, fnr, **config["min_dcf"]),
        "mean_same": float(scores[labels == 1].mean()),
        "mean_different": float(scores[labels == 0].mean()),
    }
    print_results(results)

    if args.limit is None:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "scores.npz", scores=scores, labels=labels)
        # Written after the scores: its presence marks a complete run
        (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
        if args.plots:
            save_plots(out, config)
        print(f"Saved to {out}")


if __name__ == "__main__":
    # Edit these to run without command-line arguments
    main(
        config_path=PROJECT_ROOT / "configs" / "eval_ecapa_pretrained.yaml",
        limit=None,  # first N trials only, or None for all
        plots=False,  # True to save plots
    )
