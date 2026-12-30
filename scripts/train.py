"""Train a speaker encoder with AAM-softmax, choosing the best epoch by validation EER.

Each run is saved in runs/<config>/<time>-<commit>/, ending in -dirty if there were
uncommitted changes:
    config.yaml, metrics.jsonl, last.pt (for resuming), best.pt (lowest validation EER)
The data root comes from --root, or VOXCELEB_ROOT in the environment or .env.
Examples:
    python scripts/train.py configs/train_ecapa_baseline.yaml --overfit
    python scripts/train.py configs/train_ecapa_baseline.yaml
    python scripts/train.py --resume runs/train_ecapa_baseline/<run>
"""

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from dotenv import load_dotenv
from torch.utils.data import Dataset, Subset
from tqdm import tqdm

from sv.data.dataset import CropDataset, make_train_loader
from sv.features.fbank import LogMelFbank
from sv.loss.aam_softmax import AAMSoftmax
from sv.model.build import build_encoder
from sv.reproducibility import get_commit, seed_everything
from sv.training.engine import lr_factor, train_epoch, validate
from sv.training.run import RunLogger, check_unseen, save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# tqdm's default without the bar
PROGRESS_FORMAT = ("{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} "
                   "[{elapsed}<{remaining}, {rate_fmt}{postfix}]")


def parse_args(config_path: Path, resume: Path | None, overfit: bool) -> argparse.Namespace:
    """Read the command line, using the parameters for anything not given."""
    load_dotenv(PROJECT_ROOT / ".env")  # existing env vars win
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("config", type=Path, nargs="?",
                        help=f"YAML config for a new run (default: {config_path.name})")
    source.add_argument("--resume", type=Path, metavar="RUN",
                        help="continue a run folder after its last finished epoch")
    parser.add_argument("--root", default=os.environ.get("VOXCELEB_ROOT"),
                        help="VoxCeleb1 folder (default: VOXCELEB_ROOT)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--overfit", action=argparse.BooleanOptionalAction, default=overfit,
                        help="quick check: memorize a few clips, save nothing")
    args = parser.parse_args()
    if not args.config and not args.resume:
        args.config, args.resume = (None, resume) if resume else (config_path, None)
    if not args.root:
        parser.error("set VOXCELEB_ROOT in .env (see .env.example) or pass --root")
    if args.overfit and args.resume:
        parser.error("--overfit starts a new run, so it cannot be used with --resume")
    return args


def make_overfit_subset(dataset: CropDataset, size: int, speakers: int = 10,
                        clips: int = 10) -> Dataset:
    """Return a few clips from the first speakers, repeated to about the given size."""
    labels = torch.tensor(dataset.labels)
    chosen = [i for s in range(speakers) for i in (labels == s).nonzero()[:clips, 0].tolist()]
    return Subset(dataset, chosen * (size // len(chosen)))


def main(config_path: Path, resume: Path | None = None, overfit: bool = False) -> None:
    """Train a model; command-line arguments override the parameters."""
    args = parse_args(config_path, resume, overfit)
    commit = get_commit(PROJECT_ROOT)
    saved = None
    if args.resume:
        saved = torch.load(args.resume / "last.pt", map_location="cpu", weights_only=True)
        config = saved["config"]
        if commit != saved["commit"]:
            print(f"WARNING: the run began at commit {saved['commit']}, this is {commit}")
    else:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if commit.endswith("-dirty") and not args.overfit:
        print("WARNING: uncommitted changes, so this run cannot be reproduced from its commit")

    seed_everything(config["seed"])
    device = torch.device(config["device"])
    data, opt = config["data"], config["optimizer"]
    root = Path(args.root)

    dataset = CropDataset(PROJECT_ROOT / data["train_manifest"], root, data["crop_seconds"])
    n_speakers = len(dataset.speakers)
    check_unseen(dataset.speakers, PROJECT_ROOT / data["val_trials"])
    check_unseen(dataset.speakers, PROJECT_ROOT / data["test_trials"])
    epochs, warmup_epochs, log_every = opt["epochs"], opt["warmup_epochs"], config["log_every"]
    if args.overfit:
        dataset = make_overfit_subset(dataset, size=100 * opt["batch_size"])
        epochs, warmup_epochs, log_every = 4, 1, 25

    fbank = LogMelFbank(config["model"]["n_mels"]).to(device)
    encoder = build_encoder(config["model"]).to(device)
    loss_fn = AAMSoftmax(config["model"]["embed_dim"], n_speakers, **config["loss"]).to(device)
    # The loss has weights too: one vector per training speaker
    optimizer = torch.optim.AdamW([*encoder.parameters(), *loss_fn.parameters()],
                                  lr=opt["lr"], weight_decay=opt["weight_decay"])
    steps_per_epoch = len(dataset) // opt["batch_size"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup_epochs * steps_per_epoch,
                                          epochs * steps_per_epoch))
    stateful = {"encoder": encoder, "loss_fn": loss_fn, "optimizer": optimizer,
                "scheduler": scheduler}

    first_epoch, best_eer, seconds, out = 1, float("inf"), 0.0, None
    if saved:
        for name, module in stateful.items():
            module.load_state_dict(saved[name])
        first_epoch, best_eer, out = saved["epoch"] + 1, saved["best_eer"], args.resume
        seconds = saved.get("seconds", 0.0)  # missing from the first checkpoints
    elif not args.overfit:
        suffix = "-dirty" if commit.endswith("-dirty") else ""
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}{suffix}"
        out = args.out / args.config.stem / name

    if out and not saved:
        out.mkdir(parents=True)
        (out / "config.yaml").write_text(
            f"# commit: {commit}\n" + yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8", newline="\n")
    log = RunLogger(out)

    for epoch in range(first_epoch, epochs + 1):
        start = time.perf_counter()
        # A new seed per epoch, so a resumed run sees the same batches and crops
        loader = make_train_loader(dataset, opt["batch_size"], data["num_workers"],
                                   seed=1000 * config["seed"] + epoch)
        with tqdm(loader, desc=f"Epoch {epoch}/{epochs}",
                  bar_format=PROGRESS_FORMAT) as progress:
            def log_step(metrics: dict) -> None:
                progress.set_postfix(loss=f"{metrics['train/loss']:.3f}",
                                     acc=f"{metrics['train/accuracy']:.1%}")
                log(metrics)

            train_epoch(fbank, encoder, loss_fn, progress, optimizer, scheduler, device,
                        log_step, log_every)
        if args.overfit:
            seconds += time.perf_counter() - start
            continue

        metrics = validate(fbank, encoder, PROJECT_ROOT / data["val_trials"],
                           root / data["val_wav_dir"], device)
        eer = metrics["val/eer_percent"]
        is_best = eer < best_eer
        best_eer = min(eer, best_eer)
        log({"step": scheduler.last_epoch, "epoch": epoch, **metrics})
        epoch_seconds = time.perf_counter() - start
        seconds += epoch_seconds
        print(f"Epoch {epoch}: validation EER {eer:.2f}% (best {best_eer:.2f}%), "
              f"minDCF {metrics['val/min_dcf']:.3f}, "
              f"epoch took {tqdm.format_interval(epoch_seconds)}")

        state = {name: module.state_dict() for name, module in stateful.items()}
        state |= {"epoch": epoch, "best_eer": best_eer, "config": config, "commit": commit,
                  "speakers": n_speakers, "seconds": seconds}
        if is_best:
            save_checkpoint(out / "best.pt", state)
        save_checkpoint(out / "last.pt", state)

    # Includes validation, and the finished epochs of a resumed run
    print(f"Training finished in {tqdm.format_interval(seconds)}")
    if out:
        print(f"Saved to {out}")


if __name__ == "__main__":
    # Edit these to run without command-line arguments
    main(
        config_path=PROJECT_ROOT / "configs" / "train_ecapa_baseline.yaml",
        resume=None,  # run folder to continue, such as PROJECT_ROOT / "runs" / ..., or None
        overfit=False,  # True for a quick check that saves nothing
    )
