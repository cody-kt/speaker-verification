"""Files, logs and safety checks of a training run."""

import json
from collections.abc import Iterable
from pathlib import Path

import torch

from sv.data.manifests import DataError
from sv.eval.scoring import load_trials


def check_unseen(train_speakers: Iterable[str], trials: Path) -> None:
    """Raise if any speaker in a trial list is also trained on."""
    _, pairs = load_trials(trials)
    shared = set(train_speakers) & {key.split("/")[0] for pair in pairs for key in pair}
    if shared:
        raise DataError(f"{len(shared)} training speakers also appear in {trials}, "
                        f"such as {min(shared)}")


def save_checkpoint(path: Path, state: dict) -> None:
    """Save without ever leaving a half-written file at path."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class RunLogger:
    """Append metrics to metrics.jsonl, and to W&B if a W&B run is given."""

    def __init__(self, out: Path | None, wandb_run=None) -> None:
        self.path = out / "metrics.jsonl" if out else None
        self.wandb_run = wandb_run
        if wandb_run:
            # Plot against our step, which stays correct after resuming
            wandb_run.define_metric("*", step_metric="step")

    def __call__(self, metrics: dict) -> None:
        if self.path:
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(metrics) + "\n")
        if self.wandb_run:
            self.wandb_run.log(metrics)
