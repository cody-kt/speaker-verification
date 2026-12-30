"""One training epoch, validation, and the learning rate schedule."""

import math
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from torch import nn

from sv.eval.embeddings import extract_embeddings
from sv.eval.metrics import compute_eer, compute_min_dcf, get_error_rates
from sv.eval.scoring import load_trials, score_trials


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Return the fraction of the peak learning rate: linear warmup, then cosine decay."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def train_epoch(fbank: nn.Module, encoder: nn.Module, loss_fn: nn.Module, batches: Iterable,
                optimizer: torch.optim.Optimizer,
                scheduler: torch.optim.lr_scheduler.LRScheduler, device: torch.device,
                log: Callable[[dict], None], log_every: int) -> None:
    """Train on every batch, logging averages over each log_every steps."""
    encoder.train()
    total_loss, correct, clips, steps = 0.0, 0, 0, 0
    for i, (wav, labels) in enumerate(batches, start=1):
        wav = wav.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # bfloat16 has the range of float32, so no gradient scaling is needed
        with torch.autocast(device.type, dtype=torch.bfloat16):
            embeddings = encoder(fbank(wav))
        loss, cos = loss_fn(embeddings, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr = scheduler.get_last_lr()[0]  # the rate this step used
        scheduler.step()

        # Kept on the GPU, because reading a value makes the CPU wait
        total_loss = total_loss + loss.detach()
        correct = correct + (cos.argmax(dim=1) == labels).sum()
        clips += len(labels)
        steps += 1
        if i % log_every == 0:
            mean_loss = float(total_loss) / steps
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"loss is {mean_loss} at step {scheduler.last_epoch}")
            log({"step": scheduler.last_epoch, "train/loss": mean_loss,
                 "train/accuracy": float(correct) / clips, "train/lr": lr})
            total_loss, correct, clips, steps = 0.0, 0, 0, 0


def validate(fbank: nn.Module, encoder: nn.Module, trials: Path, wav_dir: Path,
             device: torch.device) -> dict[str, float]:
    """Score full-length clips with the same code as the final evaluation."""
    labels, pairs = load_trials(trials)
    encoder.eval()  # use BatchNorm's running averages
    embeddings = extract_embeddings(lambda wav: encoder(fbank(wav)), wav_dir,
                                    (key for pair in pairs for key in pair), device)
    fpr, fnr, _ = get_error_rates(score_trials(embeddings, pairs), labels)
    return {"val/eer_percent": 100 * compute_eer(fpr, fnr),
            "val/min_dcf": compute_min_dcf(fpr, fnr)}
