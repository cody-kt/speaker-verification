"""Build encoders from configs and load trained ones from checkpoints."""

from pathlib import Path

import torch
from torch import nn

from sv.features.fbank import LogMelFbank
from sv.model.ecapa_tdnn import EcapaTdnn


def build_encoder(config: dict) -> nn.Module:
    """Return an untrained encoder from the model section of a training config."""
    options = dict(config)
    kind = options.pop("type")
    if kind != "ecapa_tdnn":
        raise ValueError(f"Unknown model type: {kind}")
    return EcapaTdnn(**options)


def load_trained(path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Return a (batch, samples) -> (batch, dim) model in eval mode, and its origin."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]["model"]
    encoder = build_encoder(config)
    encoder.load_state_dict(saved["encoder"])
    model = nn.Sequential(LogMelFbank(config["n_mels"]), encoder).to(device).eval()
    return model, {"train_commit": saved["commit"], "epoch": saved["epoch"]}
