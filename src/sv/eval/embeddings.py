"""Extract one L2-normalized embedding per full-length utterance."""

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 16_000

# (1, samples) waveform -> (1, dim) embedding
EmbedFn = Callable[[torch.Tensor], torch.Tensor]


def load_audio(path: Path) -> torch.Tensor:
    """Return a (1, samples) float waveform; raise if not 16 kHz mono."""

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE or audio.shape[1] != 1:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz mono, "
                         f"got {sample_rate} Hz, {audio.shape[1]} ch")
    
    return torch.from_numpy(audio.T)  # soundfile returns (samples, channels)


def extract_embeddings(embed: EmbedFn, root: Path, keys: Iterable[str],
                       device: torch.device) -> dict[str, np.ndarray]:
    """Return {key: unit-norm (dim,) embedding}, one full utterance at a time."""

    embeddings = {}
    with torch.inference_mode():
        for key in keys:
            if key in embeddings:  # do not re-embed repeated clips
                continue
            emb = embed(load_audio(root / key).to(device))
            if emb.ndim != 2 or emb.shape[0] != 1:
                raise ValueError(f"{key}: expected (1, dim) embedding, got {tuple(emb.shape)}")
            
            norm = torch.linalg.vector_norm(emb)
            if not torch.isfinite(norm) or norm == 0:
                raise ValueError(f"{key}: embedding is zero or not finite")
            
            embeddings[key] = (emb / norm).squeeze(0).cpu().numpy()

    return embeddings


def save_embeddings(path: Path, embeddings: dict[str, np.ndarray]) -> None:
    """Write keys and an (N, dim) matrix to .npz."""


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    """Inverse of save_embeddings."""