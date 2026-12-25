"""Load random fixed-length training crops with speaker labels."""

import csv
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

SAMPLE_RATE = 16_000


class CropDataset(Dataset):
    """Return (waveform, speaker index), with a new random crop on every access."""

    def __init__(self, manifest: Path, root: Path, crop_seconds: float = 3.0) -> None:
        with manifest.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        short = sum(float(r["duration"]) < crop_seconds for r in rows)
        if short:
            raise ValueError(f"{manifest}: {short} clips are shorter than {crop_seconds} s")

        self.root = root
        self.crop_samples = round(crop_seconds * SAMPLE_RATE)
        self.paths = [r["path"] for r in rows]
        # Sorted, so each speaker always gets the same index
        self.speakers = sorted({r["speaker_id"] for r in rows})
        index = {speaker: i for i, speaker in enumerate(self.speakers)}
        self.labels = [index[r["speaker_id"]] for r in rows]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        with sf.SoundFile(self.root / self.paths[i]) as f:
            # Exact length from the header; the manifest's duration is rounded
            last_start = f.frames - self.crop_samples
            # torch's generator, because DataLoader seeds it differently per worker
            f.seek(int(torch.randint(last_start + 1, ())))
            wav = f.read(self.crop_samples, dtype="float32")
        return torch.from_numpy(wav), self.labels[i]


def make_train_loader(dataset: Dataset, batch_size: int, num_workers: int,
                      seed: int) -> DataLoader:
    """Return a shuffled loader of (batch, samples) waveforms and (batch,) labels.

    The seed sets the order and the crops, for a given num_workers. With 0 workers,
    crops come from the global generator, so call torch.manual_seed too.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,  # keep every batch the same size
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),  # faster copies to the GPU
        persistent_workers=num_workers > 0,  # starting workers is slow on Windows
        generator=torch.Generator().manual_seed(seed),
    )
