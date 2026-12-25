"""Run with: python -m unittest discover tests"""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from sv.data.dataset import CropDataset, make_train_loader

CROP = 8_000  # 0.5 s


class CropDatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "train.csv"
        # Sample n has value n, so a crop's first value is its start position
        sf.write(self.root / "ramp.wav", np.arange(32_000, dtype=np.int16), 16_000)
        self.write_manifest([("ramp.wav", s, 2.0) for s in ("id3", "id1", "id2", "id1")])

    def write_manifest(self, rows):
        with self.manifest.open("w", newline="") as f:
            csv.writer(f).writerows([("path", "speaker_id", "duration"), *rows])

    def dataset(self, crop_seconds=0.5):
        return CropDataset(self.manifest, self.root, crop_seconds)

    def starts(self, waveforms):
        return (waveforms[..., 0] * 32_768).round().int().tolist()

    def test_labels_follow_sorted_speakers(self):
        dataset = self.dataset()
        self.assertEqual(dataset.speakers, ["id1", "id2", "id3"])
        self.assertEqual([dataset[i][1] for i in range(4)], [2, 0, 1, 0])

    def test_crop_is_contiguous(self):
        wav, _ = self.dataset()[0]
        self.assertEqual((wav.shape, wav.dtype), ((CROP,), torch.float32))
        start = self.starts(wav)
        expected = torch.arange(start, start + CROP) / 32_768
        torch.testing.assert_close(wav, expected, rtol=0, atol=0)

    def test_crops_cover_the_clip(self):
        torch.manual_seed(0)
        dataset = self.dataset()
        starts = [self.starts(dataset[0][0]) for _ in range(300)]
        self.assertLess(min(starts), 1_000)
        self.assertGreater(max(starts), 23_000)  # last valid start is 24,000

    def test_crop_as_long_as_the_clip(self):
        self.assertEqual(self.starts(self.dataset(2.0)[0][0]), 0)

    def test_short_clip_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "4 clips are shorter"):
            self.dataset(2.5)

    def test_loader_seeding(self):
        def epochs(seed):
            # batch_size=1: with 2 workers, neighboring batches use different workers
            loader = make_train_loader(self.dataset(), 1, num_workers=2, seed=seed)
            return [[(self.starts(w)[0], int(s)) for w, s in loader] for _ in range(2)]

        first = epochs(seed=0)
        self.assertEqual(first, epochs(seed=0))
        self.assertNotEqual(first, epochs(seed=1))
        starts = [start for epoch in first for start, _ in epoch]
        self.assertEqual(len(set(starts)), 8)  # no repeats across workers or epochs


if __name__ == "__main__":
    unittest.main()
