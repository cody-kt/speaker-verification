"""Run with: python -m unittest discover tests"""

import tempfile
import unittest
from pathlib import Path

import torch

from sv.features.fbank import LogMelFbank
from sv.model.build import build_encoder, load_trained

CONFIG = {"type": "ecapa_tdnn", "n_mels": 40, "channels": 16, "embed_dim": 8}


class BuildTest(unittest.TestCase):
    def test_unknown_type(self):
        with self.assertRaisesRegex(ValueError, "Unknown model type: other"):
            build_encoder({"type": "other"})

    def test_loaded_model_matches_the_saved_one(self):
        torch.manual_seed(0)
        encoder = build_encoder(CONFIG)
        encoder(torch.randn(4, 40, 100))  # moves BatchNorm's averages off their defaults
        encoder.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save({"encoder": encoder.state_dict(), "config": {"model": CONFIG},
                        "commit": "abc", "epoch": 3}, path)
            model, origin = load_trained(path, torch.device("cpu"))
        wav = 0.1 * torch.randn(1, 16_000)
        self.assertFalse(model.training)
        torch.testing.assert_close(model(wav), encoder(LogMelFbank(40)(wav)))
        self.assertEqual(origin, {"train_commit": "abc", "epoch": 3})


if __name__ == "__main__":
    unittest.main()
