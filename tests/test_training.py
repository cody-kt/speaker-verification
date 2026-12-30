"""Run with: python -m unittest discover tests"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from sv.data.manifests import DataError
from sv.features.fbank import LogMelFbank
from sv.loss.aam_softmax import AAMSoftmax
from sv.model.ecapa_tdnn import EcapaTdnn
from sv.training.engine import lr_factor, train_epoch, validate
from sv.training.run import RunLogger, check_unseen, save_checkpoint

CPU = torch.device("cpu")


def make_tones(speakers=4, clips=4, samples=8_000):
    """Return noisy tones, with a different pitch for each speaker, and their labels."""
    labels = torch.arange(speakers).repeat(clips)
    time = torch.arange(samples) / 16_000
    pitch = 300.0 * (labels + 1)
    wav = 0.1 * torch.sin(2 * torch.pi * pitch[:, None] * time)
    return wav + 0.01 * torch.randn_like(wav), labels


class ScheduleTest(unittest.TestCase):
    def test_warmup_then_decay(self):
        factors = [lr_factor(step, warmup_steps=10, total_steps=100) for step in range(100)]
        self.assertAlmostEqual(factors[0], 0.1)
        self.assertEqual(max(factors), 1.0)
        self.assertEqual(factors[9], 1.0)
        self.assertEqual(factors[:10], sorted(factors[:10]))
        self.assertEqual(factors[10:], sorted(factors[10:], reverse=True))
        self.assertLess(factors[-1], 0.001)

    def test_no_warmup(self):
        self.assertEqual(lr_factor(0, warmup_steps=0, total_steps=10), 1.0)


class TrainEpochTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.fbank = LogMelFbank()
        self.encoder = EcapaTdnn(channels=16, pooled_channels=24, embed_dim=8)
        self.loss_fn = AAMSoftmax(8, 4)
        self.optimizer = torch.optim.AdamW(
            [*self.encoder.parameters(), *self.loss_fn.parameters()], lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)
        self.logs = []

    def train(self, batches, log_every=5):
        train_epoch(self.fbank, self.encoder, self.loss_fn, batches, self.optimizer,
                    self.scheduler, CPU, self.logs.append, log_every)

    def test_learns_to_tell_tones_apart(self):
        prototypes = self.loss_fn.weight.detach().clone()
        self.train([make_tones() for _ in range(30)])
        self.assertEqual([m["step"] for m in self.logs], [5, 10, 15, 20, 25, 30])
        self.assertLess(self.logs[-1]["train/loss"], 0.5 * self.logs[0]["train/loss"])
        self.assertEqual(self.logs[-1]["train/accuracy"], 1.0)
        self.assertFalse(torch.equal(self.loss_fn.weight, prototypes))

    def test_stops_when_the_loss_is_not_finite(self):
        wav, labels = make_tones()
        with self.assertRaisesRegex(RuntimeError, "loss is nan at step 1"):
            self.train([(wav * float("nan"), labels)], log_every=1)


class ValidateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.trials = self.dir / "val.txt"
        self.trials.write_text("1 a/v1/1.wav a/v2/1.wav\n0 a/v1/1.wav b/v1/1.wav\n")

    def test_perfect_embeddings_give_zero_eer(self):
        # Clips of different lengths, whose constant value gives away the speaker
        for name, value, samples in (("a/v1", 0.5, 800), ("a/v2", 0.5, 900),
                                     ("b/v1", -0.5, 700)):
            (self.dir / name).mkdir(parents=True)
            sf.write(self.dir / name / "1.wav", np.full(samples, value), 16_000)

        class SignEncoder(torch.nn.Module):
            def forward(self, wav):
                assert not self.training
                return torch.stack([wav.mean(1), torch.full((1,), 0.1)], dim=1)

        metrics = validate(torch.nn.Identity(), SignEncoder(), self.trials, self.dir, CPU)
        self.assertEqual(metrics, {"val/eer_percent": 0.0, "val/min_dcf": 0.0})

    def test_check_unseen(self):
        check_unseen(["c", "d"], self.trials)
        with self.assertRaisesRegex(DataError, "1 training speakers.*such as b"):
            check_unseen(["b", "c"], self.trials)


class RunFilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_checkpoint_replaces_the_old_one(self):
        for epoch in (1, 2):
            save_checkpoint(self.dir / "last.pt", {"epoch": epoch})
        self.assertEqual(torch.load(self.dir / "last.pt", weights_only=True), {"epoch": 2})
        self.assertEqual([p.name for p in self.dir.iterdir()], ["last.pt"])

    def test_logger_appends_lines(self):
        for step in (1, 2):
            RunLogger(self.dir)({"step": step})  # a new logger, as after resuming
        lines = (self.dir / "metrics.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line) for line in lines], [{"step": 1}, {"step": 2}])


if __name__ == "__main__":
    unittest.main()
