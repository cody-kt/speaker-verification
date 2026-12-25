"""Run with: python -m unittest discover tests"""

import contextlib
import csv
import io
import tempfile
import unittest
import wave
from pathlib import Path

from sv.data.manifests import DataError
from sv.data.noise_manifests import prepare_noise

NAMES = ("musan_train", "musan_test", "rir_train", "rir_test")


def write_wav(path: Path, channels=1, rate=16_000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * channels * 1600)


class NoiseManifestsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.musan, self.rirs, self.out = base / "musan", base / "rirs", base / "out"
        self.real = self.rirs / "real_rirs_isotropic_noises"
        for i in range(10):
            for folder in ("noise/a", "noise/b", "speech/c"):
                write_wav(self.musan / folder / f"{i}.wav")
        write_wav(self.rirs / "simulated_rirs" / "smallroom" / "Room001" / "0.wav")
        write_wav(self.rirs / "pointsource_noises" / "0.wav")
        write_wav(self.real / "RWCP_type1_rir_x.wav", channels=8)
        write_wav(self.real / "RVB2014_type1_noise_x.wav", channels=8)

    def run_prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_noise(self.musan, self.rirs, self.out, workers=2,
                          musan_counts={"noise": 20, "speech": 10},
                          simulated_counts={"smallroom": 1}, real_counts={"real": 1})
        rows = {}
        for name in NAMES:
            with (self.out / f"{name}.csv").open(newline="") as f:
                rows[name] = list(csv.DictReader(f))
        return rows

    def assert_fails(self, pattern):
        with self.assertRaisesRegex(DataError, pattern):
            self.run_prepare()
        self.assertFalse(self.out.exists(), "wrote manifests despite an error")

    def test_musan_split(self):
        rows = self.run_prepare()
        train = {r["path"] for r in rows["musan_train"]}
        test = {r["path"] for r in rows["musan_test"]}
        self.assertFalse(train & test)
        self.assertEqual(len(train | test), 30)  # every file is used
        for folder in ("noise/a", "noise/b", "speech/c"):
            with self.subTest(folder):
                self.assertEqual(sum(p.startswith(folder) for p in test), 2)

    def test_split_is_repeatable(self):
        self.assertEqual(self.run_prepare(), self.run_prepare())

    def test_rir_rows(self):
        rows = self.run_prepare()
        self.assertEqual(rows["rir_train"], [{
            "path": "simulated_rirs/smallroom/Room001/0.wav",
            "room": "smallroom", "duration": "0.1000"}])
        # The recorded background noise is not an RIR
        self.assertEqual(rows["rir_test"], [{
            "path": "real_rirs_isotropic_noises/RWCP_type1_rir_x.wav",
            "room": "real", "duration": "0.1000"}])

    def test_missing_file(self):
        (self.musan / "noise" / "a" / "0.wav").unlink()
        self.assert_fails("MUSAN: found .*19")

    def test_wrong_sample_rate(self):
        write_wav(self.musan / "noise" / "a" / "0.wav", rate=8_000)
        self.assert_fails("8000 Hz")

    def test_truncated_multichannel_file(self):
        path = self.real / "RWCP_type1_rir_x.wav"
        path.write_bytes(path.read_bytes()[:10_000])  # over one channel's worth
        self.assert_fails("truncated")


if __name__ == "__main__":
    unittest.main()
