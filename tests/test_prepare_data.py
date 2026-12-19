"""Run with: python -m unittest discover tests"""

import contextlib
import csv
import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_data import DataError, prepare  # noqa: E402

SPLITS = {"train": ("dev", 2, 2), "test": ("test", 1, 1)}


def write_wav(path: Path, rate=16_000, channels=1, seconds=0.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * channels * int(rate * seconds))


class PrepareDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.out = Path(tmp.name) / "vox", Path(tmp.name) / "out"
        self.dev = self.root / "vox1_dev" / "wav"
        self.test = self.root / "vox1_test" / "wav"
        write_wav(self.dev / "id1" / "vid" / "00001.wav")
        write_wav(self.dev / "id2" / "vid" / "00001.wav", seconds=1.25)
        write_wav(self.test / "id3" / "vid" / "00001.wav")

    def run_prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(self.root, self.out, workers=2, splits=SPLITS)

    def assert_fails(self, pattern):
        with self.assertRaisesRegex(DataError, pattern):
            self.run_prepare()
        self.assertFalse(self.out.exists(), "wrote manifests despite an error")

    def test_valid_data(self):
        self.run_prepare()
        with (self.out / "train.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[1], {"path": "vox1_dev/wav/id2/vid/00001.wav",
                                   "speaker_id": "id2", "duration": "1.2500"})
        self.assertTrue((self.out / "test.csv").exists())

    def test_speaker_overlap(self):
        (self.test / "id3").rename(self.test / "id1")
        self.assert_fails("both train and test.*id1")

    def test_wrong_sample_rate(self):
        write_wav(self.dev / "id1" / "vid" / "00001.wav", rate=8_000)
        self.assert_fails("8000 Hz")

    def test_stereo(self):
        write_wav(self.dev / "id1" / "vid" / "00001.wav", channels=2)
        self.assert_fails("2 ch")

    def test_truncated_file(self):
        path = self.dev / "id1" / "vid" / "00001.wav"
        path.write_bytes(path.read_bytes()[:1000])
        self.assert_fails("truncated")

    def test_not_a_wav(self):
        (self.dev / "id1" / "vid" / "00001.wav").write_bytes(b"not audio")
        self.assert_fails("unreadable")

    def test_wrong_count(self):
        (self.dev / "id1" / "vid" / "00001.wav").unlink()
        self.assert_fails("found 1 speakers / 1 utterances")

    def test_file_missing_vs_metadata(self):
        for key in ("id1/vid/00001", "id2/vid/00001", "id2/vid/00002"):
            txt = self.root / "vox1_dev" / "txt" / f"{key}.txt"
            txt.parent.mkdir(parents=True, exist_ok=True)
            txt.touch()
        self.assert_fails("1 missing.*\n.*id2/vid/00002")

    def test_missing_audio_folders_are_all_reported(self):
        (self.root / "vox1_dev").rename(self.root / "a")
        (self.root / "vox1_test").rename(self.root / "b")
        self.assert_fails("dev: no audio folder(.|\n)*test: no audio folder")


if __name__ == "__main__":
    unittest.main()
