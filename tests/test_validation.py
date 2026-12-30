"""Run with: python -m unittest discover tests"""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from sv.data.manifests import DataError, write_manifest
from sv.data.validation import make_trials, read_manifest, split_speakers, write_trials
from sv.eval.scoring import load_trials


def make_rows(speakers=6, videos=3, clips=4):
    return [(f"vox1_dev/wav/id{s}/video{v}/{c}.wav", f"id{s}", "8.0000")
            for s in range(speakers) for v in range(videos) for c in range(clips)]


class SplitSpeakersTest(unittest.TestCase):
    def test_no_speaker_in_both_and_no_row_lost(self):
        rows = make_rows()
        train, val = split_speakers(rows, n_val=2, seed=0)
        train_ids, val_ids = {r[1] for r in train}, {r[1] for r in val}
        self.assertFalse(train_ids & val_ids)
        self.assertEqual((len(train_ids), len(val_ids)), (4, 2))
        self.assertEqual(sorted(train + val), sorted(rows))

    def test_seed_decides_the_split(self):
        rows = make_rows(speakers=50)
        split = split_speakers(rows, 10, seed=0)
        self.assertEqual({r[1] for r in split[1]},
                         {r[1] for r in split_speakers(rows[::-1], 10, seed=0)[1]})
        self.assertNotEqual(split, split_speakers(rows, 10, seed=1))

    def test_impossible_sizes(self):
        for n_val in (0, 1, 6):
            with self.subTest(n_val=n_val), self.assertRaises(DataError):
                split_speakers(make_rows(speakers=6), n_val, seed=0)


class MakeTrialsTest(unittest.TestCase):
    def setUp(self):
        self.trials = make_trials(make_rows(speakers=4), same_per_speaker=10,
                                  different_per_pair=5, seed=0)

    def test_labels_match_speakers(self):
        for label, a, b in self.trials:
            self.assertEqual(label, int(a.split("/")[0] == b.split("/")[0]))

    def test_same_speaker_trials_use_different_videos(self):
        for label, a, b in self.trials:
            if label:
                self.assertNotEqual(a.split("/")[1], b.split("/")[1])

    def test_every_speaker_and_pair_counts_equally(self):
        counts = Counter((a.split("/")[0], b.split("/")[0]) for _, a, b in self.trials)
        ids = [f"id{s}" for s in range(4)]
        expected = {(a, b): 10 if a == b else 5 for a in ids for b in ids if a <= b}
        self.assertEqual(counts, expected)

    def test_no_repeated_trials(self):
        self.assertEqual(len({frozenset(t[1:]) for t in self.trials}), len(self.trials))

    def test_all_different_speaker_pairs_can_be_reached(self):
        # 2 and 6 clips give 12 pairs, so asking for 12 must return each once
        rows = make_rows(1, videos=2, clips=1) + make_rows(2, videos=2, clips=3)[6:]
        trials = make_trials(rows, 1, 12, seed=0)
        self.assertEqual(len({t for t in trials if t[0] == 0}), 12)

    def test_too_few_clips(self):
        with self.assertRaisesRegex(DataError, "id0: need 1 trials, only 0"):
            make_trials(make_rows(videos=1), 1, 1, seed=0)


class FilesTest(unittest.TestCase):
    def test_files_can_be_read_back(self):
        rows = make_rows()
        trials = make_trials(rows, 5, 5, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            write_manifest(Path(tmp) / "val.csv", rows)
            write_trials(Path(tmp) / "val.txt", trials)
            self.assertEqual(read_manifest(Path(tmp) / "val.csv"), rows)
            labels, pairs = load_trials(Path(tmp) / "val.txt")  # the evaluation's reader
        self.assertEqual([(int(l), a, b) for l, (a, b) in zip(labels, pairs)], trials)


if __name__ == "__main__":
    unittest.main()
