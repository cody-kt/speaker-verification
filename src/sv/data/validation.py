"""Hold out training speakers and build validation trials from their clips."""

import csv
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from sv.data.manifests import DataError

Row = tuple[str, str, str]  # path, speaker_id, duration
Trial = tuple[int, str, str]  # label, key_a, key_b


def read_manifest(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as f:
        return [(r["path"], r["speaker_id"], r["duration"]) for r in csv.DictReader(f)]


def split_speakers(rows: list[Row], n_val: int, seed: int) -> tuple[list[Row], list[Row]]:
    """Return (training rows, validation rows) with no speaker in both."""
    speakers = sorted({speaker for _, speaker, _ in rows})
    if not 2 <= n_val < len(speakers):
        raise DataError(f"cannot hold out {n_val} of {len(speakers)} speakers")
    held_out = set(random.Random(seed).sample(speakers, n_val))
    return ([r for r in rows if r[1] not in held_out],
            [r for r in rows if r[1] in held_out])


def make_trials(rows: list[Row], same_per_speaker: int, different_per_pair: int,
                seed: int) -> list[Trial]:
    """Return unique trials, with the same number for every speaker and speaker pair.

    Same-speaker trials always use two different videos.
    """
    clips = defaultdict(list)
    for path, speaker, _ in rows:
        clips[speaker].append("/".join(path.split("/")[-3:]))  # speaker/video/clip.wav
    rng = random.Random(seed)

    def sample(candidates, count: int, name: str) -> list:
        if len(candidates) < count:
            raise DataError(f"{name}: need {count} trials, only {len(candidates)} possible")
        return rng.sample(candidates, count)

    trials = []
    for speaker in sorted(clips):
        pairs = [(a, b) for a, b in combinations(clips[speaker], 2)
                 if a.split("/")[1] != b.split("/")[1]]
        trials += [(1, a, b) for a, b in sample(pairs, same_per_speaker, speaker)]
    for first, second in combinations(sorted(clips), 2):
        a, b = clips[first], clips[second]
        # Each number stands for one (a, b) pair, so no list of all pairs is needed
        picks = sample(range(len(a) * len(b)), different_per_pair, f"{first}-{second}")
        trials += [(0, a[i // len(b)], b[i % len(b)]) for i in picks]
    return trials


def write_trials(path: Path, trials: list[Trial]) -> None:
    """Write 'label key_a key_b' lines, the format of veri_test2.txt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n", encoding="utf-8") as f:
        f.writelines(f"{label} {a} {b}\n" for label, a, b in trials)
