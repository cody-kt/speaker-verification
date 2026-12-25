"""Build MUSAN and RIR manifests, keeping training and test files separate.

    musan_train.csv, musan_test.csv    path, category, duration
    rir_train.csv, rir_test.csv        path, room, duration

MUSAN is split by file within each source folder. RIRs train on simulated rooms and
test on real ones, which are mostly multichannel. RIRS_NOISES/pointsource_noises is
never used: it is a copy of MUSAN's free-sound noise.
"""

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sv.data.manifests import DataError, read_duration, summarize, write_manifest

# Changing either value after training would leak test noise into training
SPLIT_SEED = 0
TEST_FRACTION = 0.2

MUSAN_COUNTS = {"music": 660, "noise": 930, "speech": 426}
SIMULATED_COUNTS = {"smallroom": 20_000, "mediumroom": 20_000, "largeroom": 20_000}
REAL_COUNTS = {"real": 325}


def check_counts(name: str, files: list[tuple[Path, str]], expected: dict) -> None:
    """Raise DataError unless each group has the expected number of files."""
    found = Counter(group for _, group in files)
    if found != Counter(expected):
        raise DataError(f"{name}: found {dict(found)}, expected {expected}")


def split_files(files: list[tuple[Path, str]]) -> tuple[list, list]:
    """Return (train, test), holding out TEST_FRACTION of every folder."""
    folders: dict[Path, list] = {}
    for item in sorted(files):
        folders.setdefault(item[0].parent, []).append(item)
    train, test = [], []
    for items in folders.values():
        random.Random(SPLIT_SEED).shuffle(items)
        n_test = round(TEST_FRACTION * len(items))
        test += items[:n_test]
        train += items[n_test:]
    return sorted(train), sorted(test)


def build_rows(root: Path, files: list[tuple[Path, str]], workers: int,
               mono: bool = True) -> list[tuple[str, str, str]]:
    """Validate every file and return its manifest rows."""
    def check(item):
        try:
            return read_duration(item[0], mono), None
        except DataError as e:
            return None, str(e)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(check, files))
    errors = [err for _, err in results if err]
    if errors:
        raise DataError(f"{len(errors)} bad files:\n  {summarize(errors)}")
    return [(path.relative_to(root).as_posix(), group, f"{duration:.4f}")
            for (path, group), (duration, _) in zip(files, results)]


def prepare_noise(musan: Path, rirs: Path, out: Path, workers: int = 8,
                  musan_counts: dict = MUSAN_COUNTS,
                  simulated_counts: dict = SIMULATED_COUNTS,
                  real_counts: dict = REAL_COUNTS) -> None:
    """Check both datasets and write the four manifests."""
    noise = [(p, category) for category in musan_counts
             for p in (musan / category).glob("*/*.wav")]
    simulated = sorted((p, room) for room in simulated_counts
                       for p in (rirs / "simulated_rirs" / room).glob("*/*.wav"))
    real = sorted((p, "real") for p in (rirs / "real_rirs_isotropic_noises").glob("*.wav")
                  if "_noise_" not in p.name)  # background noise, not RIRs
    
    check_counts("MUSAN", noise, musan_counts)
    check_counts("simulated RIRs", simulated, simulated_counts)
    check_counts("real RIRs", real, real_counts)

    train, test = split_files(noise)
    manifests = {
        "musan_train": ("category", build_rows(musan, train, workers)),
        "musan_test": ("category", build_rows(musan, test, workers)),
        "rir_train": ("room", build_rows(rirs, simulated, workers)),
        "rir_test": ("room", build_rows(rirs, real, workers, mono=False)),
    }
    
    for name, (group, rows) in manifests.items():
        write_manifest(out / f"{name}.csv", rows, group)
        print(f"{name}: {dict(Counter(r[1] for r in rows))} -> {out / name}.csv")
