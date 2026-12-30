"""Hold out training speakers for validation.

Reads data/train_all.csv and writes:
    data/train.csv         speakers to train on
    data/val.csv           held-out speakers
    data/trials/val.txt    validation trials, in the format of veri_test2.txt
"""

import argparse
import sys
from pathlib import Path

from sv.data.manifests import DataError, write_manifest
from sv.data.validation import make_trials, read_manifest, split_speakers, write_trials

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--speakers", type=int, default=40)
    parser.add_argument("--same-per-speaker", type=int, default=250)
    parser.add_argument("--different-per-pair", type=int, default=13)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        train, val = split_speakers(read_manifest(args.data / "train_all.csv"),
                                    args.speakers, args.seed)
        trials = make_trials(val, args.same_per_speaker, args.different_per_pair, args.seed)
    except DataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    write_manifest(args.data / "train.csv", train)
    write_manifest(args.data / "val.csv", val)
    write_trials(args.data / "trials" / "val.txt", trials)

    for name, rows in (("train", train), ("val", val)):
        print(f"{name}: {len({r[1] for r in rows})} speakers, {len(rows)} utterances")
    same = sum(label for label, _, _ in trials)
    print(f"trials: {same} same-speaker, {len(trials) - same} different-speaker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
