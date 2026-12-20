"""Check VoxCeleb1 and write train/test manifests (path, speaker_id, duration).

Expected layout under --root (or VOXCELEB_ROOT, from the environment or .env):
    vox1_dev/wav/<speaker>/<video>/<utterance>.wav
    vox1_test/wav/<speaker>/<video>/<utterance>.wav
    vox1_dev/txt/...    optional metadata, one .txt per .wav
    vox1_test/txt/...

Nothing is written unless every check passes.
"""

import argparse
import csv
import os
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16_000
# split name -> (VoxCeleb name, speakers, utterances)
SPLITS = {"train": ("dev", 1211, 148_642), "test": ("test", 40, 4_874)}


class DataError(Exception):
    """The dataset on disk is not what we expect."""


def list_utterances(base: Path, suffix: str) -> set[str]:
    """Return 'speaker/video/utterance' keys for every matching file."""
    return {
        p.relative_to(base).with_suffix("").as_posix()
        for p in base.glob(f"*/*/*{suffix}")
    }


def read_duration(path: Path) -> float:
    """Return duration in seconds; raise DataError if the file is unusable."""
    try:
        with wave.open(str(path), "rb") as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.getnframes()
    except (wave.Error, EOFError, OSError) as e:
        raise DataError(f"{path}: unreadable WAV ({e})") from e
    if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
        raise DataError(f"{path}: {rate} Hz, {channels} ch, {8 * width}-bit; "
                        "expected 16000 Hz, mono, 16-bit")
    if frames == 0:
        raise DataError(f"{path}: empty")
    # A truncated file keeps its original header, so check the size on disk.
    if path.stat().st_size < frames * width:
        raise DataError(f"{path}: truncated")
    return frames / rate


def summarize(problems: list[str], limit: int = 5) -> str:
    more = len(problems) - limit
    return "\n  ".join(problems[:limit] + ([f"... and {more} more"] if more > 0 else []))


def build_rows(root: Path, name: str, speakers: int, utterances: int,
               workers: int) -> list[tuple[str, str, str]]:
    """Validate one split and return its manifest rows, sorted by path."""
    wav_dir = root / f"vox1_{name}" / "wav"
    txt_dir = root / f"vox1_{name}" / "txt"
    if not wav_dir.is_dir():
        raise DataError(f"{name}: no audio folder at {wav_dir}")

    keys = list_utterances(wav_dir, ".wav")
    if txt_dir.is_dir():
        expected = list_utterances(txt_dir, ".txt")
        missing, extra = sorted(expected - keys), sorted(keys - expected)
        if missing or extra:
            raise DataError(f"{name}: {len(missing)} missing and {len(extra)} unexpected "
                            f"files vs. metadata:\n  {summarize(missing + extra)}")

    found = (len({k.split("/")[0] for k in keys}), len(keys))
    if found != (speakers, utterances):
        raise DataError(f"{name}: found {found[0]} speakers / {found[1]} utterances, "
                        f"expected {speakers} / {utterances}")

    def check(key: str):
        try:
            return read_duration(wav_dir / f"{key}.wav"), None
        except DataError as e:
            return None, str(e)

    ordered = sorted(keys)
    # Threads suffice: the work is I/O-bound.
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(check, ordered))
    errors = [err for _, err in results if err]
    if errors:
        raise DataError(f"{name}: {len(errors)} bad files:\n  {summarize(errors)}")

    prefix = wav_dir.relative_to(root).as_posix()
    return [(f"{prefix}/{key}.wav", key.split("/")[0], f"{dur:.4f}")
            for key, (dur, _) in zip(ordered, results)]


def check_no_overlap(train: list[tuple], test: list[tuple]) -> None:
    shared = {r[1] for r in train} & {r[1] for r in test}
    if shared:
        raise DataError(f"speakers in both train and test: {sorted(shared)}")


def write_manifest(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["path", "speaker_id", "duration"])
        writer.writerows(rows)


def prepare(root: Path, out: Path, workers: int = 8, splits: dict = SPLITS) -> None:
    rows, problems = {}, []
    for split, (name, speakers, utterances) in splits.items():
        try:
            rows[split] = build_rows(root, name, speakers, utterances, workers)
        except DataError as e:
            problems.append(str(e))  # report both splits in one run
    if problems:
        raise DataError("\n".join(problems))
    check_no_overlap(rows["train"], rows["test"])
    for split, split_rows in rows.items():
        write_manifest(out / f"{split}.csv", split_rows)
        hours = sum(float(r[2]) for r in split_rows) / 3600
        print(f"{split}: {len(split_rows)} utterances, {hours:.1f} h -> {out / split}.csv")


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")  # existing env vars win
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--root", default=os.environ.get("VOXCELEB_ROOT"),
                        help="VoxCeleb1 folder (default: VOXCELEB_ROOT)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.root:
        parser.error("set VOXCELEB_ROOT in .env (see .env.example) or pass --root")
    try:
        prepare(Path(args.root), args.out, args.workers)
    except DataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
