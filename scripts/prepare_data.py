"""Check VoxCeleb1 and write train_all/test manifests (path, speaker_id, duration).

The data root comes from --root, or VOXCELEB_ROOT in the environment or .env.
See sv.data.manifests for the expected layout.
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from sv.data.manifests import DataError, prepare

PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
