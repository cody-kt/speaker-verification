"""Check MUSAN and RIRS_NOISES and write their train/test manifests.

Data roots come from the arguments, or MUSAN_ROOT and RIRS_ROOT in the environment
or .env. See sv.data.noise_manifests for the split.
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from sv.data.manifests import DataError
from sv.data.noise_manifests import prepare_noise

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")  # existing env vars win

    # parser
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--musan", default=os.environ.get("MUSAN_ROOT"),
                        help="MUSAN folder (default: MUSAN_ROOT)")
    parser.add_argument("--rirs", default=os.environ.get("RIRS_ROOT"),
                        help="RIRS_NOISES folder (default: RIRS_ROOT)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.musan or not args.rirs:
        parser.error("set MUSAN_ROOT and RIRS_ROOT in .env (see .env.example) "
                     "or pass --musan and --rirs")
    
    try:
        prepare_noise(Path(args.musan), Path(args.rirs), args.out, args.workers)
    except DataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
