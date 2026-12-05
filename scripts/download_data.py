"""Download the raw dataset files into data/raw and verify their checksums."""

import argparse
from pathlib import Path

from cellmeans.datasets import DATASETS, download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    for name in args.datasets:
        path = download(name, args.raw_dir)
        print(f"{name}: {path} ({path.stat().st_size / 1e6:.1f} MB, checksum ok)")


if __name__ == "__main__":
    main()
