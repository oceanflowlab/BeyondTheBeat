#!/usr/bin/env python3
"""Assemble training/validation/test shards from preprocessed tri-modal annotations."""
import argparse
from pathlib import Path
from beyond_beat.prepare import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=str(Path("data/raw")), help="Directory containing dataset_processed/ and dataset_raw/")
    parser.add_argument("--output", required=True, help="Destination directory for prepared dataset shards")
    parser.add_argument("--music-type", choices=["jukebox", "baseline"], default="jukebox")
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
