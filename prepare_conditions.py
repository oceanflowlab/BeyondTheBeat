#!/usr/bin/env python3
"""Build pose-free music + lyric + motif condition files for inference on new songs."""
import argparse
from pathlib import Path
from beyond_beat.conditions import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, help="Path to input audio (.wav)")
    parser.add_argument("--lyrics", required=True, help="Path to timed lyrics + emotion + motif_times JSON")
    parser.add_argument("--output", required=True, help="Output .npz condition path")
    parser.add_argument("--music-type", choices=["jukebox", "baseline"], default="jukebox")
    parser.add_argument("--text-model", default="models/clip-ViT-B-32-multilingual-v1")
    parser.add_argument("--text-features", help="Optional precomputed [segments, 512] .npy text features")
    parser.add_argument("--cache", default=str(Path("cache/music_features")))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
