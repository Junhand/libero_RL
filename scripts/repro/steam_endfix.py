#!/usr/bin/env python
"""STEAM label correction near the episode end ("correction D", results/steam_smolvla_libero10_task0_details.md 5.2).

The critic scores the pair (t, t+32). In the last 31 frames t+32 is clipped to the last frame, so the real gap
d = length-1-t is shorter than 32 and the score shrinks in proportion to d. This script
  * drops the frames with d < 8 (the training data loader skips frames without a label),
  * multiplies advantage_continuous by 32/d for 8 <= d < 32,
  * relabels with thresholds pooled per dataset type: top 30 % of rollout frames and top 80 % of demo frames.
It reads meta/advantages_<tag>.parquet of every dataset and writes meta/advantages_<tag>_endfix.parquet.

  python steam_endfix.py --tag n32e2000 --sft <dir> [<dir> ...] --rollout <dir> [<dir> ...]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tag", required=True)
ap.add_argument("--sft", nargs="+", type=Path, default=[])
ap.add_argument("--rollout", nargs="+", type=Path, default=[])
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--drop", type=int, default=8)
a = ap.parse_args()

for dirs, top in ((a.sft, 0.8), (a.rollout, 0.3)):
    if not dirs:
        continue
    frames = []
    for d in dirs:
        df = pd.read_parquet(d / "meta" / f"advantages_{a.tag}.parquet")
        end = df.groupby("episode_index")["frame_index"].transform("max")  # every frame incl. the last has a row
        gap = end - df["frame_index"]
        df = df[gap >= a.drop].copy()
        gap = gap[gap >= a.drop].to_numpy()
        df["advantage_continuous"] = df["advantage_continuous"] * np.where(gap < a.k, a.k / gap, 1.0)
        frames.append(df)
    threshold = np.percentile(np.concatenate([f["advantage_continuous"].to_numpy() for f in frames]), (1 - top) * 100)
    for d, df in zip(dirs, frames):
        df["advantage"] = df["advantage_continuous"] > threshold
        out = d / "meta" / f"advantages_{a.tag}_endfix.parquet"
        df.to_parquet(out, index=False)
        print(f"{out}: {len(df)} frames, positive {df['advantage'].mean():.1%} (threshold {threshold:.4f})")
