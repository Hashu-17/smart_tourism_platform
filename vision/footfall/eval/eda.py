"""What makes MOT17 hard for a counter, from the labels alone (no images needed).

python -m footfall.eval.eda --mot-root data/MOT17/train --out docs/eda
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from footfall.eval.mot17 import DISTRACTORS, STATIC_CAMERA, SPLITS, find_sequences, true_counts

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def gaps(tracks):
    """Occlusion gaps: frames where an id is labelled but less than 25% visible, per track."""
    hidden = tracks[tracks.vis < 0.25].groupby("id").size()
    return hidden.reindex(tracks.id.unique(), fill_value=0)


def sequence_stats(seq):
    gt = seq.gt()
    ped = gt[(gt.flag == 1) & (gt.cls == 1)]
    per_frame = ped.groupby("frame").size()
    length_s = ped.groupby("id").size() / seq.fps
    counts = true_counts(seq)
    split = next(k for k, v in SPLITS.items() if seq.short in v)
    return {
        "sequence": seq.short, "split": split, "camera": "static" if seq.short in STATIC_CAMERA else "moving",
        "resolution": f"{seq.width}x{seq.height}", "fps": seq.fps, "seconds": round(seq.length / seq.fps, 1),
        "people": ped.id.nunique(),
        "per_frame_mean": round(per_frame.mean(), 1), "per_frame_max": int(per_frame.max()),
        "box_h_median_px": int(ped.h.median()),
        "small_boxes_pct": round(100 * (ped.h < 0.1 * seq.height).mean(), 1),
        "occluded_boxes_pct": round(100 * (ped.vis < 0.5).mean(), 1),
        "tracks_hidden_pct": round(100 * (gaps(ped) > 0).mean(), 1),
        "track_median_s": round(length_s.median(), 1),
        "distractor_boxes": int(gt.cls.isin(DISTRACTORS).sum()),
        "line_crossings": sum(v for line in counts.values() for v in line.values()),
    }


def plots(seqs, out):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for seq in seqs:
        ped = seq.pedestrians()
        ax[0].hist(ped.h / seq.height, bins=40, histtype="step", label=seq.short, density=True)
        ax[1].hist(ped.vis, bins=20, histtype="step", label=seq.short, density=True)
        ax[2].plot(ped.groupby("frame").size().values, label=seq.short, lw=1)
    ax[0].set(title="Box height / image height", xlabel="relative height", xlim=(0, 1))
    ax[1].set(title="Visibility (1 = fully visible)", xlabel="visibility")
    ax[2].set(title="People per frame", xlabel="frame")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "mot17_eda.png", dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mot-root", required=True)
    ap.add_argument("--out", default="docs/eda")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = find_sequences(args.mot_root)
    df = pd.DataFrame([sequence_stats(s) for s in seqs])
    df.to_csv(out / "mot17_stats.csv", index=False)
    plots(seqs, out)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False))
    ped = pd.concat([s.pedestrians().assign(H=s.height) for s in seqs])
    print(f"\nall: {len(ped)} boxes, {np.mean(ped.vis < 0.5):.1%} under half visible, "
          f"{np.mean(ped.h < 0.1 * ped.H):.1%} shorter than 10% of the frame")


if __name__ == "__main__":
    main()
