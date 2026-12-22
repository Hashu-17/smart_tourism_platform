"""Run the counting pipeline over MOT17 sequences for a grid of configurations.

python -m footfall.eval.benchmark --mot-root data/MOT17/train \
    --models yolov8n.pt yolov8s.pt --trackers sort bytetrack --reid none msmt17 imagenet --skip 1 3

YOLO runs once per (model, image size, sequence) at conf 0.1 and is cached, so the tracker,
ReID and frame-skip variants reuse it. SORT then keeps boxes >= 0.3; ByteTrack uses the low ones too.
The same Pipeline class as the live counter is used, so what is measured is what runs.
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from footfall.eval.metrics import accumulate, count_error, summarise
from footfall.eval.mot17 import SPLITS, find_sequences, line_counters, to_frame, true_counts
from footfall.pipeline import Pipeline, make_tracker

CACHE = Path("runs/cache")
SORT_CONF = 0.3


def detections(weights, imgsz, seq, device=None):
    """-> (list of Nx6 arrays per frame, detect ms per frame). Cached on disk."""
    path = CACHE / f"{Path(weights).stem}_{imgsz}_{seq.short}.npz"
    if path.exists():
        z = np.load(path)
        rows, ms = z["rows"], z["ms"]
    else:
        from footfall.detector import Detector
        det = Detector(weights, [0], conf=0.1, imgsz=imgsz, device=device)
        out, ms = [], []
        for i, frame in seq.frames():
            t = time.perf_counter()
            d = det(frame)
            ms.append(1000 * (time.perf_counter() - t))
            out.append(np.c_[np.full(len(d), i), d])
        rows, ms = np.vstack(out) if out else np.empty((0, 7)), np.array(ms)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, rows=rows, ms=ms)
    per_frame = [rows[rows[:, 0] == i, 1:] for i in range(seq.length)]
    return per_frame, ms


class CachedDetector:
    def __init__(self, per_frame, min_conf):
        self.per_frame, self.min_conf, self.i = per_frame, min_conf, 0

    def __call__(self, frame):
        d = self.per_frame[self.i]
        return d[d[:, 4] >= self.min_conf]


_embedders = {}


def fps(row):
    """Frames per second of detect + track + reid + count, excluding video decoding."""
    return 1000 / sum(v for k, v in row.items() if k.startswith("ms_"))


def run_one(seq, weights, imgsz, tracker_name, reid, skip, reid_threshold, margin=0.1, device=None):
    per_frame, det_ms = detections(weights, imgsz, seq, device)
    detector = CachedDetector(per_frame, SORT_CONF if tracker_name == "sort" else 0.1)
    linker = None
    if reid != "none":
        from footfall.reid import OSNetEmbedder, ReIDLinker
        if reid not in _embedders:
            _embedders[reid] = OSNetEmbedder("osnet_x0_25", reid, device)
        linker = ReIDLinker(_embedders[reid], threshold=reid_threshold, max_gap=int(5 * seq.fps))
    pipe = Pipeline(detector, make_tracker(tracker_name, seq.fps / skip), line_counters(seq.lines(), margin), linker, skip)

    rows = []
    frames = seq.frames(skip) if linker else ((i, None) for i in range(0, seq.length, skip))
    for i, frame in frames:
        detector.i = i
        tracks, _ = pipe.process(frame, i)
        rows += [(i + 1, int(t[4]), *t[:4]) for t in tracks]
    pred = to_frame(rows)
    pred_counts = {c.name: dict(c.counts) for c in pipe.counters}
    timing = pipe.stage_ms()
    timing["detect"] = float(np.median(det_ms))
    return pred, pred_counts, timing, (linker.relinks if linker else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mot-root", required=True, help="path to MOT17/train")
    ap.add_argument("--seqs", nargs="+", default=SPLITS["test"])
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt"])
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640])
    ap.add_argument("--trackers", nargs="+", default=["sort", "bytetrack"])
    ap.add_argument("--reid", nargs="+", default=["none", "msmt17"], help="none, msmt17, imagenet")
    ap.add_argument("--skip", nargs="+", type=int, default=[1])
    ap.add_argument("--reid-threshold", nargs="+", type=float, default=[0.7])
    ap.add_argument("--margin", type=float, default=0.1, help="line dead band, fraction of box height")
    ap.add_argument("--device")
    ap.add_argument("--out", default="runs/benchmark.csv")
    args = ap.parse_args()

    seqs = find_sequences(args.mot_root, args.seqs)
    truth = {s.short: true_counts(s, args.margin) for s in seqs}
    gts = {s.short: s.gt() for s in seqs}
    results = []
    grid = itertools.product(args.models, args.imgsz, args.trackers, args.reid, args.reid_threshold, args.skip)
    seen = set()
    for weights, imgsz, trk, reid, thr, skip in grid:
        thr = thr if reid != "none" else None
        if (weights, imgsz, trk, reid, thr, skip) in seen:
            continue  # thresholds only vary ReID runs
        seen.add((weights, imgsz, trk, reid, thr, skip))
        cfg = {"model": Path(weights).stem, "imgsz": imgsz, "tracker": trk, "reid": reid, "threshold": thr,
               "skip": skip}
        accs, names, per_seq = [], [], []
        for seq in seqs:
            pred, counts, timing, relinks = run_one(seq, weights, imgsz, trk, reid, skip, thr, args.margin,
                                                    args.device)
            accs.append(accumulate(gts[seq.short], pred, list(range(1, seq.length + 1, skip))))
            names.append(seq.short)
            per_seq.append({**count_error(truth[seq.short], counts), "relinks": relinks,
                            **{f"ms_{k}": v for k, v in timing.items()}})
        summary = summarise(accs, names)
        for name, extra in zip(names, per_seq):
            results.append({**cfg, "seq": name, **summary.loc[name].to_dict(), **extra, "fps": fps(extra)})
        per = pd.DataFrame(per_seq)
        row = {**cfg, "seq": "OVERALL", **summary.loc["OVERALL" if len(seqs) > 1 else names[0]].to_dict(),
               **per.filter(like="ms_").mean().to_dict()}
        for k in ("true_count", "pred_count", "count_abs_err", "relinks"):
            row[k] = int(per[k].sum())
        row["count_err_pct"] = 100 * row["count_abs_err"] / max(row["true_count"], 1)
        row["fps"] = fps(row)
        results.append(row)
        print(f"{cfg}: MOTA {row['mota']:.3f} IDF1 {row['idf1']:.3f} IDSW {int(row['num_switches'])} "
              f"count err {row['count_err_pct']:.1f}% ({int(row['pred_count'])}/{int(row['true_count'])}) "
              f"{row['fps']:.1f} FPS")

    df = pd.DataFrame(results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    cols = ["model", "imgsz", "tracker", "reid", "threshold", "skip", "mota", "idf1", "num_switches", "count_err_pct", "fps"]
    print(df[df.seq == "OVERALL"][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
