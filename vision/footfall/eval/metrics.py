"""Tracking metrics (py-motmetrics) and count error.

MOTA  = 1 - (misses + false positives + id switches) / ground-truth boxes. Dominated by detection.
IDF1  = how long each person keeps the same id. The one that matters for counting.
IDSW  = times a person's id changed. Each one can become a double count at the line.

Like the official MOTChallenge eval, predictions that match a distractor (static person,
person on a bike, reflection) are dropped before scoring. Numbers are close to TrackEval's but
not guaranteed identical.
"""
import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment

from footfall.eval.mot17 import DISTRACTORS, PEDESTRIAN
from footfall.geometry import iou_matrix

SUMMARY = ["mota", "idf1", "num_switches", "precision", "recall", "num_false_positives", "num_misses",
           "mostly_tracked", "num_unique_objects"]


def accumulate(gt, pred, frames):
    """gt: full gt.txt DataFrame (with x1..y2). pred: DataFrame frame,id,x1..y2. frames: MOT frame numbers scored."""
    acc = mm.MOTAccumulator(auto_id=False)
    gt = gt[gt.frame.isin(frames)]
    gt_by, pred_by = dict(tuple(gt.groupby("frame"))), dict(tuple(pred.groupby("frame")))
    empty = gt.iloc[:0]
    for f in frames:
        g, p = gt_by.get(f, empty), pred_by.get(f, pred.iloc[:0])
        peds = g[(g.flag == 1) & (g.cls == PEDESTRIAN)]
        keep = _drop_distractor_matches(g, p)
        p = p[keep]
        boxes_g, boxes_p = peds[["x1", "y1", "x2", "y2"]].values, p[["x1", "y1", "x2", "y2"]].values
        iou = iou_matrix(boxes_g, boxes_p)
        dist = np.where(iou >= 0.5, 1 - iou, np.nan)  # NaN = cannot match
        acc.update(peds.id.values, p.id.values, dist, frameid=f)
    return acc


def _drop_distractor_matches(g, p):
    """Match predictions to all gt boxes at IoU >= 0.5; drop those whose match is a distractor."""
    keep = np.ones(len(p), bool)
    if len(g) == 0 or len(p) == 0:
        return keep
    iou = iou_matrix(p[["x1", "y1", "x2", "y2"]].values, g[["x1", "y1", "x2", "y2"]].values)
    rows, cols = linear_sum_assignment(-iou)
    distractor = g.cls.isin(DISTRACTORS).values
    for r, c in zip(rows, cols):
        if iou[r, c] >= 0.5 and distractor[c]:
            keep[r] = False
    return keep


def summarise(accs, names):
    mh = mm.metrics.create()
    df = mh.compute_many(accs, names=names, metrics=SUMMARY, generate_overall=len(accs) > 1)
    return df


def count_error(true, pred):
    """Both {line: {"in": n, "out": n}}. Returns totals and absolute error over all lines and directions."""
    t = sum(v for line in true.values() for v in line.values())
    p = sum(v for line in pred.values() for v in line.values())
    abs_err = sum(abs(pred[l][k] - true[l][k]) for l in true for k in true[l])
    return {"true_count": t, "pred_count": p, "count_abs_err": abs_err,
            "count_err_pct": 100 * abs_err / t if t else 0.0}
