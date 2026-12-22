"""SORT: a constant-velocity Kalman filter per track + Hungarian matching on IoU.

Written from the paper (Bewley et al., 2016) rather than vendored, so every line can be explained.
State is [cx, cy, area, aspect, vx, vy, v_area]; aspect ratio is assumed constant.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from footfall.geometry import iou_matrix

F = np.eye(7)
F[0, 4] = F[1, 5] = F[2, 6] = 1.0
H = np.eye(4, 7)
Q = np.diag([1, 1, 1, 1, 0.01, 0.01, 1e-4])
R = np.diag([1, 1, 10, 10])


def to_z(box):
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w * h, w / max(h, 1e-6)])


def to_box(x):
    area, aspect = max(x[2], 1e-6), max(x[3], 1e-6)
    w = np.sqrt(area * aspect)
    h = area / w
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


class KalmanTrack:
    def __init__(self, det, track_id):
        self.x = np.r_[to_z(det[:4]), 0, 0, 0]
        self.P = np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4]).astype(float)
        self.id = track_id
        self.conf, self.cls = det[4], det[5]
        self.hits, self.age, self.since_update = 1, 0, 0

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1
        self.since_update += 1
        return to_box(self.x)

    def update(self, det):
        y = to_z(det[:4]) - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ H) @ self.P
        self.conf, self.cls = det[4], det[5]
        self.hits += 1
        self.since_update = 0

    @property
    def box(self):
        return to_box(self.x)


class Sort:
    """update(dets Nx6 [x1,y1,x2,y2,conf,cls]) -> Mx7 [x1,y1,x2,y2,id,conf,cls]."""

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age, self.min_hits, self.iou_threshold = max_age, min_hits, iou_threshold
        self.tracks = []
        self.frame = 0
        self._next_id = 1

    def update(self, dets, frame=None):
        self.frame += 1
        dets = np.asarray(dets, dtype=float).reshape(-1, 6)
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
        matches, unmatched = associate(dets[:, :4], predicted, self.iou_threshold)
        for d, t in matches:
            self.tracks[t].update(dets[d])
        for d in unmatched:
            self.tracks.append(KalmanTrack(dets[d], self._next_id))
            self._next_id += 1
        self.tracks = [t for t in self.tracks if t.since_update <= self.max_age]
        out = [np.r_[t.box, t.id, t.conf, t.cls] for t in self.tracks
               if t.since_update == 0 and (t.hits >= self.min_hits or self.frame <= self.min_hits)]
        return np.array(out).reshape(-1, 7)


def associate(det_boxes, trk_boxes, iou_threshold):
    """Hungarian assignment maximising IoU. Returns matched (det, trk) pairs and unmatched det indices."""
    if len(trk_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(det_boxes)))
    iou = iou_matrix(det_boxes, trk_boxes)
    rows, cols = linear_sum_assignment(-iou)
    matches = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold]
    matched = {r for r, _ in matches}
    return matches, [d for d in range(len(det_boxes)) if d not in matched]
