"""ByteTrack through Ultralytics' implementation, behind the same interface as Sort.

ByteTrack's idea: SORT throws away low-confidence boxes, but a half-occluded person often
scores 0.1-0.3. ByteTrack matches high-score boxes first, then uses the low-score ones only to
extend existing tracks. So the detector must run with a low threshold (0.1) for it to help.
"""
from types import SimpleNamespace

import numpy as np


class _Dets:
    """The minimal Results-like object BYTETracker reads: conf, cls, xywh and boolean indexing."""

    def __init__(self, dets):
        self.data = dets

    @property
    def conf(self):
        return self.data[:, 4]

    @property
    def cls(self):
        return self.data[:, 5]

    @property
    def xywh(self):
        d = self.data
        return np.c_[(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2, d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return _Dets(self.data[idx])


class ByteTrack:
    def __init__(self, fps=30, high=0.25, low=0.1, new_track=0.25, buffer_s=1.0, match=0.8):
        from ultralytics.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(track_high_thresh=high, track_low_thresh=low, new_track_thresh=new_track,
                               track_buffer=max(1, int(buffer_s * fps)), match_thresh=match, fuse_score=True)
        self.tracker = BYTETracker(args)

    def update(self, dets, frame=None):
        """dets Nx6 [x1,y1,x2,y2,conf,cls] -> Mx7 [x1,y1,x2,y2,id,conf,cls]."""
        dets = np.asarray(dets, dtype=float).reshape(-1, 6)
        out = self.tracker.update(_Dets(dets), frame)
        return np.asarray(out, dtype=float).reshape(-1, 8)[:, :7]
