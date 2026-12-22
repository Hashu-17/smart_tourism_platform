"""detect -> track -> (re-identify) -> count, with per-stage timing for the speed benchmarks."""
import time
from collections import defaultdict

import numpy as np


def make_tracker(name, fps=30):
    if name == "sort":
        from footfall.trackers.sort import Sort
        return Sort()
    if name == "bytetrack":
        from footfall.trackers.bytetrack import ByteTrack
        return ByteTrack(fps=fps)
    raise ValueError(name)


class Pipeline:
    def __init__(self, detector, tracker, counters=(), linker=None, frame_skip=1):
        self.detector, self.tracker, self.linker = detector, tracker, linker
        self.counters, self.frame_skip = list(counters), frame_skip
        self.timings = defaultdict(list)

    def process(self, frame, idx):
        """Returns (tracks Mx7 [x1,y1,x2,y2,id,conf,cls], events) or None for skipped frames."""
        if idx % self.frame_skip:
            return None
        t0 = time.perf_counter()
        dets = self.detector(frame)
        t1 = time.perf_counter()
        tracks = self.tracker.update(dets, frame)
        t2 = time.perf_counter()
        if self.linker is not None:
            tracks = self.linker.update(tracks, frame, idx)
        t3 = time.perf_counter()
        pairs = [(int(t[4]), t[:4]) for t in tracks]
        events = [e for c in self.counters for e in c.update(pairs, idx)]
        t4 = time.perf_counter()
        for stage, dt in zip(("detect", "track", "reid", "count"), np.diff([t0, t1, t2, t3, t4])):
            self.timings[stage].append(dt)
        return tracks, events

    def fps(self, last=30):
        """Processed frames per second over the last n frames."""
        total = sum(np.array(v[-last:]) for v in self.timings.values()) if self.timings else []
        return 1 / np.mean(total) if len(total) else 0.0

    def stage_ms(self):
        """Mean, not median: ReID only runs on some frames and its cost must show up in FPS."""
        return {k: 1000 * float(np.mean(v)) for k, v in self.timings.items()}
