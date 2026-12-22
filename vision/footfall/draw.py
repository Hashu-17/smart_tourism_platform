"""Overlays: boxes with ids, motion trails, counting lines with their "in" arrow, zones and a count panel."""
from collections import defaultdict, deque

import cv2
import numpy as np

from footfall.counting import LineCounter, ZoneCounter
from footfall.geometry import anchor_point

YELLOW, WHITE, BLACK = (0, 255, 255), (255, 255, 255), (0, 0, 0)


def color(i):
    rng = np.random.default_rng(int(i))
    return tuple(int(c) for c in rng.integers(60, 255, 3))


class Overlay:
    def __init__(self, labels=None, trail=30):
        self.labels = labels or {}
        self.trails = defaultdict(lambda: deque(maxlen=trail))

    def __call__(self, frame, tracks, counters, fps=None):
        for x1, y1, x2, y2, tid, conf, cls in tracks:
            c = color(tid)
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, c, 2)
            text = f"{self.labels.get(int(cls), '')} {int(tid)}".strip()
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), c, -1)
            cv2.putText(frame, text, (p1[0] + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1, cv2.LINE_AA)
            trail = self.trails[int(tid)]
            trail.append(tuple(int(v) for v in anchor_point((x1, y1, x2, y2))))
            if len(trail) > 1:
                cv2.polylines(frame, [np.array(trail, np.int32)], False, c, 2)

        panel = []
        for counter in counters:
            if isinstance(counter, LineCounter):
                draw_line(frame, counter)
                panel.append(f"{counter.name}: in {counter.counts['in']}  out {counter.counts['out']}")
            elif isinstance(counter, ZoneCounter):
                draw_zone(frame, counter.polygon)
                panel.append(f"{counter.name}: in {counter.counts['enter']}  out {counter.counts['exit']}"
                             f"  now {counter.occupancy}")
        if fps:
            panel.append(f"{fps:.1f} FPS")
        for i, text in enumerate(panel):
            y = 28 + 26 * i
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 4, cv2.LINE_AA)
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        return frame


def draw_line(frame, counter):
    a, b = np.array(counter.a, float), np.array(counter.b, float)
    cv2.line(frame, tuple(a.astype(int)), tuple(b.astype(int)), YELLOW, 2)
    mid = (a + b) / 2
    tip = mid + 40 * counter.in_dir / max(np.linalg.norm(counter.in_dir), 1e-9)
    cv2.arrowedLine(frame, tuple(mid.astype(int)), tuple(tip.astype(int)), YELLOW, 2, tipLength=0.4)


def draw_zone(frame, polygon):
    pts = np.array(polygon, np.int32)
    shade = frame.copy()
    cv2.fillPoly(shade, [pts], YELLOW)
    cv2.addWeighted(shade, 0.15, frame, 0.85, 0, frame)
    cv2.polylines(frame, [pts], True, YELLOW, 2)
