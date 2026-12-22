"""Directional line counting and polygon zones.

Both counters take tracks as (track_id, box) pairs and keep only the last anchor point per id,
so they work the same on live tracks and on ground-truth tracks during evaluation.
"""
from dataclasses import dataclass, field

import numpy as np

from footfall.geometry import DIRECTIONS, anchor_point, point_in_polygon


@dataclass
class Event:
    frame: int
    track_id: int
    counter: str
    kind: str  # "in" / "out" for lines, "enter" / "exit" for zones


@dataclass
class LineCounter:
    """Counts tracks whose anchor moves from one side of the segment a-b to the other.

    direction says which way is "in": lr, rl, tb, bt, or any (then "in" is the left side of a->b).
    margin is a dead band around the line, as a fraction of the box height: a side change only
    counts once the anchor is clearly past the line, so jittering boxes don't flip back and forth.
    With once_per_id a track is counted at most once per direction.
    """
    a: tuple
    b: tuple
    direction: str = "any"
    name: str = "line"
    anchor: str = "foot"
    margin: float = 0.1
    once_per_id: bool = True
    counts: dict = field(default_factory=lambda: {"in": 0, "out": 0})
    _side: dict = field(default_factory=dict)
    _counted: set = field(default_factory=set)

    def __post_init__(self):
        a, b = np.array(self.a, float), np.array(self.b, float)
        self.length = np.linalg.norm(b - a)
        self.along = (b - a) / self.length
        normal = np.array([self.along[1], -self.along[0]])  # left of a->b in image coordinates
        if self.direction != "any":
            dot = normal @ np.array(DIRECTIONS[self.direction])
            if abs(dot) < 1e-6:
                raise ValueError(f"{self.name}: direction {self.direction} runs along the line, not across it")
            normal = normal if dot > 0 else -normal
        self.in_dir = normal

    def update(self, tracks, frame):
        events = []
        for tid, box in tracks:
            rel = np.subtract(anchor_point(box, self.anchor), self.a)
            dist, pos = rel @ self.in_dir, rel @ self.along
            band = self.margin * (box[3] - box[1])
            if abs(dist) < band:
                continue
            side = 1 if dist > 0 else -1
            prev = self._side.get(tid)
            self._side[tid] = side
            if prev is None or prev == side or not -band <= pos <= self.length + band:
                continue  # first sighting, same side, or went round the end of the line
            kind = "in" if side > 0 else "out"
            if self.once_per_id and (tid, kind) in self._counted:
                continue
            self._counted.add((tid, kind))
            self.counts[kind] += 1
            events.append(Event(frame, tid, self.name, kind))
        return events


@dataclass
class ZoneCounter:
    """Entries, exits and live occupancy of a polygon."""
    polygon: list
    name: str = "zone"
    anchor: str = "foot"
    counts: dict = field(default_factory=lambda: {"enter": 0, "exit": 0})
    occupancy: int = 0
    _inside: dict = field(default_factory=dict)
    _counted: set = field(default_factory=set)

    def update(self, tracks, frame):
        events, occupancy = [], 0
        for tid, box in tracks:
            inside = point_in_polygon(anchor_point(box, self.anchor), self.polygon)
            occupancy += inside
            was = self._inside.get(tid)
            self._inside[tid] = inside
            if was is None or was == inside:
                continue
            kind = "enter" if inside else "exit"
            if (tid, kind) in self._counted:
                continue
            self._counted.add((tid, kind))
            self.counts[kind] += 1
            events.append(Event(frame, tid, self.name, kind))
        self.occupancy = occupancy
        return events


def crosses(a, b, direction):
    """True if a line from a to b can be crossed in this direction (it is not parallel to it)."""
    if direction == "any":
        return True
    (dx, dy), (ux, uy) = np.subtract(b, a), DIRECTIONS[direction]
    return abs(dx * uy - dy * ux) > 1e-6


def build_counters(scene):
    """Counters from a scene dict: {"lines": [{"a", "b", "direction", "name"}], "zones": [{"polygon", "name"}]}."""
    counters = [LineCounter(tuple(l["a"]), tuple(l["b"]), l.get("direction", "any"), l.get("name", f"line{i}"))
                for i, l in enumerate(scene.get("lines", []))]
    counters += [ZoneCounter([tuple(p) for p in z["polygon"]], z.get("name", f"zone{i}"))
                 for i, z in enumerate(scene.get("zones", []))]
    return counters
