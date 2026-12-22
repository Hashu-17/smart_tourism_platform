"""MOT17 sequences: ground truth, frames, counting lines and true line-crossing counts.

MOT17 (motchallenge.net, CC BY-NC-SA 3.0) has every pedestrian boxed with a persistent id in
every frame, including through occlusion. Running our LineCounter over those ground-truth tracks
gives the exact number of people crossing a line, so count accuracy needs no hand labelling.

gt.txt columns: frame, id, x, y, w, h, flag (0 = ignore), class, visibility.
"""
import configparser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from footfall.counting import LineCounter

GT_COLS = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]
PEDESTRIAN = 1
PERSON_LIKE = {1, 2, 7}       # pedestrian, person on vehicle, static person: all look like people
DISTRACTORS = {2, 7, 8, 12}   # detections on these are neither rewarded nor penalised in tracking eval
STATIC_CAMERA = {"MOT17-02", "MOT17-04", "MOT17-09"}

# Split by sequence so no test scene is seen in training. The static-camera sequences are the
# test set because counting at a fixed line only makes sense for a fixed camera.
SPLITS = {"train": ["MOT17-05", "MOT17-10", "MOT17-11"], "val": ["MOT17-13"],
          "test": ["MOT17-02", "MOT17-04", "MOT17-09"]}


class Sequence:
    def __init__(self, path):
        self.path = Path(path)
        ini = configparser.ConfigParser()
        ini.read(self.path / "seqinfo.ini")
        s = ini["Sequence"]
        self.name = s["name"]
        self.short = "-".join(self.name.split("-")[:2])
        self.fps, self.length = float(s["frameRate"]), int(s["seqLength"])
        self.width, self.height = int(s["imWidth"]), int(s["imHeight"])
        self.img_dir, self.ext = self.path / s.get("imDir", "img1"), s.get("imExt", ".jpg")

    def gt(self):
        df = pd.read_csv(self.path / "gt" / "gt.txt", header=None, names=GT_COLS)
        df["x1"], df["y1"] = df.x, df.y
        df["x2"], df["y2"] = df.x + df.w, df.y + df.h
        return df

    def pedestrians(self):
        df = self.gt()
        return df[(df.flag == 1) & (df.cls == PEDESTRIAN)]

    def image(self, frame):
        return self.img_dir / f"{frame:06d}{self.ext}"

    def frames(self, skip=1):
        """Yields (index, BGR image); index is 0-based, MOT frame numbers are index + 1."""
        for i in range(0, self.length, skip):
            yield i, cv2.imread(str(self.image(i + 1)))

    def lines(self):
        """Vertical and horizontal lines at 25/50/75% of the frame: more crossings than one line gives."""
        w, h = self.width, self.height
        out = []
        for f in (0.25, 0.5, 0.75):
            out.append({"a": (w * f, 0), "b": (w * f, h), "direction": "lr", "name": f"v{int(f * 100)}"})
            out.append({"a": (0, h * f), "b": (w, h * f), "direction": "tb", "name": f"h{int(f * 100)}"})
        return out


def find_sequences(root, names=None, detector="FRCNN"):
    """MOT17 ships each sequence three times (one per public detector); the images are identical."""
    seqs = sorted(Path(root).glob(f"MOT17-*-{detector}"))
    return [Sequence(p) for p in seqs if names is None or "-".join(p.name.split("-")[:2]) in names]


def line_counters(lines, margin=0.1):
    return [LineCounter(tuple(l["a"]), tuple(l["b"]), l["direction"], l["name"], margin=margin) for l in lines]


def run_counters(tracks, lines, margin=0.1):
    """tracks: DataFrame with frame, id, x1, y1, x2, y2. -> {line name: {"in": n, "out": n}}."""
    counters = line_counters(lines, margin)
    for frame, rows in tracks.sort_values("frame").groupby("frame"):
        pairs = [(int(r.id), (r.x1, r.y1, r.x2, r.y2)) for r in rows.itertuples()]
        for c in counters:
            c.update(pairs, frame)
    return {c.name: dict(c.counts) for c in counters}


def true_counts(seq, margin=0.1):
    return run_counters(seq.pedestrians(), seq.lines(), margin)


def to_frame(rows):
    """List of (frame, id, x1, y1, x2, y2) -> DataFrame in the same layout as gt()."""
    return pd.DataFrame(np.asarray(rows, dtype=float).reshape(-1, 6),
                        columns=["frame", "id", "x1", "y1", "x2", "y2"]).astype({"frame": int, "id": int})
