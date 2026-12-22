"""Vehicle tracking + plate detection + OCR, with one final plate per vehicle.

A plate is read many times while the car crosses the frame. Most reads are partial or blurred,
so each read is scored and the reads of one track are combined:
  score = OCR confidence + 0.15 * plate detector confidence + 0.10 * sharpness, halved if the text
          does not fit the plate layout
  final = weighted vote over valid reads ("vote"), or the single best read ("best").
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from alpr.ocr import sharpness


@dataclass
class Read:
    frame: int
    text: str
    score: float
    valid: bool
    crop: np.ndarray = field(repr=False, default=None)


def plate_owner(plate_box, vehicles):
    """Index of the vehicle box containing the plate centre (smallest one if nested), else None."""
    cx, cy = (plate_box[0] + plate_box[2]) / 2, (plate_box[1] + plate_box[3]) / 2
    inside = [i for i, v in enumerate(vehicles) if v[0] <= cx <= v[2] and v[1] <= cy <= v[3]]
    if not inside:
        return None
    return min(inside, key=lambda i: (vehicles[i][2] - vehicles[i][0]) * (vehicles[i][3] - vehicles[i][1]))


def score(ocr_conf, det_conf, sharp, valid):
    return (ocr_conf + 0.15 * det_conf + 0.10 * sharp) * (1.0 if valid else 0.5)


def combine(reads, method="vote"):
    """Final (text, score) for one vehicle from all its reads."""
    if not reads:
        return "", 0.0
    best = max(reads, key=lambda r: r.score)
    if method == "best":
        return best.text, best.score
    if method == "first":
        return reads[0].text, reads[0].score
    votes = Counter()
    for r in reads:
        if r.valid:
            votes[r.text] += r.score
    if not votes:
        return best.text, best.score
    text, total = votes.most_common(1)[0]
    return text, total / sum(votes.values())


def settled(reads, agree):
    counts = Counter(r.text for r in reads if r.valid)
    return bool(counts) and counts.most_common(1)[0][1] >= agree


class PlateReader:
    def __init__(self, vehicle_detector, tracker, plate_detector, ocr, min_plate_w=40, agree=3, pad=0.08):
        self.vehicles, self.tracker, self.plates, self.ocr = vehicle_detector, tracker, plate_detector, ocr
        self.min_plate_w, self.agree, self.pad = min_plate_w, agree, pad
        self.reads = defaultdict(list)
        self.cls = {}

    def process(self, frame, idx):
        """-> (vehicle tracks Mx7, list of (track id, plate box, Read))."""
        tracks = self.tracker.update(self.vehicles(frame), frame)
        for t in tracks:
            self.cls[int(t[4])] = int(t[6])
        found = []
        if len(tracks) == 0:
            return tracks, found
        h, w = frame.shape[:2]
        for p in self.plates(frame):
            owner = plate_owner(p, tracks)
            if owner is None or p[2] - p[0] < self.min_plate_w:
                continue
            tid = int(tracks[owner][4])
            if settled(self.reads[tid], self.agree):
                continue  # enough reads agree for this car: skip OCR, it is the slow step
            dx, dy = self.pad * (p[2] - p[0]), self.pad * (p[3] - p[1])
            x1, y1 = int(max(p[0] - dx, 0)), int(max(p[1] - dy, 0))
            x2, y2 = int(min(p[2] + dx, w)), int(min(p[3] + dy, h))
            crop = frame[y1:y2, x1:x2]
            text, conf, valid = self.ocr(crop)
            if not text:
                continue
            read = Read(idx, text, score(conf, p[4], sharpness(crop), valid), valid, crop)
            self.reads[tid].append(read)
            found.append((tid, p[:4], read))
        return tracks, found

    def results(self, method="vote"):
        out = []
        for tid, reads in self.reads.items():
            text, s = combine(reads, method)
            best = max(reads, key=lambda r: r.score)
            out.append({"vehicle_id": tid, "cls": self.cls.get(tid), "plate": text, "score": round(s, 3),
                        "reads": len(reads), "first_frame": reads[0].frame, "last_frame": reads[-1].frame,
                        "best_crop": best.crop})
        return out
