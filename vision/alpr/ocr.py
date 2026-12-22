"""Reading a plate crop: preprocessing, EasyOCR, and format-aware character correction.

EasyOCR = CRAFT text detector + CRNN recogniser trained on scene text. It handles skewed,
low-contrast plates better than Tesseract, which is built for clean scanned documents.
"""
import re

import cv2
import numpy as np

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "T": "7", "B": "8"}
TO_LETTER = {v: k for k, v in TO_DIGIT.items() if k not in "QDLT"} | {"4": "A"}

# Plate layouts as (character class, min length, max length). L = letter, D = digit.
FORMATS = {
    "IN": [("L", 2, 2), ("D", 1, 2), ("L", 0, 3), ("D", 4, 4)],  # MH 12 AB 1234
    "ID": [("L", 1, 2), ("D", 1, 4), ("L", 0, 3)],                # B 1234 XYZ
}


def sharpness(crop):
    """Variance of the Laplacian, squashed to 0..1. Blurry (motion, focus) crops score low."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(1 - np.exp(-cv2.Laplacian(gray, cv2.CV_64F).var() / 300))


def preprocess(crop, height=64):
    """Grayscale, upscale small plates to a fixed height, and equalise contrast locally (CLAHE)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    scale = height / max(gray.shape[0], 1)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(gray)


def clean(text):
    return re.sub(f"[^{ALNUM}]", "", text.upper())


def fit_format(text, fmt):
    """Smallest set of digit<->letter swaps (O->0, 8->B, ...) that makes text fit the layout.

    Dynamic programming over (position in text, segment, characters used in segment).
    Returns the corrected text, or None if no swap sequence fits.
    """
    segs = FORMATS[fmt]
    n, best = len(text), {}

    def convert(ch, cls):
        if cls == "D":
            return ch if ch.isdigit() else TO_DIGIT.get(ch)
        return ch if ch.isalpha() else TO_LETTER.get(ch)

    def solve(i, s, used):
        if s == len(segs):
            return (0, "") if i == n else None
        key = (i, s, used)
        if key in best:
            return best[key]
        cls, lo, hi = segs[s]
        options = []
        if used >= lo:  # close this segment
            options.append(solve(i, s + 1, 0))
        if used < hi and i < n and (c := convert(text[i], cls)) is not None:
            rest = solve(i + 1, s, used + 1)
            if rest is not None:
                options.append((rest[0] + (c != text[i]), c + rest[1]))
        options = [o for o in options if o is not None]
        best[key] = min(options) if options else None
        return best[key]

    out = solve(0, 0, 0)
    return out[1] if out else None


class PlateOCR:
    def __init__(self, fmt="IN", preprocess=True, gpu=False):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.fmt, self.do_preprocess = fmt, preprocess

    def __call__(self, crop):
        """-> (text, confidence, valid). valid means it fits the plate layout after correction."""
        img = preprocess(crop) if self.do_preprocess else crop
        parts = self.reader.readtext(img, allowlist=ALNUM, detail=1, paragraph=False)
        if not parts:
            return "", 0.0, False
        parts.sort(key=lambda p: (p[0][0][1] // (img.shape[0] / 2), p[0][0][0]))  # two-row plates: top row first
        text = clean("".join(p[1] for p in parts))
        conf = float(np.mean([p[2] for p in parts]))
        if self.fmt:
            fixed = fit_format(text, self.fmt)
            if fixed is not None:
                return fixed, conf, True
        return text, conf, False
