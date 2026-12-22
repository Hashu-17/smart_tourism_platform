"""OCR accuracy on labelled plate crops, with and without each processing step.

python -m alpr.eval_ocr --crops crops/ --format IN               # crops/labels.csv: file,text
python -m alpr.eval_ocr --crops plates/ --layout folders --format ID   # plates/<TEXT>/<any>.png

Exact match = whole plate right (what a parking or toll system needs).
CER = character edit distance / plate length (how close the misses are).
"""
import argparse
import csv
from pathlib import Path

import cv2
import pandas as pd

from alpr.ocr import PlateOCR, clean, fit_format


def edit_distance(a, b):
    """Levenshtein distance with a single rolling row."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def load(crops, layout):
    root = Path(crops)
    if layout == "folders":
        return [(p, clean(p.parent.name)) for p in sorted(root.glob("*/*")) if p.suffix.lower() in (".png", ".jpg")]
    with open(root / "labels.csv") as f:
        return [(root / r["file"], clean(r["text"])) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--layout", choices=["csv", "folders"], default="csv")
    ap.add_argument("--format", default="IN")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    items = load(args.crops, args.layout)[:args.limit]
    rows = []
    for pre in (False, True):
        ocr = PlateOCR(fmt=None, preprocess=pre)
        for path, truth in items:
            text, conf, _ = ocr(cv2.imread(str(path)))
            fixed = fit_format(text, args.format)
            for corrected, pred in ((False, text), (True, fixed if fixed is not None else text)):
                rows.append({"preprocess": pre, "format_fix": corrected, "file": path.name, "truth": truth,
                             "pred": pred, "exact": pred == truth,
                             "cer": edit_distance(pred, truth) / max(len(truth), 1)})
    df = pd.DataFrame(rows)
    summary = df.groupby(["preprocess", "format_fix"]).agg(exact=("exact", "mean"), cer=("cer", "mean"))
    print(f"{len(items)} crops\n", (summary * 100).round(1).rename(columns=lambda c: c + " %").to_string())
    Path("runs").mkdir(exist_ok=True)
    df.to_csv("runs/ocr_eval.csv", index=False)
    worst = df[(df.preprocess) & (df.format_fix) & (~df.exact)].head(10)
    if len(worst):
        print("\nexamples of misses:\n", worst[["truth", "pred"]].to_string(index=False))


if __name__ == "__main__":
    main()
