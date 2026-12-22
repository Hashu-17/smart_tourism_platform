"""Read number plates from a video, one result per vehicle.

python -m alpr.run --source traffic.mp4 --plates runs/detect/plates/weights/best.pt --show
python -m alpr.run --source traffic.mp4 --plates best.pt --format IN --csv plates.csv --save-crops crops/
"""
import argparse
import csv
from pathlib import Path

import cv2

from alpr.ocr import PlateOCR
from alpr.reader import PlateReader, combine
from footfall.detector import VEHICLES, Detector
from footfall.draw import Overlay
from footfall.trackers.sort import Sort
from footfall.video import open_source

LABELS = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--plates", required=True, help="plate detector weights (python -m alpr.plates train)")
    ap.add_argument("--vehicles", default="yolov8n.pt")
    ap.add_argument("--format", default="IN", help="plate layout for correction: IN, ID, or none")
    ap.add_argument("--method", choices=["vote", "best", "first"], default="vote")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--csv", default="plates.csv")
    ap.add_argument("--save-crops", help="folder for the best crop per vehicle, e.g. to label for OCR eval")
    args = ap.parse_args()

    reader = PlateReader(Detector(args.vehicles, VEHICLES, 0.4, args.imgsz), Sort(max_age=15),
                         Detector(args.plates, None, 0.3, args.imgsz),
                         PlateOCR(None if args.format == "none" else args.format))
    overlay = Overlay(LABELS)
    frames, _ = open_source(args.source)
    for idx, frame in frames:
        if idx % args.skip:
            continue
        tracks, found = reader.process(frame, idx)
        for tid, box, read in found:
            print(f"frame {idx}: vehicle {tid} {read.text} ({read.score:.2f}{'' if read.valid else ', invalid'})")
        if args.show:
            view = overlay(frame, tracks, [])
            for t in tracks:
                text, _ = combine(reader.reads.get(int(t[4]), []), args.method)
                if text:
                    cv2.putText(view, text, (int(t[0]), int(t[3]) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 0), 2, cv2.LINE_AA)
            for _, box, _ in found:
                cv2.rectangle(view, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
            cv2.imshow("alpr", view)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cv2.destroyAllWindows()

    rows = reader.results(args.method)
    if args.save_crops:
        Path(args.save_crops).mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, ["vehicle_id", "type", "plate", "score", "reads", "first_frame", "last_frame", "crop"])
        w.writeheader()
        for r in rows:
            crop = r.pop("best_crop")
            path = ""
            if args.save_crops and crop is not None:
                path = str(Path(args.save_crops) / f"vehicle_{r['vehicle_id']}.png")
                cv2.imwrite(path, crop)
            w.writerow({**r, "type": LABELS.get(r.pop("cls"), ""), "crop": path})
            print(r)
    print(f"{len(rows)} vehicles with a plate read -> {args.csv}")


if __name__ == "__main__":
    main()
