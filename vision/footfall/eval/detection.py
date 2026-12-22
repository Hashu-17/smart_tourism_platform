"""Person detection on MOT17: convert to YOLO format, measure mAP, fine-tune.

python -m footfall.eval.detection prepare --mot-root data/MOT17/train      # -> data/mot17_yolo/mot17.yaml
python -m footfall.eval.detection val --weights yolov8n.pt                  # mAP on the test sequences
python -m footfall.eval.detection train --weights yolov8n.pt --epochs 30    # fine-tune on train sequences

Labels: pedestrians, people on vehicles and static people (all look like people to a detector),
at least 25% visible. Boxes hidden behind others are annotated in MOT17 but nothing can see them.
"""
import argparse
from pathlib import Path

from footfall.eval.mot17 import PERSON_LIKE, SPLITS, find_sequences

OUT = Path("data/mot17_yolo")
MIN_VIS = 0.25


def prepare(mot_root, out=OUT, every=1):
    for split, names in SPLITS.items():
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for seq in find_sequences(mot_root, names):
            gt = seq.gt()
            gt = gt[gt.cls.isin(PERSON_LIKE) & (gt.vis >= MIN_VIS)]
            by_frame = dict(tuple(gt.groupby("frame")))
            for f in range(1, seq.length + 1, every):
                stem = f"{seq.short}_{f:06d}"
                link = img_dir / f"{stem}.jpg"
                if not link.exists():
                    link.symlink_to(seq.image(f).resolve())
                rows = by_frame.get(f)
                lines = []
                if rows is not None:
                    x1, y1 = rows.x1.clip(0, seq.width), rows.y1.clip(0, seq.height)
                    x2, y2 = rows.x2.clip(0, seq.width), rows.y2.clip(0, seq.height)
                    for a, b, c, d in zip(x1, y1, x2, y2):
                        if c - a > 1 and d - b > 1:
                            lines.append(f"0 {(a + c) / 2 / seq.width:.6f} {(b + d) / 2 / seq.height:.6f} "
                                         f"{(c - a) / seq.width:.6f} {(d - b) / seq.height:.6f}")
                (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))
    yaml = out / "mot17.yaml"
    yaml.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n  0: person\n")
    return yaml


def val(weights, data=OUT / "mot17.yaml", imgsz=640, split="test"):
    """COCO models predict 80 classes; classes=[0] keeps person, which is class 0 in both label sets."""
    from ultralytics import YOLO
    m = YOLO(weights).val(data=str(data), imgsz=imgsz, split=split, classes=[0], plots=False, verbose=False)
    return {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map), "precision": float(m.box.mp),
            "recall": float(m.box.mr)}


def train(weights, data=OUT / "mot17.yaml", epochs=30, imgsz=640, batch=16):
    from ultralytics import YOLO
    r = YOLO(weights).train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, project="runs/detect",
                            name=f"{Path(weights).stem}_mot17", patience=10, plots=True)
    return Path(r.save_dir) / "weights" / "best.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "val", "train"])
    ap.add_argument("--mot-root")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "prepare":
        print(prepare(args.mot_root))
    elif args.cmd == "val":
        print(val(args.weights, imgsz=args.imgsz))
    else:
        best = train(args.weights, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
        print("best weights:", best)
        print("test:", val(best, imgsz=args.imgsz))


if __name__ == "__main__":
    main()
