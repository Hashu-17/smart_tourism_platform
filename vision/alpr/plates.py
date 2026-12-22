"""Plate detector: download a public plate dataset, convert it to YOLO format, fine-tune YOLOv8n.

python -m alpr.plates prepare                     # -> data/plates/plates.yaml
python -m alpr.plates train --epochs 50           # -> runs/detect/plates/weights/best.pt
python -m alpr.plates val --weights runs/detect/plates/weights/best.pt

Dataset: Vehicle Registration Plates (Augmented Startups, Roboflow Universe, CC BY 4.0),
8,823 images from many countries, mirrored on Hugging Face as keremberke/license-plate-object-detection.
COCO has no plate class, so this model has to be trained; vehicles still use the COCO model.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import requests

HF = "https://huggingface.co/datasets/keremberke/license-plate-object-detection/resolve/main/data/"
OUT = Path("data/plates")
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def coco_to_yolo(coco, label_dir):
    """One .txt per image: class cx cy w h, normalised to 0..1."""
    images = {im["id"]: im for im in coco["images"]}
    lines = {im_id: [] for im_id in images}
    for a in coco["annotations"]:
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        if w > 1 and h > 1:
            lines[a["image_id"]].append(f"0 {(x + w / 2) / im['width']:.6f} {(y + h / 2) / im['height']:.6f} "
                                        f"{w / im['width']:.6f} {h / im['height']:.6f}")
    for im_id, rows in lines.items():
        (label_dir / (Path(images[im_id]["file_name"]).stem + ".txt")).write_text("\n".join(rows))
    return len(images), sum(map(len, lines.values()))


def prepare(out=OUT):
    for src, split in SPLITS.items():
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        if img_dir.exists() and any(img_dir.iterdir()):
            continue
        print(f"downloading {src}.zip")
        r = requests.get(HF + f"{src}.zip", timeout=600)
        r.raise_for_status()
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            coco = None
            for name in z.namelist():
                if name.endswith(".json"):
                    coco = json.loads(z.read(name))
                elif name.lower().endswith((".jpg", ".jpeg", ".png")):
                    (img_dir / Path(name).name).write_bytes(z.read(name))
        n_img, n_box = coco_to_yolo(coco, lbl_dir)
        print(f"{split}: {n_img} images, {n_box} plates")
    yaml = out / "plates.yaml"
    yaml.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n  0: plate\n")
    return yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "train", "val"])
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "prepare":
        print(prepare())
        return
    from ultralytics import YOLO
    data = str(OUT / "plates.yaml")
    if args.cmd == "train":
        r = YOLO(args.weights).train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                                     project="runs/detect", name="plates", patience=15)
        args.weights = str(Path(r.save_dir) / "weights" / "best.pt")
        print("best weights:", args.weights)
    m = YOLO(args.weights).val(data=data, imgsz=args.imgsz, split="test", plots=False)
    print({"mAP50": round(float(m.box.map50), 3), "mAP50-95": round(float(m.box.map), 3),
           "precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3)})


if __name__ == "__main__":
    main()
