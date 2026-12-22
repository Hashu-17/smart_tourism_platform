"""Detector speed on this machine (run it on the Pi for edge numbers).

python -m footfall.speed --source people1.mp4 --weights yolov8n.pt --imgsz 320 480 640 --export ncnn

Exports each size to NCNN (or onnx/openvino) and actually loads the exported model, then reports
mean latency and FPS per (format, size) over the same frames.
"""
import argparse
import time

import numpy as np

from footfall.detector import Detector, export
from footfall.video import open_source


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--imgsz", nargs="+", type=int, default=[320, 640])
    ap.add_argument("--export", nargs="*", default=[], help="ncnn, onnx, openvino")
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()

    frames = []
    for i, f in open_source(args.source, live=False)[0]:
        frames.append(f)
        if len(frames) == args.frames:
            break

    print(f"{'format':10} {'imgsz':>5} {'ms':>7} {'fps':>6} {'boxes/frame':>11}")
    for imgsz in args.imgsz:
        variants = [("pytorch", args.weights)] + [(fmt, export(args.weights, fmt, imgsz)) for fmt in args.export]
        for fmt, weights in variants:
            det = Detector(weights, conf=0.3, imgsz=imgsz)
            for f in frames[:5]:
                det(f)  # warm-up
            ms, boxes = [], []
            for f in frames:
                t = time.perf_counter()
                boxes.append(len(det(f)))
                ms.append(1000 * (time.perf_counter() - t))
            print(f"{fmt:10} {imgsz:5d} {np.mean(ms):7.1f} {1000 / np.mean(ms):6.1f} {np.mean(boxes):11.1f}")


if __name__ == "__main__":
    main()
