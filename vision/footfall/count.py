"""Count people (or vehicles) crossing lines and entering zones.

python -m footfall.count --source people1.mp4 --show                      # SORT, no ReID
python -m footfall.count --source people1.mp4 --tracker bytetrack --reid --show
python -m footfall.count --source picam --weights yolov8n_ncnn_model --imgsz 320 --skip 2
"""
import argparse
import csv
import time

import cv2

from footfall import scene as scenes
from footfall.counting import build_counters
from footfall.detector import PERSON, VEHICLES, Detector
from footfall.draw import Overlay
from footfall.pipeline import Pipeline, make_tracker
from footfall.video import open_source

LABELS = {0: "person", 2: "car", 3: "motorbike", 5: "bus", 7: "truck"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, webcam index, rtsp/http/YouTube URL, or picam")
    ap.add_argument("--scene", default="scene.json", help="lines/zones file; drawn on the first frame if missing")
    ap.add_argument("--setup", action="store_true", help="redraw the scene even if the file exists")
    ap.add_argument("--target", choices=["person", "vehicle"], default="person")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--skip", type=int, default=1, help="process every n-th frame")
    ap.add_argument("--tracker", choices=["sort", "bytetrack"], default="sort")
    ap.add_argument("--reid", action="store_true", help="link lost tracks back by appearance (OSNet)")
    ap.add_argument("--reid-model", default="osnet_x0_25")
    ap.add_argument("--reid-weights", default="msmt17", help="msmt17, imagenet, or a .pth path")
    ap.add_argument("--reid-threshold", type=float, default=0.7)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", help="write the annotated video here")
    ap.add_argument("--log", help="append crossing events to this CSV")
    args = ap.parse_args()

    frames, fps = open_source(args.source)
    first = next(frames)
    scene = scenes.load(args.scene)
    if scene is None or args.setup:
        scene = scenes.draw_scene(first[1].copy(), scene)
        scenes.save(args.scene, scene)
    counters = build_counters(scene)

    linker = None
    if args.reid:
        from footfall.reid import OSNetEmbedder, ReIDLinker
        linker = ReIDLinker(OSNetEmbedder(args.reid_model, args.reid_weights), threshold=args.reid_threshold)
    detector = Detector(args.weights, PERSON if args.target == "person" else VEHICLES, args.conf, args.imgsz)
    pipe = Pipeline(detector, make_tracker(args.tracker, fps / args.skip), counters, linker, args.skip)
    overlay = Overlay(LABELS)

    writer = None
    log = open(args.log, "a", newline="") if args.log else None
    log_csv = csv.writer(log) if log else None

    def frames_with_first():
        yield first
        yield from frames

    for idx, frame in frames_with_first():
        out = pipe.process(frame, idx)
        if out is None:
            continue
        tracks, events = out
        for e in events:
            print(f"frame {e.frame}: id {e.track_id} {e.kind} at {e.counter}")
            if log_csv:
                log_csv.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), args.source, e.counter, e.kind, e.track_id])
        if args.show or args.save:
            view = overlay(frame, tracks, counters, pipe.fps())
            if args.save:
                if writer is None:
                    h, w = view.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps / args.skip, (w, h))
                writer.write(view)
            if args.show:
                cv2.imshow("footfall", view)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

    if writer:
        writer.release()
    if log:
        log.close()
    cv2.destroyAllWindows()
    for c in counters:
        print(c.name, c.counts, "| ReID relinks:", linker.relinks if linker else "-")
    print("mean ms per stage:", {k: round(v, 1) for k, v in pipe.stage_ms().items()})


if __name__ == "__main__":
    main()
