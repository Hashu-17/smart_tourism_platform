"""Draw counting lines and zones on the first frame and save them, so a fixed camera is set up once.

Keys: l = new line (click 2 points), z = new zone (click points, Enter to close),
      d = cycle the line's "in" direction, u = undo, s = save and start, Esc = quit.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from footfall.counting import build_counters, crosses
from footfall.draw import Overlay

DIRS = ["any", "lr", "rl", "tb", "bt"]


def load(path):
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def save(path, scene):
    Path(path).write_text(json.dumps(scene, indent=2))


def draw_scene(frame, scene=None, window="setup"):
    scene = scene or {"lines": [], "zones": []}
    mode, pending = ["line"], []

    def click(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pending.append((x, y))
        if mode[0] == "line" and len(pending) == 2:
            scene["lines"].append({"a": pending[0], "b": pending[1], "direction": "any",
                                   "name": f"line{len(scene['lines'])}"})
            pending.clear()

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, click)
    while True:
        view = Overlay()(frame.copy(), np.empty((0, 7)), build_counters(scene))
        for p in pending:
            cv2.circle(view, p, 4, (0, 255, 255), -1)
        if len(pending) > 1:
            cv2.polylines(view, [np.array(pending, np.int32)], False, (0, 255, 255), 1)
        cv2.putText(view, f"[{mode[0]}] l line  z zone  d direction  u undo  s save", (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("l"):
            mode[0] = "line"
            pending.clear()
        elif key == ord("z"):
            mode[0] = "zone"
            pending.clear()
        elif key in (13, 10) and mode[0] == "zone" and len(pending) >= 3:
            scene["zones"].append({"polygon": list(pending), "name": f"zone{len(scene['zones'])}"})
            pending.clear()
        elif key == ord("d") and scene["lines"]:
            line = scene["lines"][-1]
            i = DIRS.index(line["direction"])
            line["direction"] = next(d for d in DIRS[i + 1:] + DIRS[:i + 1] if crosses(line["a"], line["b"], d))
        elif key == ord("u"):
            if pending:
                pending.pop()
            elif scene["zones"] and mode[0] == "zone":
                scene["zones"].pop()
            elif scene["lines"]:
                scene["lines"].pop()
        elif key == ord("s") and (scene["lines"] or scene["zones"]):
            break
        elif key == 27:
            raise SystemExit
    cv2.destroyWindow(window)
    return scene
