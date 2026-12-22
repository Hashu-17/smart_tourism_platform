"""YOLOv8 detector returning plain arrays, so trackers and evaluation don't depend on Ultralytics types."""
import numpy as np

PERSON = [0]
VEHICLES = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck


class Detector:
    """weights can be a .pt file or an exported model (e.g. yolov8n_ncnn_model/ for the Pi)."""

    def __init__(self, weights="yolov8n.pt", classes=PERSON, conf=0.3, imgsz=640, device=None):
        from ultralytics import YOLO
        self.model = YOLO(weights, task="detect")
        self.classes, self.conf, self.imgsz, self.device = classes, conf, imgsz, device

    def __call__(self, frame):
        """-> Nx6 array [x1, y1, x2, y2, conf, cls]."""
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, classes=self.classes,
                               device=self.device, verbose=False)[0]
        return r.boxes.data.cpu().numpy()[:, :6] if len(r.boxes) else np.empty((0, 6))


def export(weights="yolov8n.pt", fmt="ncnn", imgsz=320, half=False):
    """Export for edge devices and return the path to load with Detector(weights=path)."""
    from ultralytics import YOLO
    return YOLO(weights).export(format=fmt, imgsz=imgsz, half=half)
