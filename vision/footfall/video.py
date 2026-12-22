"""Frame sources: files, webcams, RTSP/HTTP streams, YouTube links and the Raspberry Pi camera.

Files are read frame by frame (nothing dropped, so runs are repeatable). Live sources go through
a reader thread that keeps only the newest frame: if inference is slower than the camera,
we skip stale frames instead of building up latency.
"""
import queue
import threading
import time

import cv2


def open_source(spec, live=None, picam_size=(1280, 720)):
    """Returns (frames iterator of (index, frame), fps)."""
    if spec == "picam":
        return _picam(picam_size), 30.0
    if spec.isdigit():
        cap = cv2.VideoCapture(int(spec))
        live = True if live is None else live
    else:
        url = _youtube(spec) if "youtube.com" in spec or "youtu.be" in spec else spec
        cap = cv2.VideoCapture(url)
        live = spec.startswith(("rtsp://", "http")) if live is None else live
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {spec}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return (_latest(cap) if live else _sequential(cap)), fps


def _sequential(cap):
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1
    cap.release()


def _latest(cap):
    q = queue.Queue(maxsize=1)
    stop = threading.Event()

    def reader():
        i = 0
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            if q.full():
                try:
                    q.get_nowait()  # drop the stale frame
                except queue.Empty:
                    pass
            q.put((i, frame))
            i += 1
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    try:
        while (item := q.get()) is not None:
            yield item
    finally:
        stop.set()
        cap.release()


def _youtube(url):
    import yt_dlp
    with yt_dlp.YoutubeDL({"format": "best[height<=720]", "quiet": True}) as ydl:
        return ydl.extract_info(url, download=False)["url"]


def _picam(size):
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": size, "format": "RGB888"}))
    cam.start()
    time.sleep(1)  # let exposure settle
    i = 0
    try:
        while True:
            yield i, cam.capture_array()  # RGB888 in Picamera2 is BGR byte order, which OpenCV expects
            i += 1
    finally:
        cam.stop()
        cam.close()  # release the camera, otherwise the next run cannot open it
