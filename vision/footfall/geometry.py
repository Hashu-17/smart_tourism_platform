"""Small geometry helpers shared by tracking, counting and evaluation."""
import numpy as np

DIRECTIONS = {"lr": (1, 0), "rl": (-1, 0), "tb": (0, 1), "bt": (0, -1)}


def iou_matrix(a, b):
    """Pairwise IoU between Nx4 and Mx4 boxes in x1,y1,x2,y2."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def anchor_point(box, anchor="foot"):
    """Point of a box used for counting. Feet are on the floor plane, so they cross lines cleanly."""
    x1, y1, x2, y2 = box[:4]
    if anchor == "foot":
        return (x1 + x2) / 2, y2
    return (x1 + x2) / 2, (y1 + y2) / 2


def side(p, a, b):
    """Sign of point p relative to the directed line a->b (cross product)."""
    return np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def segments_intersect(p, q, a, b):
    """True if segment p-q properly crosses segment a-b."""
    return side(p, a, b) * side(q, a, b) < 0 and side(a, p, q) * side(b, p, q) < 0


def point_in_polygon(p, poly):
    """Ray casting: count edges crossed by a ray going right from p."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside
