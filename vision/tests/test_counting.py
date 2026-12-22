import numpy as np
import pytest

from footfall.counting import LineCounter, ZoneCounter, build_counters, crosses
from footfall.geometry import iou_matrix, point_in_polygon


def box_at(x, y, h=40):
    """Box whose foot point is (x, y)."""
    return (x - 10, y - h, x + 10, y)


def walk(counter, tid, points, start=0):
    events = []
    for i, (x, y) in enumerate(points):
        events += counter.update([(tid, box_at(x, y))], start + i)
    return events


def test_iou_and_polygon():
    assert iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]).round(3).tolist() == \
        [[1.0, 0.333, 0.0]]
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square) and not point_in_polygon((15, 5), square)


def test_direction_decides_in_and_out():
    line = LineCounter((100, 0), (100, 200), direction="lr")
    walk(line, 1, [(80, 100), (95, 100), (105, 100), (120, 100)])
    walk(line, 2, [(120, 150), (105, 150), (95, 150), (80, 150)])
    assert line.counts == {"in": 1, "out": 1}
    flipped = LineCounter((100, 200), (100, 0), direction="rl")  # drawing order must not matter
    walk(flipped, 1, [(80, 100), (120, 100)])
    assert flipped.counts == {"in": 0, "out": 1}


def test_jitter_on_the_line_counts_once():
    line = LineCounter((100, 0), (100, 200), direction="lr", margin=0.1)  # band = 4 px for 40 px boxes
    xs = [80, 98, 103, 97, 102, 99, 104, 120]  # wobbling inside the band, then across
    events = walk(line, 1, [(x, 100) for x in xs])
    assert line.counts == {"in": 1, "out": 0} and len(events) == 1


def test_hovering_back_and_forth_counts_once_per_direction():
    line = LineCounter((100, 0), (100, 200), direction="lr")
    walk(line, 1, [(80, 100), (120, 100), (80, 100), (120, 100), (80, 100)])
    assert line.counts == {"in": 1, "out": 1}


def test_passing_beside_the_segment_is_not_a_crossing():
    line = LineCounter((100, 0), (100, 50), direction="lr")
    walk(line, 1, [(80, 150), (120, 150)])
    assert line.counts == {"in": 0, "out": 0}


def test_skipped_frames_still_count():
    line = LineCounter((100, 0), (100, 200), direction="lr")
    walk(line, 1, [(40, 100), (160, 100)])  # big jump, e.g. frame skip 5
    assert line.counts["in"] == 1


def test_zone_entries_exits_and_occupancy():
    zone = ZoneCounter([(0, 0), (100, 0), (100, 100), (0, 100)])
    zone.update([(1, box_at(-20, 50)), (2, box_at(50, 50))], 0)  # 2 starts inside: not an entry
    zone.update([(1, box_at(20, 50)), (2, box_at(50, 50))], 1)
    assert zone.counts == {"enter": 1, "exit": 0} and zone.occupancy == 2
    zone.update([(1, box_at(150, 50))], 2)
    assert zone.counts == {"enter": 1, "exit": 1} and zone.occupancy == 0


def test_build_from_scene_and_reject_parallel_direction():
    counters = build_counters({"lines": [{"a": [0, 0], "b": [0, 10], "direction": "rl"}],
                               "zones": [{"polygon": [[0, 0], [1, 0], [1, 1]]}]})
    assert [type(c).__name__ for c in counters] == ["LineCounter", "ZoneCounter"]
    assert np.allclose(counters[0].in_dir, [-1, 0])
    assert not crosses((0, 0), (0, 10), "tb")
    with pytest.raises(ValueError):
        LineCounter((0, 0), (0, 10), direction="tb")
