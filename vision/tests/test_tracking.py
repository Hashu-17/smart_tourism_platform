import numpy as np

from footfall.counting import LineCounter
from footfall.pipeline import Pipeline
from footfall.reid import ReIDLinker
from footfall.trackers.sort import Sort


def det(x, y, w=20, h=60, conf=0.9):
    return [x, y, x + w, y + h, conf, 0]


def test_sort_keeps_ids_for_two_walkers():
    sort = Sort(min_hits=1)
    for f in range(20):
        out = sort.update(np.array([det(10 + 5 * f, 10), det(200 - 5 * f, 100)]))
    ids = {round(r[0] / 10): int(r[4]) for r in out}
    assert sorted(ids.values()) == [1, 2]


def test_sort_bridges_short_gaps_with_the_kalman_prediction():
    sort = Sort(min_hits=1, max_age=5)
    for f in range(10):
        sort.update(np.array([det(10 + 5 * f, 10)]))
    for f in range(10, 13):
        assert len(sort.update(np.empty((0, 6)))) == 0  # occluded: nothing reported
    out = sort.update(np.array([det(10 + 5 * 13, 10)]))
    assert out[0, 4] == 1  # same id after the gap, because the prediction kept moving


class FakeEmbedder:
    """Appearance is the vector stored in the box's confidence column, as a lookup."""

    def __init__(self, looks):
        self.looks = looks

    def __call__(self, frame, boxes):
        return np.array([self.looks[int(b[0]) // 1000] for b in boxes])


def test_reid_links_a_reappearing_person_to_their_old_identity():
    looks = {0: np.array([1.0, 0, 0]), 1: np.array([0, 1.0, 0])}
    linker = ReIDLinker(FakeEmbedder(looks), threshold=0.8, max_gap=100, motion_gate=False)

    def track(tid, person, x):
        return [person * 1000 + x, 0, person * 1000 + x + 20, 60, tid, 0.9, 0]

    a = linker.update([track(1, 0, 10), track(2, 1, 10)], None, 0)
    assert sorted(a[:, 4]) == [1, 2]
    linker.update([track(2, 1, 20)], None, 10)          # person 0 hidden
    out = linker.update([track(2, 1, 30), track(7, 0, 40)], None, 20)  # back with a new tracker id
    assert int(out[out[:, 0] < 1000][0, 4]) == 1 and linker.relinks == 1


def test_reid_never_links_to_someone_still_visible_or_long_gone():
    looks = {0: np.array([1.0, 0]), 1: np.array([0.99, 0.14])}
    linker = ReIDLinker(FakeEmbedder(looks), threshold=0.8, max_gap=5, motion_gate=False)
    linker.update([[10, 0, 30, 60, 1, 0.9, 0]], None, 0)
    out = linker.update([[10, 0, 30, 60, 1, 0.9, 0], [1010, 0, 1030, 60, 2, 0.9, 0]], None, 1)
    assert sorted(out[:, 4]) == [1, 2]  # lookalike, but person 1 is on screen
    out = linker.update([[1050, 0, 1070, 60, 3, 0.9, 0]], None, 100)
    assert out[0, 4] == 3  # gap longer than max_gap: new identity


def test_pipeline_counts_through_an_id_switch_only_with_reid():
    """A walker hidden while crossing the line gets a new SORT id; ReID restores it, so one count not zero."""
    look = {0: np.array([1.0, 0])}

    def run(linker):
        sort = Sort(min_hits=1, max_age=1)
        line = LineCounter((100, 0), (100, 200), direction="lr")
        pipe = Pipeline(lambda f: np.array(f), sort, [line], linker)
        for i, x in enumerate(range(40, 100, 10)):
            pipe.process([det(x, 10)], i)
        for i in range(6, 12):
            pipe.process([], i)                     # occluded while crossing
        for i, x in zip(range(12, 18), range(140, 200, 10)):
            pipe.process([det(x, 10)], i)
        return line.counts["in"]

    assert run(None) == 0
    assert run(ReIDLinker(FakeEmbedder(look), threshold=0.8, motion_gate=False)) == 1
