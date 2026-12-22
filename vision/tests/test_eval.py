"""The evaluation harness on a tiny synthetic MOT sequence: two people, one occluder."""
import numpy as np
import pytest

from footfall.eval.metrics import accumulate, count_error, summarise
from footfall.eval.mot17 import Sequence, run_counters, to_frame, true_counts


@pytest.fixture
def seq(tmp_path):
    (tmp_path / "gt").mkdir()
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nname=MOT17-99-FRCNN\nframeRate=10\nseqLength=20\n"
                                          "imWidth=400\nimHeight=200\nimExt=.jpg\n")
    rows = []
    for f in range(1, 21):
        rows.append((f, 1, 10 + 15 * f, 50, 20, 60, 1, 1, 1.0))    # walks left to right across the frame
        rows.append((f, 2, 350, 100, 20, 60, 1, 1, 1.0))           # stands still on the right
        rows.append((f, 3, 50, 10, 20, 60, 0, 8, 1.0))             # distractor (e.g. a mannequin)
    (tmp_path / "gt" / "gt.txt").write_text("\n".join(",".join(map(str, r)) for r in rows))
    return Sequence(tmp_path)


def test_ground_truth_counts(seq):
    counts = true_counts(seq)
    assert counts["v50"] == {"in": 1, "out": 0}       # person 1 crosses the middle line once
    assert counts["h50"] == {"in": 0, "out": 0}


def test_perfect_tracks_score_perfectly(seq):
    gt = seq.gt()
    pred = to_frame(seq.pedestrians()[["frame", "id", "x1", "y1", "x2", "y2"]].values)
    m = summarise([accumulate(gt, pred, list(range(1, 21)))], ["s"]).iloc[0]
    assert m.mota == 1 and m.idf1 == 1 and m.num_switches == 0


def test_id_switch_is_counted_and_double_counts_the_line(seq):
    gt = seq.gt()
    p = seq.pedestrians()[["frame", "id", "x1", "y1", "x2", "y2"]].values.copy()
    p[(p[:, 1] == 1) & (p[:, 0] > 10), 1] = 9   # person 1 gets a new id halfway, right at the line
    p[(p[:, 1] == 9) & (p[:, 0] == 11), 2:] -= [100, 0, 100, 0]  # new track starts behind the 25% line again
    pred = to_frame(p)
    m = summarise([accumulate(gt, pred, list(range(1, 21)))], ["s"]).iloc[0]
    assert m.num_switches == 1
    err = count_error(true_counts(seq), run_counters(pred, seq.lines()))
    assert err["pred_count"] > err["true_count"]


def test_detections_on_distractors_are_not_false_positives(seq):
    gt = seq.gt()
    p = seq.pedestrians()[["frame", "id", "x1", "y1", "x2", "y2"]].values
    extra = np.array([[f, 5, 50, 10, 70, 70] for f in range(1, 21)])
    m = summarise([accumulate(gt, to_frame(np.vstack([p, extra])), list(range(1, 21)))], ["s"]).iloc[0]
    assert m.num_false_positives == 0
