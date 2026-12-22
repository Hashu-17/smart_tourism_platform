import json

import numpy as np

from alpr.eval_ocr import edit_distance
from alpr.ocr import clean, fit_format, sharpness
from alpr.plates import coco_to_yolo
from alpr.reader import Read, combine, plate_owner, settled


def test_format_fix_swaps_only_where_the_layout_demands():
    assert fit_format("MHI2AB1234", "IN") == "MH12AB1234"   # I in the district number -> 1
    assert fit_format("HR26DKB337", "IN") == "HR26DK8337"   # B in the last four digits -> 8
    assert fit_format("MH12AB1234", "IN") == "MH12AB1234"   # already valid: untouched
    assert fit_format("B1234XYZ", "ID") == "B1234XYZ"
    assert fit_format("12345", "IN") is None                # no letters for the state code


def test_clean_and_edit_distance():
    assert clean("mh-12 ab.1234") == "MH12AB1234"
    assert edit_distance("MH12AB1234", "MH12AB1234") == 0
    assert edit_distance("MH12A81234", "MH12AB1234") == 1
    assert edit_distance("", "AB") == 2


def test_sharpness_prefers_edges_over_flat():
    flat = np.full((40, 120, 3), 128, np.uint8)
    edges = flat.copy()
    edges[:, ::4] = 255
    assert sharpness(edges) > 0.9 > 0.1 > sharpness(flat)


def test_plate_goes_to_the_smallest_vehicle_containing_it():
    vehicles = np.array([[0, 0, 500, 500, 1, 0.9, 7], [100, 100, 300, 300, 2, 0.9, 2]])
    assert plate_owner([180, 250, 220, 270], vehicles) == 1
    assert plate_owner([600, 600, 650, 620], vehicles) is None


def test_vote_beats_a_single_lucky_read():
    reads = [Read(0, "MH12AB1234", 0.6, True), Read(1, "MH12AB1234", 0.6, True),
             Read(2, "MH12A81234", 0.9, True), Read(3, "MH12", 0.95, False)]
    assert combine(reads, "best")[0] == "MH12"
    assert combine(reads, "vote")[0] == "MH12AB1234"
    assert not settled(reads, 3) and settled(reads + [Read(4, "MH12AB1234", 0.5, True)], 3)


def test_coco_to_yolo(tmp_path):
    coco = {"images": [{"id": 0, "file_name": "a.jpg", "width": 200, "height": 100}],
            "annotations": [{"image_id": 0, "bbox": [50, 25, 100, 50]}]}
    assert coco_to_yolo(json.loads(json.dumps(coco)), tmp_path) == (1, 1)
    assert (tmp_path / "a.txt").read_text() == "0 0.500000 0.500000 0.500000 0.500000"
