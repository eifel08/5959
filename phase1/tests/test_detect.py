import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_synthetic  # noqa: E402
from detect import Detector, main  # noqa: E402


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    d = tmp_path_factory.mktemp("room")
    make_synthetic.main(["--out", str(d)])
    return d


def _centers(result, item):
    return sorted(d["center"] for d in result["detections"] if d["item"] == item)


def test_counts_and_locations_without_hints(room):
    """No expected counts given: overlapping identical padlocks must still be
    found as exactly 3 separate items, none counted twice."""
    det = Detector()
    det.add_reference("padlock", str(room / "refs/padlock.png"))
    det.add_reference("keybox", str(room / "refs/keybox.png"))
    res = det.detect(cv2.imread(str(room / "room.png")))
    truth = json.loads((room / "truth.json").read_text())
    for item in ("padlock", "keybox"):
        want = sorted(t["center"] for t in truth if t["item"] == item)
        got = _centers(res, item)
        assert len(got) == len(want), res["summary"]
        for g, w in zip(got, want):
            assert np.hypot(g[0] - w[0], g[1] - w[1]) < 15


def test_config_run_and_state(room, tmp_path):
    res = main(["--image", str(room / "room.png"), "--config", str(room / "room.json"),
                "--out", str(tmp_path)])
    assert res["summary"]["padlock"] == {"found": 3, "expected": 3}
    assert res["room_state"]["matches"] == "boxes_closed"
    assert {p.name for p in tmp_path.iterdir()} == {"result.json"}   # basic mode: no images


def test_missing_copy_requests_angle(room):
    det = Detector()
    det.add_reference("padlock", str(room / "refs/padlock.png"))
    det.set_expected("padlock", 4)
    res = det.detect(cv2.imread(str(room / "room.png")))
    assert res["summary"]["padlock"]["found"] == 3
    assert any(r["type"] == "extra_angles" and r.get("item") == "padlock" for r in res["requests"])


def test_expected_count_caps_detections(room):
    det = Detector()
    det.add_reference("padlock", str(room / "refs/padlock.png"))
    det.set_expected("padlock", 2)
    res = det.detect(cv2.imread(str(room / "room.png")))
    assert res["summary"]["padlock"]["found"] == 2
    assert any(r["type"] == "clarification" for r in res["requests"])


def test_open_state_detected(room):
    det = Detector.from_config(str(room / "room.json"))
    res = det.detect(cv2.imread(str(room / "states/open.png")))
    assert res["room_state"]["matches"] == "boxes_open"
