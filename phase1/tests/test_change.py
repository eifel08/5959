"""Change detection + camera-scale references (don pablo / lab)."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_camera_ref  # noqa: E402
import make_synthetic  # noqa: E402
from blobs import change_blobs  # noqa: E402
from detect import Detector, load_image  # noqa: E402

LAB = Path(__file__).resolve().parents[2] / "rooms" / "don_pablo" / "lab"
FRAME = LAB / "frames" / "frame_10-41-21.webp"


@pytest.fixture(scope="module")
def det():
    return Detector.from_config(str(LAB))


def cam(name):
    return load_image(LAB / "refs_camera" / name, unchanged=True)


def test_empty_room_has_no_changes(det):
    for s in ("labOpen", "labClosed"):
        res = det.detect(load_image(LAB / "states" / f"{s}.webp"))
        assert res["changes"] == [] and res["detections"] == []


def test_real_frame_items(det):
    """Regression guard: the camera refs were cut from this frame."""
    res = det.detect(load_image(FRAME))
    found = {k: v["found"] for k, v in res["summary"].items() if v["found"]}
    assert found == {"bomb": 1, "cocaine bag": 2, "tapeBox": 1}
    assert [d["state"] for d in res["detections"] if d["item"] == "tapeBox"] == ["closed"]
    assert not [c for c in res["changes"] if c["kind"] == "unidentified"]


def test_touching_copies_and_moved_items(det):
    """Camera refs pasted at new places/rotations into the empty room:
    two touching yellow bags must be 2 bags, the bomb 1 bomb."""
    sc = load_image(LAB / "states/labClosed.webp")
    y, bomb = cam("cocaineBag_yellow_1.png"), cam("bomb_1.png")
    make_synthetic.paste(sc, y, (700, 750), 1.0, 40)
    make_synthetic.paste(sc, y[:, ::-1].copy(), (790, 760), 0.95, -20)   # touching, mirrored
    make_synthetic.paste(sc, bomb, (500, 950), 1.15, -70)
    res = det.detect(sc)
    assert res["summary"]["cocaine bag"]["found"] == 2
    assert res["summary"]["bomb"]["found"] == 1
    centers = sorted(d["center"][0] for d in res["detections"] if d["item"] == "cocaine bag")
    assert abs(centers[0] - 700) < 40 and abs(centers[1] - 790) < 40


def test_unknown_object_is_asked_about(det):
    sc = load_image(LAB / "states/labClosed.webp")
    rng = np.random.default_rng(3)
    patch = np.dstack([rng.integers(0, 255, (90, 90, 3), dtype=np.uint8),
                       np.full((90, 90), 255, np.uint8)])
    make_synthetic.paste(sc, patch, (900, 700), 1.0, 0)
    res = det.detect(sc)
    assert res["detections"] == []
    assert any(r["type"] == "clarification" and "unidentified" in r["reason"]
               for r in res["requests"])


def test_make_camera_ref(tmp_path):
    room = tmp_path / "lab"
    shutil.copytree(LAB, room)
    blobs = make_camera_ref.main(["--config", str(room), "--frame", str(FRAME),
                                  "--preview", str(tmp_path / "p.png")])
    assert len(blobs) == 4
    rel = make_camera_ref.main(["--config", str(room), "--frame", str(FRAME), "--blob", "3",
                                "--item", "bomb", "--bbox", "960,500,1040,630"])
    cfg = json.loads((room / "room.json").read_text())
    bomb = next(e for e in cfg["items"] if e["name"] == "bomb")
    assert rel in bomb["camera_refs"] and (room / rel).exists()
    assert load_image(room / rel, unchanged=True).shape[2] == 4


def test_blobs_sorted_left_to_right(det):
    blobs = change_blobs(det.foreground(load_image(FRAME)))
    xs = [b.bbox[0] for b in blobs]
    assert xs == sorted(xs)


def test_second_real_frame(det):
    """Frame 2: everything the user listed except phoneBook (hidden/unknown
    position) is found; the extra floor object stays unidentified; the two
    overlapping red bags count as two."""
    res = det.detect(load_image(LAB / "frames" / "frame_11-38-35.webp"))
    found = {k: v["found"] for k, v in res["summary"].items() if v["found"]}
    assert found == {"bag": 1, "bomb": 1, "cocaine bag": 4, "phoneBookLock": 1,
                     "tape": 1, "tapeBox": 1}
    unknown = [c for c in res["changes"] if c["kind"] == "unidentified"]
    assert len(unknown) == 1 and unknown[0]["bbox_xyxy"][1] > 900   # the floor object


def test_new_refs_cause_no_false_hits_in_frame_one(det):
    res = det.detect(load_image(FRAME))
    for item in ("bag", "tape", "phoneBookLock", "phoneBook"):
        assert res["summary"][item]["found"] == 0
