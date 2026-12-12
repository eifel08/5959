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
    """Frame 2: everything the user listed is found (the phoneBook, dark on
    the dark table, through the weak-change pass); the extra floor object
    stays unidentified; the two overlapping red bags count as two."""
    res = det.detect(load_image(LAB / "frames" / "frame_11-38-35.webp"))
    found = {k: v["found"] for k, v in res["summary"].items() if v["found"]}
    assert found == {"bag": 1, "bomb": 1, "cocaine bag": 4, "phoneBook": 1,
                     "phoneBookLock": 1, "tape": 1, "tapeBox": 1}
    book = next(d for d in res["detections"] if d["item"] == "phoneBook")
    x0, y0, x1, y1 = book["bbox_xyxy"]
    assert 200 < x0 < 260 and 520 < y0 < 580                   # on the left table
    unknown = [c for c in res["changes"] if c["kind"] == "unidentified"]
    assert len(unknown) == 1 and unknown[0]["bbox_xyxy"][1] > 900   # the floor object


def test_new_refs_cause_no_false_hits_in_frame_one(det):
    res = det.detect(load_image(FRAME))
    for item in ("bag", "tape", "phoneBookLock", "phoneBook"):
        assert res["summary"][item]["found"] == 0
    assert not any(d.get("method", "").startswith("weak") for d in res["detections"])


FRAME3 = LAB / "frames" / "frame_13-28-42.webp"


def test_background_frame_removes_lighting_changes(det):
    """Frame 3 has different lighting (door open, lit right bench). With it
    learned as a background frame, only the real item areas change."""
    blobs = change_blobs(det.foreground(load_image(FRAME3)))
    assert len(blobs) == 4
    assert all(b.bbox[0] < 1200 for b in blobs)          # nothing on the lit right side
    plain = Detector.from_config(str(LAB))
    plain.background_frames = []
    plain._state_cache = None
    assert len(change_blobs(plain.foreground(load_image(FRAME3)))) > 4


def test_third_real_frame(det):
    """Frame 3 (trained): bag with a cocaine bag on top, bomb + red bag in the
    floor pile, phoneBook on the floor, bags on the left table; the object in
    the sack stays unidentified. (The yellow bag under the bomb is hidden.)"""
    res = det.detect(load_image(FRAME3))
    found = {k: v["found"] for k, v in res["summary"].items()}
    assert found["bag"] == 1 and found["bomb"] == 1 and found["phoneBook"] == 1
    assert found["phoneBookLock"] == 1                    # small, on the right bench (confirmed)
    assert 4 <= found["cocaine bag"] <= 6
    assert found["tape"] == 0 and found["tapeBox"] == 0
    for d in res["detections"]:
        if d["item"] != "phoneBookLock":
            assert d["bbox_xyxy"][0] < 1200                  # no hits in the lit area
        else:
            assert 1600 < d["bbox_xyxy"][0] < 1700
    unknown = [c for c in res["changes"] if c["kind"] == "unidentified"]
    assert len(unknown) == 1
    x0, y0, x1, y1 = unknown[0]["bbox_xyxy"]
    assert 600 <= x0 <= 700 and y0 < 50                  # the object in the sack


def test_add_background_frame(tmp_path):
    room = tmp_path / "lab"
    shutil.copytree(LAB, room)
    before = len(Detector.from_config(str(room)).background_frames)
    rel = make_camera_ref.main(["--config", str(room), "--frame", str(room / "frames" / FRAME.name),
                                "--add-background", "--exclude", "300,80,1600,700"])
    cfg = json.loads((room / "room.json").read_text(encoding="utf-8"))
    entry = next(b for b in cfg["background_frames"] if b["image"] == rel)
    assert entry["exclude"] == [[300, 80, 1600, 700]]
    assert len(Detector.from_config(str(room)).background_frames) == before + 1


FRAME4 = LAB / "frames" / "frame_13-29-51.webp"


def test_fourth_real_frame(det):
    """Frame 4 (trained): bomb standing on the left table, phoneBook and a
    cocaine bag next to it, phoneBookLock on the chest above, the bag on the
    green fabric, a cocaine bag + an unknown object on the right table, an
    unknown object in the sack. The bag must not be split into cocaine bags."""
    res = det.detect(load_image(FRAME4))
    found = {k: v["found"] for k, v in res["summary"].items() if v["found"]}
    assert found == {"bag": 1, "bomb": 1, "cocaine bag": 2, "phoneBook": 1, "phoneBookLock": 1}
    unknown = [c["bbox_xyxy"] for c in res["changes"] if c["kind"] == "unidentified"]
    assert len(unknown) == 2
    assert any(600 <= x0 <= 700 and y0 < 50 for x0, y0, _, _ in unknown)        # sack
    assert any(1500 <= x0 <= 1600 and 400 <= y0 <= 500 for x0, y0, _, _ in unknown)  # right table
    bag = next(d for d in res["detections"] if d["item"] == "bag")
    assert bag["bbox_xyxy"][1] > 800                      # on the green fabric


def test_player_side_bars_are_not_changes(det):
    """Screen grabs differ in width; the player's flat side bars and the picture
    edge next to them must never show up as a change."""
    blobs = change_blobs(det.foreground(load_image(FRAME4)))
    assert all(b.bbox[2] < 1850 for b in blobs)
