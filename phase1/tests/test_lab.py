"""Tests on the real 'don pablo' / 'lab' reference and state images."""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_synthetic  # noqa: E402
from detect import Detector, load_image, object_mask, split_state  # noqa: E402

LAB = Path(__file__).resolve().parents[2] / "rooms" / "don_pablo" / "lab"


@pytest.fixture(scope="module")
def det():
    return Detector.from_config(str(LAB))


def rgba(name):
    bgr, mask = object_mask(load_image(LAB / "refs" / name, unchanged=True))
    return np.dstack([bgr, mask])


def test_open_closed_naming():
    assert split_state("tapeBoxOpen") == ("tapeBox", "open")
    assert split_state("tapeBoxClosed") == ("tapeBox", "closed")
    assert split_state("labOpen") == ("lab", "open")
    assert split_state("vhsTape") == ("vhsTape", None)


def test_config(det):
    assert (det.escape_room, det.room) == ("don pablo", "lab")
    assert det.expected["cocaineBag"] == 17
    assert det.expected["tapeBox"] == 1          # Open + Closed refs = one object
    assert {r.state for r in det.refs if r.item == "tapeBox"} == {"open", "closed"}
    assert det.display["cocaineBag"] == "cocaine bag"
    assert sum(det.variant_expected.values()) == 17


def test_white_powder_kept_in_mask():
    # interior white must not be treated as background
    _, mask = object_mask(load_image(LAB / "refs/cocaineBag_red.jpg", unchanged=True))
    h, w = mask.shape
    assert mask[int(h * 0.65), w // 2] == 255


@pytest.mark.parametrize("label", ["labOpen", "labClosed"])
def test_room_state(det, label):
    res = det.detect(load_image(LAB / "states" / f"{label}.webp"))
    rs = res["room_state"]
    assert rs["matches"] == label and rs["object"] == "lab"
    assert rs["state"] == split_state(label)[1]
    assert not rs["mixed"] and len(rs["zones"]) >= 2
    assert res["detections"] == []                # no reference items in these frames


def test_mixed_room_state(det):
    """Door closed but the chest on the shelf open -> zones disagree."""
    closed = load_image(LAB / "states/labClosed.webp")
    opened = load_image(LAB / "states/labOpen.webp")
    mixed = closed.copy()
    mixed[60:280, 270:490] = opened[60:280, 270:490]   # chest region
    rs = det.detect(mixed)["room_state"]
    assert rs["mixed"]
    assert {z["state"] for z in rs["zones"] if not z["ambiguous"]} == {"open", "closed"}


def test_bags_reported_without_colour_and_not_double_counted(det):
    """Two touching blue bags + one yellow bag pasted at a large size into the
    lab: reported as 3 'cocaine bag', no colour in the user-facing output."""
    scene = load_image(LAB / "states/labClosed.webp")
    for name, c, a in [("cocaineBag_blue.jpg", (700, 650), 0),
                       ("cocaineBag_blue.jpg", (909, 660), 8),
                       ("cocaineBag_yellow.jpg", (1150, 700), 20)]:
        im = rgba(name)
        make_synthetic.paste(scene, im, c, 220 / im.shape[1], a, persp=0.05)
    res = det.detect(scene)
    bags = [d for d in res["detections"] if d["item"] == "cocaine bag"]
    assert len(bags) == 3
    assert res["summary"]["cocaine bag"] == {"found": 3, "expected": 17}
    text = str(bags + [r for r in res["requests"] if r.get("item") == "cocaine bag"]
               + [res["summary"]["cocaine bag"]]).lower()
    for colour in ("blue", "yellow", "red"):
        assert not re.search(rf"\b{colour}\b", text)
    assert any("found 3 of 17" in r["reason"] for r in res["requests"])


def test_tapebox_state_reported(det):
    scene = load_image(LAB / "states/labClosed.webp")
    im = rgba("tapeBoxOpen.jpg")
    make_synthetic.paste(scene, im, (700, 650), 420 / im.shape[1], 0)
    res = det.detect(scene)
    boxes = [d for d in res["detections"] if d["item"] == "tapeBox"]
    assert len(boxes) == 1 and boxes[0]["state"] == "open"
