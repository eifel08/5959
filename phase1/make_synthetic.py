"""Generate a synthetic test room so the pipeline can be tried before real
photos exist.

Creates, in the output directory:
  refs/padlock.png   - isolated item with alpha (3 identical copies in the room)
  refs/keybox.png    - a different isolated item (1 copy)
  room.png           - scene: 3 padlocks (two partially overlapping) + 1 keybox
  states/closed.png, states/open.png - whole-room states (room.png == closed)
  room.json          - config for detect.py --config
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def textured_item(seed: int, w: int, h: int, text: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 4), np.uint8)
    body = np.full((h, w, 3), rng.integers(60, 200, 3), np.uint8)
    for _ in range(40):
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            p = rng.integers(0, [w, h]); q = p + rng.integers(8, 60, 2)
            cv2.rectangle(body, tuple(map(int, p)), tuple(map(int, q)), col, -1)
        else:
            c = rng.integers(0, [w, h]); r = int(rng.integers(5, 30))
            cv2.circle(body, tuple(map(int, c)), r, col, -1)
    cv2.putText(body, text, (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    img[:, :, :3] = body
    # rounded-ish silhouette
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (8, 8), (w - 8, h - 8), 255, -1)
    cv2.circle(mask, (w // 2, 8 + w // 6), w // 6, 255, -1)
    img[:, :, 3] = mask
    return img


def paste(scene: np.ndarray, rgba: np.ndarray, center, scale: float, angle: float, persp=0.0):
    h, w = rgba.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    dst = cv2.transform(src[None], M)[0]
    dst += np.float32(center) - dst.mean(axis=0)
    dst[1, 1] += persp * h * scale; dst[2, 1] -= persp * h * scale
    H = cv2.getPerspectiveTransform(src, dst)
    sh, sw = scene.shape[:2]
    warped = cv2.warpPerspective(rgba, H, (sw, sh))
    a = warped[:, :, 3:4].astype(np.float32) / 255
    scene[:] = (warped[:, :, :3] * a + scene * (1 - a)).astype(np.uint8)
    return dst


def background(seed: int, w=1600, h=1000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), np.uint8)
    bg[:] = (70, 90, 110)
    bg = cv2.add(bg, rng.integers(0, 40, (h, w, 3), dtype=np.uint8))
    for _ in range(25):  # "furniture"
        p = rng.integers(0, [w, h]); q = p + rng.integers(40, 300, 2)
        cv2.rectangle(bg, tuple(map(int, p)), tuple(map(int, q)),
                      tuple(int(c) for c in rng.integers(30, 160, 3)), -1)
    return cv2.GaussianBlur(bg, (3, 3), 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sample_data")
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / "refs").mkdir(parents=True, exist_ok=True)
    (out / "states").mkdir(parents=True, exist_ok=True)

    padlock = textured_item(1, 240, 300, "LOCK")
    keybox = textured_item(2, 320, 220, "BOX")
    cv2.imwrite(str(out / "refs/padlock.png"), padlock)
    cv2.imwrite(str(out / "refs/keybox.png"), keybox)

    room = background(7)
    truth = []
    truth.append(("padlock", paste(room, padlock, (300, 350), 0.8, 10)))
    truth.append(("padlock", paste(room, padlock, (700, 420), 0.7, -15, 0.05)))
    # partially overlapping the previous one (on top of it)
    truth.append(("padlock", paste(room, padlock, (820, 500), 0.7, 20)))
    truth.append(("keybox", paste(room, keybox, (1250, 700), 0.9, 5)))
    cv2.imwrite(str(out / "room.png"), room)
    cv2.imwrite(str(out / "states/closed.png"), room)

    opened = room.copy()  # "box opened": a dark interior appears at the keybox
    cv2.rectangle(opened, (1120, 600), (1380, 800), (20, 20, 20), -1)
    cv2.imwrite(str(out / "states/open.png"), opened)

    cfg = {
        "items": [
            {"name": "padlock", "refs": ["refs/padlock.png"], "count": 3},
            {"name": "keybox", "refs": ["refs/keybox.png"], "count": 1},
        ],
        "states": {"boxes_closed": "states/closed.png", "boxes_open": "states/open.png"},
    }
    (out / "room.json").write_text(json.dumps(cfg, indent=2))
    (out / "truth.json").write_text(json.dumps(
        [{"item": n, "center": q.mean(axis=0).round(1).tolist()} for n, q in truth], indent=2))
    print(f"wrote synthetic room to {out}/")


if __name__ == "__main__":
    main()
