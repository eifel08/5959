"""Turn a change blob in a real camera frame into a camera-scale reference.

Step 1, list what changed (writes a numbered preview image):
    python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp

Step 2, save blob N as a reference for an item (updates room.json):
    python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp \\
        --blob 3 --item bomb
    ... --blob 1 --item cocaineBag --variant yellow
    ... --blob 2 --item tapeBoxClosed             # Open/Closed naming applies
    ... --blob 4 --item cocaineBag --variant blue --bbox 1380,530,1460,650
        (--bbox keeps only part of a blob, e.g. one of two touching items)
    ... --blob 3 --item bag --exclude 438,245,560,318
        (--exclude leaves a part out, e.g. a cocaine bag lying on top; repeatable)
    ... --weak ...   (list / cut weak changes in dark areas: a dark item on a dark table)

Step 3 (optional), teach the room this frame's lighting: everything outside the
boxes is empty room, so lamp light / reflections seen there stop being "changes":
    ... --add-background --exclude 340,180,730,560 --exclude 850,515,1115,765
    ... --item phoneBookLock --bbox 385,335,420,360
        (no --blob: small items below the blob size; changed pixels inside the box)

The reference is an RGBA crop: colours from the frame, alpha = changed pixels.
Free, local, no external services.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blobs import change_blobs  # noqa: E402
from detect import Detector, load_image, save_image, split_state  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="room folder (with room.json)")
    ap.add_argument("--frame", required=True, help="real camera frame with the item in place")
    ap.add_argument("--blob", type=int, help="blob number from the listing")
    ap.add_argument("--item", help="item name as in room.json (e.g. bomb, tapeBoxClosed)")
    ap.add_argument("--variant", help="variant name (e.g. yellow) for items with variants")
    ap.add_argument("--bbox", help="x0,y0,x1,y1: keep only this part of the blob")
    ap.add_argument("--exclude", action="append", default=[],
                    help="x0,y0,x1,y1: leave this part out (e.g. another item lying on top); repeatable")
    ap.add_argument("--weak", action="store_true",
                    help="use weak changes in dark areas (a dark item on a dark table)")
    ap.add_argument("--add-background", action="store_true",
                    help="remember this frame as empty room outside the --exclude boxes "
                         "(boxes around every item / unknown object in it)")
    ap.add_argument("--preview", default="blobs_preview.png")
    args = ap.parse_args(argv)

    room = Path(args.config)
    cfg_path = room / "room.json" if room.is_dir() else room
    room = cfg_path.parent
    if args.add_background:
        return add_background(args, room, cfg_path)
    det = Detector.from_config(str(cfg_path))
    frame = load_image(args.frame)
    rs = det.compare_states(frame)
    fg = None if rs is None else rs["_weak" if args.weak else "_foreground"]
    if fg is None:
        sys.exit("room.json needs state images (empty room) for change detection")
    blobs = change_blobs(fg)

    if args.blob is None and args.bbox and args.item:
        # small items below the blob size: changed pixels inside the box
        bx0, by0, bx1, by1 = map(int, args.bbox.split(","))
        mask = np.zeros(fg.shape, np.uint8)
        mask[by0:by1, bx0:bx1] = fg[by0:by1, bx0:bx1]
        if not mask.any():
            mask[by0:by1, bx0:bx1] = 255
        return save(args, frame, fg, mask, room, cfg_path)

    if args.blob is None:
        prev = frame.copy()
        for i, b in enumerate(blobs, 1):
            x0, y0, x1, y1 = b.bbox
            sel = np.zeros(fg.shape, bool)
            sel[y0:y1, x0:x1] = b.mask > 0
            prev[sel] = (0.5 * prev[sel] + [0, 0, 127]).astype(np.uint8)
            cv2.rectangle(prev, (x0, y0), (x1, y1), (0, 255, 255), 2)
            cv2.putText(prev, str(i), (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 255, 255), 2, cv2.LINE_AA)
            print(f"blob {i}: bbox {list(b.bbox)} area {b.area}px")
        save_image(args.preview, prev)
        print(f"preview: {args.preview}")
        return blobs

    if not args.item or not 1 <= args.blob <= len(blobs):
        ap.error("--blob must be one of the listed numbers and --item is required")
    b = blobs[args.blob - 1]
    x0, y0, x1, y1 = b.bbox
    mask = np.zeros(fg.shape, np.uint8)
    mask[y0:y1, x0:x1] = b.mask
    if args.bbox:
        bx0, by0, bx1, by1 = map(int, args.bbox.split(","))
        keep = np.zeros_like(mask)
        keep[by0:by1, bx0:bx1] = 255
        mask &= keep
    return save(args, frame, fg, mask, room, cfg_path)


def save(args, frame, fg, mask, room, cfg_path):
    for box in args.exclude:
        ex0, ey0, ex1, ey1 = map(int, box.split(","))
        mask[ey0:ey1, ex0:ex1] = 0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        sys.exit("nothing left inside --bbox")
    pad = 3
    cx0, cy0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    cx1, cy1 = min(fg.shape[1], xs.max() + pad + 1), min(fg.shape[0], ys.max() + pad + 1)
    rgba = np.dstack([frame[cy0:cy1, cx0:cx1], mask[cy0:cy1, cx0:cx1]])

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base, _ = split_state(args.item)
    entry = next((e for e in cfg["items"] if e["name"] == args.item), None)
    if entry is None:
        entry = next((e for e in cfg["items"] if e["name"] == base), None)
    if entry is None:
        sys.exit(f"item '{args.item}' not in room.json")
    target = entry
    if args.variant:
        target = next((v for v in entry.get("variants", []) if v["name"] == args.variant), None)
        if target is None:
            sys.exit(f"variant '{args.variant}' not found for '{entry['name']}'")
    (room / "refs_camera").mkdir(exist_ok=True)
    stem = args.item + (f"_{args.variant}" if args.variant else "")
    n = 1
    while (room / "refs_camera" / f"{stem}_{n}.png").exists():
        n += 1
    rel = f"refs_camera/{stem}_{n}.png"
    save_image(room / rel, rgba)
    target.setdefault("camera_refs", []).append(rel)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"saved {rel} ({rgba.shape[1]}x{rgba.shape[0]}) and added it to {cfg_path.name}")
    return rel


def add_background(args, room, cfg_path):
    if not args.exclude:
        sys.exit("--add-background needs an --exclude box around every item / unknown object")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    frame = Path(args.frame).resolve()
    try:
        rel = frame.relative_to(room.resolve()).as_posix()
    except ValueError:
        sys.exit("put the frame inside the room folder (e.g. frames/) first")
    boxes = [list(map(int, b.split(","))) for b in args.exclude]
    bgs = [b for b in cfg.get("background_frames", []) if b["image"] != rel]
    bgs.append({"image": rel, "exclude": boxes})
    cfg["background_frames"] = bgs
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"{rel}: empty room outside {len(boxes)} box(es); saved in {cfg_path.name}")
    return rel


if __name__ == "__main__":
    main()
