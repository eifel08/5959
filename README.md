# 5959 – Escape-room object detection assistant

## Project rules

- **100% free and unlimited.** No paid APIs or services, no accounts, no daily, weekly or quota limits.
  Everything runs locally with open-source libraries (OpenCV, NumPy; optional `mss`).
- **Phase 1 first.** Single-image detection only. No camera movement, tracking, blind zones or full architecture yet.
- **Ask for extra angles** when an item can't be identified or told apart reliably.
- **Identical items:** use the given counts, never count one physical item twice, and keep
  touching or partly overlapping copies separate.
- **No autonomous camera movement during active gameplay**, in any phase.

## Rooms

One folder per room: `rooms/<escape_room>/<room>/` with `room.json`, `refs/` and `states/`.

| Escape room | Room | Folder |
|---|---|---|
| don pablo | lab | `rooms/don_pablo/lab/` (items: cocaine bag ×17, tapeBox, bag, bomb, phoneBook, phoneBookLock, tape — 1 each) |

```bash
python phase1/detect.py --image frame.png --config rooms/don_pablo/lab
python phase1/detect.py --screen --config rooms/don_pablo/lab
```

### Naming conventions

- **Variants, one display name.** An item with `variants` (for example the blue, yellow and red
  cocaine bags) is matched per variant internally. Its colour helps matching. It is **reported
  under one name with one total** (`cocaine bag`, 17). Variant names only appear with `--debug`.
- **`…Open` / `…Closed` = one object in two states.** `tapeBoxOpen` and `tapeBoxClosed` are the
  object `tapeBox`, reported with `"state": "open"` or `"closed"` and counted once. This also
  applies to room state images: `labOpen` and `labClosed` give `{"object": "lab", "state": "open"}`.

### Room state zones

The tool finds the regions where the state images differ from each other (for the lab: the
doorway, the chest on the shelf, the floor hatch, and a lighting patch). It classifies each
region separately, so a frame with the door open but the chest closed is reported as `mixed`.
`ignore_regions` (as fractions of the image) masks the video player's timestamp and status bar.

## Phase 1 PoC: detect + locate items in a single image

Scope: one still image (a file or the current screen). No camera movement, tracking,
blind zones or system architecture yet. The goal is to test whether the approach works.

### Workflow

1. **References.** Put isolated (background-removed) photos of each lock/item in a folder.
   A transparent PNG is best. A plain uniform background also works. Add several angles of
   the same item as extra `refs` under that item.
2. **Room config** (`room.json`): item names, reference files, how many identical copies
   are in the room, and optional whole-room state images:
   ```json
   {
     "items": [
       {"name": "padlock", "refs": ["refs/padlock_front.png", "refs/padlock_side.png"], "count": 3},
       {"name": "keybox",  "refs": ["refs/keybox.png"], "count": 1}
     ],
     "states": {"boxes_closed": "states/closed.jpg", "boxes_open": "states/open.jpg"}
   }
   ```
3. **Run** on the current image:
   ```bash
   python phase1/detect.py --image room_now.jpg --config room.json --out out/
   python phase1/detect.py --screen --config room.json        # needs: pip install mss
   python phase1/detect.py --image room.jpg --ref padlock=refs/padlock.png --count padlock=3
   ```
4. **Read the output.** `out/result.json` and `out/annotated.png` contain:
   - `detections`: item, instance number, bbox `[x0,y0,x1,y1]`, 4-point polygon, center, confidence
   - `summary`: found vs. expected per item
   - `requests`: what the tool needs from you (`extra_angles` or `clarification`), each with a reason
   - `room_state`: the closest whole-room state image, if any were given

### How it avoids double-counting and still separates touching/overlapping copies

- SIFT features. Matching goes **scene → reference**, so identical copies don't cancel each
  other out in the ratio test.
- Instances are pulled out one at a time with RANSAC homography. Each instance **consumes**
  its scene keypoints, so the next round can only find a *different* physical copy.
  Partially covered copies are found from their visible part.
- Merging across references/angles: a candidate that shares keypoints with an accepted one,
  has nearly the same corners, or (another view of the same item) mostly the same box, is
  treated as the same physical object.
- When `count` is given, only the strongest N are kept. Shortfalls and surpluses produce a request.
- Low-texture items (few keypoints, e.g. a plain metal lock) use masked multi-scale template
  matching instead. This fallback is flagged low confidence and triggers a request for more angles.

### Try it now (synthetic room)

```bash
pip install -r requirements.txt
python phase1/make_synthetic.py --out sample_data
python phase1/detect.py --image sample_data/room.png --config sample_data/room.json
python -m pytest -q phase1/tests
```

### Known limits (to check on real photos)

- **CCTV-scale test (lab).** The real reference photos were pasted into the lab frame with an
  orange cast, blur and JPEG compression. Blue bags, the tapeBox and the VHS tape were found
  reliably down to about 110–150 px wide. **Red bags were not found** by feature matching.
  Below about 100 px, nothing was found. Real frames with the items in place are needed to confirm.
- **First real frame** (`rooms/don_pablo/lab/frames/`, bomb + 2 bags in place, ~100–170 px each):
  **nothing was identified**, with or without `--template-pass`. At that size and compression the
  items have almost no fine texture, so phone-photo references don't match. Change detection against
  the empty-room state images *does* find all the item locations (plus one unidentified object
  next to the chest).
- `--template-pass` (experimental, off by default): a colour-template search for items below
  their expected count, only inside regions that changed compared with the state images. It
  found some missed bags, but also gave wrong boxes, so it is opt-in.

- Plain, shiny or transparent items with few features rely on the weaker template fallback.
- A copy that is mostly hidden (roughly >70 % covered) may be missed. You then get a
  "found k of N" request.
- Two identical items stacked almost exactly on top of each other look like one.
- State comparison is whole-image only. For per-box open/closed, add each box state as its own item
  (e.g. `box_A_open`, `box_A_closed`) with isolated references.
