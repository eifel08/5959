# 5959 – Escape-room object detection assistant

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

- Plain, shiny or transparent items with few features rely on the weaker template fallback.
- A copy that is mostly hidden (roughly >70 % covered) may be missed. You then get a
  "found k of N" request.
- Two identical items stacked almost exactly on top of each other look like one.
- State comparison is whole-image only. For per-box open/closed, add each box state as its own item
  (e.g. `box_A_open`, `box_A_closed`) with isolated references.
