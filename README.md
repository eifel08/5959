# 5959 – Escape-room object detection assistant

## Project rules

- **100% free and unlimited.** No paid APIs or services, no accounts, no daily, weekly or quota limits.
  Everything runs locally with open-source libraries (OpenCV, NumPy; optional `mss`).
- **Phase 1 first.** Single-image detection only. No camera movement, tracking, blind zones or full architecture yet.
- **Ask for extra angles** when an item can't be identified or told apart reliably.
- **Identical items:** use the given counts, never count one physical item twice, and keep
  touching or partly overlapping copies separate.
- **No autonomous camera movement during active gameplay**, in any phase.

## Modes

| Mode | How | Output in the `out` folder |
|---|---|---|
| **Basic** (default) | no flag | `result.json` only (also printed): detections, counts, room state, changes, requests |
| **Debug** | `--debug` (same as `--debug-images`) | `result.json` + `1_raw_differences.png` (every changed pixel before filtering) + `2_filtered_differences.png` (numbered blobs after removing shadows, ignored regions and specks) + `3_annotated.png` (classifications and "unknown?" boxes) |

Both modes print how long the run took at the end of the console output, step by step:

```
Runtime:
  startup (loading libraries)    3.27 s
  load room + references         1.85 s
  load image                     0.02 s
  detection                     12.94 s
  save results                   0.00 s
  --------------------------------------
  TOTAL (end to end)            18.08 s
```

The same numbers are saved in `result.json` under `runtime_seconds`. The timing goes to the
error stream (stderr), so the JSON printed on the normal output stays clean for other programs.

User-facing output never shows cocaine-bag colours. `--show-internal` is a developer-only flag
that adds internal variant/reference names.

## Run it on your own Windows PC (cmd, no internet, no Claude)

Everything runs locally. After the one-time setup, no internet connection is needed.

**One-time setup**

1. Install Python 3.10 or newer from python.org. In the installer, tick **"Add python.exe to PATH"**.
2. Get the code. On GitHub, open repository `5959`, switch to the branch
   `claude/sleepy-wozniak-deqzq1`, then **Code -> Download ZIP**. Unzip it, for example to `C:\5959`.
   (Or, with Git installed: `git clone -b claude/sleepy-wozniak-deqzq1 <repo URL> C:\5959`.)
3. Open **cmd** (Start, type `cmd`, Enter) and run:
   ```bat
   cd /d C:\5959
   py -3 -m pip install -r requirements.txt
   ```
   If `py` is not found, use `python` instead of `py -3` everywhere.

**Every run**

```bat
cd /d C:\5959
run.bat "C:\Users\me\Desktop\frame.png"
run.bat "C:\Users\me\Desktop\frame.png" debug
```

- The first line is basic mode. It prints the JSON and writes `C:\5959\out\result.json`.
- Adding `debug` turns on debug mode, which also writes the three images to `C:\5959\out\`.
- Put the image path in quotes if it contains spaces. Non-English folder names work.
- To use another room, pass its folder as a 3rd argument:
  `run.bat "C:\path\frame.png" debug "C:\5959\rooms\don_pablo\lab"`

The same thing without `run.bat`:

```bat
py -3 phase1\detect.py --image "C:\path\frame.png" --config rooms\don_pablo\lab
py -3 phase1\detect.py --image "C:\path\frame.png" --config rooms\don_pablo\lab --debug --out C:\results
```

To grab the screen instead of a file (needs `py -3 -m pip install mss` once):
`py -3 phase1\detect.py --screen --config rooms\don_pablo\lab --debug`.

Add a camera reference from a new frame (lists blobs and writes a numbered `blobs_preview.png`):

```bat
py -3 phase1\make_camera_ref.py --config rooms\don_pablo\lab --frame "C:\path\frame.png"
py -3 phase1\make_camera_ref.py --config rooms\don_pablo\lab --frame "C:\path\frame.png" --blob 3 --item bomb
```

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

### Change detection + camera-scale references (main path for CCTV frames)

At real camera resolution an item is only ~100–170 px across, so the phone reference photos
rarely match. The main path is:

1. **What changed:** compare the frame with the empty-room state images (`labOpen` / `labClosed`),
   ignoring shadows. Each group of changed pixels is a *blob*.
2. **What it is:** place **camera references** (RGBA crops cut from real camera frames: same blur,
   compression and orange light) into each blob, over rotations, mirroring and ±30 % size. Items
   without a camera reference yet fall back to the phone photos (stricter threshold, low confidence).
3. **How many:** each placed item "uses up" its pixels and the search repeats. So two touching or
   overlapping copies become 2, and one item is never counted twice.
4. **Unknown:** any change left unexplained is reported as a `clarification` request with its
   box. Say what it is, then make it a camera reference:

```bash
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp            # list numbered blobs + preview
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp --blob 3 --item bomb
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp --blob 1 --item cocaineBag --variant yellow
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp --blob 4 --item cocaineBag --variant blue --bbox 1380,530,1460,650
```

Two more options for cutting references: `--bbox x0,y0,x1,y1` keeps only part of a blob, and
`--exclude x0,y0,x1,y1` (repeatable) leaves a part out, e.g. a cocaine bag lying on top of the bag:

```bash
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp --blob 3 --item bag --exclude 436,243,562,320
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame frame.webp --weak            # dark item on dark furniture
```

The output's `changes` list shows every blob and whether it was identified. The more camera
references each item has (different poses and places in the room), the better.

5. **Lighting learned from a frame (background frames):** a lamp, an open door or a reflection
   can make parts of the room look "changed" with nothing there. After training on a frame, tell
   the room where the items were in it (`--exclude` boxes around every item and unknown object);
   everything else in that frame counts as empty room under that lighting:

```bash
python phase1/make_camera_ref.py --config rooms/don_pablo/lab --frame rooms/don_pablo/lab/frames/frame.webp --add-background --exclude 340,180,730,560 --exclude 850,515,1115,765
```

   A change is then reported only where the frame also differs from that learned background, so
   an item later put in a "learned-empty" spot is still found. The frame must be inside the room
   folder (e.g. `frames/`). It is saved under `background_frames` in `room.json`.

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
4. **Read the output.** `out/result.json` (always) contains the fields below. With `--debug`,
   the three debug images are written too (see "Modes").
   - `detections`: item, instance number, bbox `[x0,y0,x1,y1]`, 4-point polygon, center, confidence
   - `summary`: found vs. expected per item
   - `requests`: what the tool needs from you (`extra_angles` or `clarification`), each with a reason
   - `room_state`: the closest whole-room state image, if any were given
   - `runtime_seconds`: time per step and `total` (end to end), also printed to the console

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
- **First real frame** (`rooms/don_pablo/lab/frames/`): phone-photo matching identified nothing.
  With change detection + camera references cut from that frame, all 4 items are found (bomb,
  2 cocaine bags, tapeBox closed). That is circular, so it only shows the pipeline works.
- **Second real frame** (`frame_11-38-35`, 11 items + 1 unknown object). Held-out first, using only
  the references from frame 1: bomb, yellow bag and blue bag were found, and the 2 overlapping red
  bags were found as 2 (via the red camera crop). Bag, tape and the moved tapeBox were missed or
  wrong: the bag was mistaken for 3 red cocaine bags, and the tapeBox for a blue bag. After cutting
  camera references from this frame, all items except phoneBook are found (found later, see below), and the unknown floor
  object is reported as unidentified. Frame 1 is still correct, with no false bag, tape or lock
  (a held-out check for the new references).
- **Third real frame** (`frame_13-28-42`, door open, different lighting: a coloured lamp lights
  the right bench). Held-out first, with only the earlier references: the lighting change made the
  whole right side look "changed", and the bag on the left table was read as several red cocaine
  bags. The bomb and the pile's red bag were found. Changes made: lighting compensation (a change
  must survive local brightness normalisation), tolerance for 1 px misalignment, this frame learned
  as a background frame, and camera references cut for phoneBook, bag, bomb and 3 cocaine bags.
  After training: bag, bomb, phoneBook, and 4 of the 6 cocaine bags (the bag on top of the bag,
  the red one in the floor pile, 2 on the lower-left table); the object in the sack is reported as
  unidentified. Not found: the yellow bag (hidden under the bomb, only a sliver shows) and one
  bag on the left table (its dark-blue body barely differs from the dark table). Held-out
  numbers with the new code but without this frame's training are still poor (8 "cocaine bags",
  mostly wrong), so **new lighting conditions need at least one trained frame.** Frames 1 and 2
  are still correct.
- **Fourth real frame** (`frame_13-29-51`, bomb standing on the left table, bag on the green
  fabric). The first run was badly wrong: the bag was read as 6–7 cocaine bags, the bomb as a
  cocaine bag, one cocaine bag was counted twice, and a strip at the right picture edge was an
  "unknown". Causes and fixes:
  - Inside a big changed area every template is "100 % covered", so position inside a change
    counted more than appearance. Now a placement must also **fit at its edges**: just outside
    its outline there must be background or items already placed, not more unexplained change.
    Clean-edged items are placed first, so neighbours of squeezed items are explained before them.
  - Camera references must also **look like** the item (appearance match ≥ 0.60) and have
    similar colours (≥ 0.50; not for tiny crops like the padlock).
  - Big blobs were searched so small that a cocaine bag was ~11 px wide. Each reference is now
    searched at a resolution where it is at least 16 px (a small image pyramid), which keeps the
    time per frame about the same as before.
  - One reference cut from frame 3 (`cocaineBag_blue_2`) contained red leather of the bag under
    it. It was cleaned to the blue band + white body.
  - The player's blue side bars are now found in each image, because screen grabs differ in
    width (1891 vs 1912 px). The picture edge next to them is ignored.
  Held-out result (new code, no training on this frame): **no wrong identifications**. Both
  cocaine bags and the phoneBookLock are found. The bomb (new upright pose), the bag (new
  pose), the phoneBook and the two unknown objects are reported as unknown, so the tool asks
  instead of guessing. After training (references for the upright bomb, the phoneBook, the bag
  on the fabric and the blue bag on the right table, plus the frame as a background), every
  item listed for this frame is found, and the sack object and the right-table object are
  unknown, as expected.
- **Dark items on dark furniture** (the phoneBook on the left table in frame 2) change the image
  only slightly (difference ~7–14, against ~1–3 noise there), below the normal threshold. A
  separate *weak-change* pass looks for these in dark areas only. It is checked only against
  camera references with a strict fit (≥ 0.80) and is never reported as unknown, so it adds no
  false alarms. In frame 2 it now finds the phoneBook (cut with `make_camera_ref.py --weak`),
  so all 11 listed items are found there.
- **Deep shadows** (under the bag) are much darker than normal shadows and stay part of the
  object's blob. Smoothness-based removal was tried, but it also hollowed out flat dark objects, so it was dropped.
- **Tiny items** (the phoneBookLock is ~23×16 px in this view) are only matched against blobs of
  similar size and are never reported as unknown. With so few pixels, they're the least reliable.
- `--debug` writes the three debug images (see "Modes").
- **Semi-synthetic test:** camera references pasted into the empty room at new positions,
  rotations, mirrored and resized. Found: 2 touching yellow bags as 2, the bomb, and 2 of the 3 blue bags.
  Missed: a blue bag lying 40 % *under* another on the bright floor. Its pale body is close to the
  floor colour, so little of it registers as changed. It is reported as an unidentified object
  instead of being lost. No false detections. About 6–9 s per frame on 4 CPU cores (real frames with many items: 20–40 s).
- **Items without camera references yet** (only tapeBox open now) still rely on phone photos and
  will often be reported as unidentified until a camera reference exists.
- **Moved furniture or people** show up as changes too. Very large changes are reported as
  `large_change` and not identified.
- `--template-pass` (experimental, off by default): a colour-template search for items below
  their expected count, only inside regions that changed compared with the state images. It
  found some missed bags, but also gave wrong boxes, so it is opt-in.

- Plain, shiny or transparent items with few features rely on the weaker template fallback.
- A copy that is mostly hidden (roughly >70 % covered) may be missed. You then get a
  "found k of N" request.
- Two identical items stacked almost exactly on top of each other look like one.
- State comparison is whole-image only. For per-box open/closed, add each box state as its own item
  (e.g. `box_A_open`, `box_A_closed`) with isolated references.
