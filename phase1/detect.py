"""Phase 1 PoC: detect and locate escape-room items in a single image.

Runs fully locally with free, open-source libraries (OpenCV + NumPy). No paid
APIs, cloud services, accounts or usage quotas.

Approach (no training, works from a handful of isolated reference images):

1. Each reference image (background-removed: transparent PNG or a plain
   white/uniform background) is cropped to the object and turned into SIFT
   keypoints restricted to the object's mask.
2. Scene keypoints are matched *scene -> reference* with Lowe's ratio test.
   With identical items in the room a reference keypoint has several equally
   good scene matches, so the opposite direction would discard true matches.
3. Instances are extracted one at a time with RANSAC homography; each found
   instance consumes its scene keypoints, so the next round can only find a
   *different* physical copy. This separates identical items that touch or
   partially overlap.
4. Candidates from all references are merged best-first. Shared keypoints,
   near-identical corners, or a mostly-shared box (other view / other state
   of the same object) mean "same physical object". Keypoint sharing between
   *different* items is reported as an ambiguity.
5. Colour similarity (hue histogram) re-ranks candidates, which helps tell
   colour variants apart (e.g. blue / yellow / red tape on otherwise similar
   bags).
6. Expected counts cap the result (per variant and per item); shortfalls,
   surpluses, weak matches and ambiguities become requests.
7. Low-texture references fall back to masked multi-scale template matching.
8. Whole-room state images are aligned to the current image. The regions in
   which the state images differ from each other become "zones", and each
   zone is classified separately (e.g. a door open while a chest is closed).
9. Change stage (blobs.py): whatever differs from the best-matching empty-room
   state (minus shadows) is grouped into blobs, and each blob is explained by
   placing camera-scale references (crops from the real camera feed, made with
   make_camera_ref.py) or, failing that, the phone photos. Unexplained changes
   are reported so the user can say what they are.

Config conventions:
- Items with "variants" (e.g. colour versions) are matched per variant but
  reported under one display name and one total count; variant names are
  never shown unless --debug is used.
- A name ending in "Open" / "Closed" is a state of the base object (the name
  without the suffix): "tapeBoxOpen" and "tapeBoxClosed" are one object,
  "tapeBox", reported with state "open" / "closed". This applies to items
  and to room-level state images ("labOpen" / "labClosed" -> "lab").
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
import time
from pathlib import Path

_T_START = time.perf_counter()   # before the heavy imports: startup time is reported too

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# ---------------------------------------------------------------- parameters

MAX_SCENE_SIDE = 2000      # downscale big screenshots for speed
RATIO = 0.75               # Lowe ratio test
RANSAC_THRESH = 6.0        # px, in scene coordinates
MIN_INLIERS = 12           # minimum inliers for a feature-based instance
STRONG_INLIERS = 30        # below this an instance is flagged as weak
LOW_TEXTURE_KP = 40        # refs with fewer keypoints use template fallback
MAX_INSTANCES_PER_REF = 25
TEMPLATE_THRESH = 0.80
TEMPLATE_SCENE_SIDE = 960  # template pass works at this resolution
TEMPLATE_ANGLES = (-25, 0, 25, 90)   # in-plane rotations tried
TEMPLATE_MIN_COLOR = 0.35  # colour similarity needed for coloured references
TEMPLATE_MIN_SIDE = 18     # px at template resolution; smaller is unreliable
FG_THRESH = 30             # colour change vs room-state image = "something new"
SHADOW_CHROMA = 0.035      # darker but same colour => shadow, not an object
CHROMA_FG = 0.03           # colour-tone change that counts as new on its own
BORDER_STD = 8             # a player side bar: columns this flat (std of colour)
BORDER_MARGIN = 24         # px of picture next to a side bar that are ignored
EDGE_MARGIN = 6            # px (state resolution) ignored next to image borders / overlays
ALIGN_TOL = 1              # px (at state resolution) of misalignment tolerated
LIGHT_WINDOW = 61          # px window for local lighting compensation (state resolution)
BACKGROUND_PAD = 15        # px (frame) added around item boxes of background frames
WEAK_THRESH = 8            # weak change, only in dark areas (dark item on dark table)
WEAK_DARK = 80             # 'dark': mean brightness (after exposure normalisation, 128 = median)
WEAK_ACCEPT = 0.80         # a weak change needs a camera reference fitting at least this well
OBJECT_FRAC = 0.4          # share of lighting-proof pixels that makes a changed region an object
NORM_THRESH = 30           # change needed after lighting compensation (128 = local mean)
SHADOW_MIN_RATIO = 0.55    # darker than this is a dark object, not a shadow
SMALL_BLOB_FRAC = 0.00006   # smallest change checked against small camera references
SMALL_REF_AREA = 1500       # px: camera references this small count as small items
MIN_UNKNOWN_FRAC = 0.0005  # unexplained change bigger than this => ask what it is
STATE_SIDE = 960           # state comparison / change detection resolution
KP_OVERLAP_DUP = 0.25      # fraction of shared scene keypoints => same object
SAME_ITEM_IOU_DUP = 0.70   # other view of the same item, box IoU
OTHER_STATE_IOU_DUP = 0.30 # open vs closed view of the same object, box IoU
LOOKALIKE_INLIERS = 25     # shared geometric matches before two items count as look-alikes
CORNER_DUP = 0.15          # mean corner distance / ref diagonal => same object
REF_MIN_SIDE = 300         # upscale small reference crops to at least this

STATE_SUFFIX = re.compile(r"^(?P<base>.+?)(?P<state>Open|Closed)$")


def split_state(name: str) -> tuple[str, str | None]:
    """'tapeBoxOpen' -> ('tapeBox', 'open'); 'book' -> ('book', None)."""
    m = STATE_SUFFIX.match(name)
    if not m:
        return name, None
    return m.group("base"), m.group("state").lower()


# ---------------------------------------------------------------- data types

@dataclass
class Reference:
    item: str             # counting / dedup key (base object or variant group)
    display: str          # user-facing name
    variant: str | None   # internal only (e.g. colour)
    state: str | None     # "open" / "closed" / None
    path: str
    image: np.ndarray
    mask: np.ndarray
    kps: list
    desc: np.ndarray | None
    hist: np.ndarray | None
    camera: bool = False  # crop from the real camera feed (true scale, change stage only)

    @property
    def corners(self) -> np.ndarray:
        h, w = self.image.shape[:2]
        return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


@dataclass(eq=False)
class Candidate:
    ref: Reference
    method: str                     # "features" | "template"
    polygon: np.ndarray             # 4x2, scene coords (working scale)
    support: float                  # inliers (features) or NCC (template)
    inlier_ids: set = field(default_factory=set)
    color: float = 0.5              # colour similarity 0..1
    confidence: float = 0.0

    @property
    def item(self) -> str:
        return self.ref.item

    @property
    def rank(self) -> float:
        base = self.support if self.method == "features" else self.support * 10
        return base * (0.5 + 0.5 * self.color)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x0, y0 = self.polygon.min(axis=0)
        x1, y1 = self.polygon.max(axis=0)
        return int(x0), int(y0), int(x1), int(y1)


# ---------------------------------------------------------------- utilities

def load_image(path: str, unchanged: bool = False) -> np.ndarray:
    # read via NumPy: cv2.imread cannot open non-ASCII paths on Windows
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        data = np.zeros(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR) \
        if data.size else None
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if unchanged and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def save_image(path, img: np.ndarray) -> None:
    """cv2.imwrite replacement that also works with non-ASCII paths on Windows."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise OSError(f"cannot encode image for {path}")
    buf.tofile(str(path))


def object_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR image, uint8 mask) cropped to the object.

    Uses alpha if present. Otherwise background = pixels close to the border
    colour *and connected to the border*, so white parts inside the object
    (e.g. white powder in a bag) are kept."""
    if img.shape[2] == 4:
        mask = (img[:, :, 3] > 10).astype(np.uint8) * 255
        bgr = img[:, :, :3].copy()
    else:
        bgr = img
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
        bg_col = np.median(border, axis=0)
        near = (np.linalg.norm(img.astype(np.float32) - bg_col, axis=2) < 30).astype(np.uint8)
        _, lab = cv2.connectedComponents(near)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        edge = edge[[near[lab == e].any() for e in edge]] if len(edge) else edge
        bg = np.isin(lab, edge) & (near > 0)
        mask = (~bg).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if mask.max() == 0:
        mask[:] = 255
    # keep the largest blobs (drops specks), fill holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 2:
        big = stats[1:, cv2.CC_STAT_AREA].max()
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.05 * big]
        mask = np.isin(lab, keep).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, cnts, -1, 255, -1)
    x, y, w, h = cv2.boundingRect(mask)
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
    bgr, mask = bgr[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()
    bgr[mask == 0] = 0
    return bgr, mask


def hue_hist(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Hue/saturation histogram of the coloured (saturated) pixels."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((mask > 0) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    if m.sum() / 255 < 0.03 * max(1, (mask > 0).sum()):
        return None  # mostly grey/white/black: colour is not informative
    h = cv2.calcHist([hsv], [0, 1], m, [18, 4], [0, 180, 60, 256])
    return cv2.normalize(h, None).flatten()


def color_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.5
    return float(np.clip(cv2.compareHist(a, b, cv2.HISTCMP_CORREL), 0, 1))


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def plausible_quad(quad: np.ndarray, ref: Reference, scene_shape) -> bool:
    """Reject degenerate / absurd homographies."""
    q = quad.reshape(4, 2)
    if not cv2.isContourConvex(q.astype(np.float32)):
        return False
    area = cv2.contourArea(q.astype(np.float32))
    sh, sw = scene_shape[:2]
    if area < 0.0002 * sh * sw or area > 1.5 * sh * sw:
        return False
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if sides.min() < 8:
        return False
    rh, rw = ref.image.shape[:2]
    asp_ref = rw / rh
    asp = (sides[0] + sides[2]) / (sides[1] + sides[3])
    if not (asp_ref / 4 < asp < asp_ref * 4):
        return False
    if max(sides[0], sides[2]) > 4 * min(sides[0], sides[2]):
        return False
    if max(sides[1], sides[3]) > 4 * min(sides[1], sides[3]):
        return False
    return True


def rotate_rgba(img, mask, angle):
    """Rotate image+mask by angle (deg) on an expanded canvas."""
    if angle % 360 == 0:
        return img, mask
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s_ = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s_ + w * c), int(h * c + w * s_)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return (cv2.warpAffine(img, M, (nw, nh)),
            cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_NEAREST))


def rotated_quad(shape, angle, scale, center):
    h, w = shape[:2]
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - [w / 2, h / 2]
    a = np.deg2rad(-angle)
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts @ R.T) * scale + np.float32(center)


def _envelope_diff(cur: np.ndarray, bg: np.ndarray, r: int) -> np.ndarray:
    """Per-pixel difference to the *closest* background value within radius r
    (per channel), max over channels. Tolerates small misalignment at edges."""
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    hi, lo = cv2.dilate(bg, k), cv2.erode(bg, k)
    return np.maximum(np.maximum(cur - hi, lo - cur), 0).max(axis=2)


def _local_norm(img: np.ndarray, size: int) -> np.ndarray:
    """Divide each channel by its local mean: cancels lighting that changes
    slowly across the room (a lamp, a coloured light, an open door)."""
    return img / (cv2.blur(img, (size, size)) + 1.0) * 128.0


def foreground_mask(cur: np.ndarray, bg: np.ndarray, use: np.ndarray,
                    raw_out: list | None = None) -> np.ndarray:
    """uint8 mask of pixels that differ from the background image (both float
    BGR, exposure-normalised). A pixel is new if its brightness/colour changed
    a lot, or if its colour *tone* changed (grey object on beige floor), AND it
    still differs after local lighting compensation. Shadows (darker, same
    tone) and 1-2 px misalignment at edges are not foreground."""
    d = _envelope_diff(cur, bg, ALIGN_TOL)
    sc, sb = cur.sum(axis=2) + 1, bg.sum(axis=2) + 1
    ratio = sc / sb
    chroma = np.abs(cur / sc[..., None] - bg / sb[..., None]).max(axis=2)
    bright = np.minimum(sc, sb) > 3 * 45            # tone is unreliable in the dark
    shadow = (ratio > SHADOW_MIN_RATIO) & (ratio < 0.92) & (chroma < SHADOW_CHROMA)
    if raw_out is not None:   # every pixel over a threshold, before any filtering
        raw = (np.abs(cur - bg).max(axis=2) > FG_THRESH) | (chroma > CHROMA_FG)
        raw_out.append(raw.astype(np.uint8) * 255)
    changed = ((d > FG_THRESH) & ~shadow) | ((chroma > CHROMA_FG) & bright)
    # lighting check: still different once both images are locally normalised?
    cn, bn = _local_norm(cur, LIGHT_WINDOW), _local_norm(bg, LIGHT_WINDOW)
    dn = _envelope_diff(cn, bn, ALIGN_TOL)
    changed &= use
    strong = changed & (dn > NORM_THRESH)
    # a changed region where most pixels survive lighting compensation is an
    # object: keep it whole (a uniform object's interior normalises away).
    # Elsewhere (mostly lighting) keep only the lighting-proof pixels.
    fg = strong.copy()
    comp = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab = cv2.connectedComponents(comp)
    if n > 1:
        tot = np.bincount(lab.ravel(), minlength=n)
        good = np.bincount(lab.ravel(), weights=strong.ravel().astype(float), minlength=n)
        whole = good / np.maximum(tot, 1) >= OBJECT_FRAC
        whole[0] = False
        fg |= whole[lab] & changed
    fg = fg.astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return fg


def weak_mask(cur: np.ndarray, bg: np.ndarray, use: np.ndarray) -> np.ndarray:
    """uint8 mask of small changes in dark areas, where camera noise is low: a
    dark item on a dark table changes the image only a little. Used only to
    look for known items (camera references), never reported as unknown."""
    d = _envelope_diff(cur, bg, ALIGN_TOL)
    ratio = (cur.sum(axis=2) + 1) / (bg.sum(axis=2) + 1)
    dark = np.maximum(cur.mean(axis=2), bg.mean(axis=2)) < WEAK_DARK
    shadow = (ratio > SHADOW_MIN_RATIO) & (ratio < 0.92)
    w = ((d > WEAK_THRESH) & dark & use).astype(np.uint8) * 255
    w = cv2.morphologyEx(w, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def video_area(img: np.ndarray) -> np.ndarray:
    """uint8 mask (255 = camera picture) without the player's plain side bars.
    Screen grabs differ in width, so the bars are found in each image: columns
    at the left/right edge that are one flat colour from top to bottom."""
    H, W = img.shape[:2]
    body = img[int(0.05 * H):int(0.9 * H)].astype(np.float32)
    flat = body.std(axis=0).max(axis=1) < BORDER_STD
    left, right = 0, W
    while left < W // 10 and flat[left]:
        left += 1
    while right > W - W // 10 and flat[right - 1]:
        right -= 1
    m = np.zeros((H, W), np.uint8)
    if left > 0:
        left += BORDER_MARGIN             # the picture's own edge next to a bar is unreliable
    if right < W:
        right -= BORDER_MARGIN
    m[:, left:right] = 255
    return m


def rect_mask(shape, regions) -> np.ndarray:
    """uint8 mask (255 = use) with fractional [x0,y0,x1,y1] regions blanked."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in regions or []:
        m[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = 0
    return m


# ---------------------------------------------------------------- detector

class Detector:
    def __init__(self):
        self.sift = cv2.SIFT_create()
        self.refs: list[Reference] = []
        self.expected: dict[str, int] = {}                  # item -> count
        self.variant_expected: dict[tuple[str, str], int] = {}
        self.display: dict[str, str] = {}                   # item -> display name
        self.states: dict[str, str] = {}                    # label -> path
        self.background_frames: list = []                   # (path, item boxes in that frame)
        self.ignore_regions: list = []
        self.escape_room: str | None = None
        self.room: str | None = None

    # ---- setup
    def add_reference(self, name: str, path: str, *, variant: str | None = None,
                      display: str | None = None, item: str | None = None,
                      camera: bool = False):
        """name follows the Open/Closed convention unless item is given."""
        base, state = split_state(name)
        item = item or base
        display = display or self.display.get(item) or item
        self.display.setdefault(item, display)
        raw = load_image(path, unchanged=True)
        bgr, mask = object_mask(raw)
        if camera:  # keep true camera scale; used by the change stage only
            self.refs.append(Reference(item, self.display[item], variant, state, str(path),
                                       bgr, mask, [], None, hue_hist(bgr, mask), camera=True))
            return
        if min(bgr.shape[:2]) < REF_MIN_SIDE:
            f = REF_MIN_SIDE / min(bgr.shape[:2])
            bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.sift.detectAndCompute(gray, cv2.erode(mask, np.ones((3, 3), np.uint8)))
        self.refs.append(Reference(item, self.display[item], variant, state, str(path),
                                   bgr, mask, list(kps), desc, hue_hist(bgr, mask)))

    def set_expected(self, item: str, count: int, variant: str | None = None):
        if variant is None:
            self.expected[split_state(item)[0]] = count
        else:
            self.variant_expected[(item, variant)] = count

    def add_state(self, label: str, path: str):
        self.states[label] = str(path)

    def add_background_frame(self, path: str, exclude=()):
        """A real frame (e.g. one used for training) whose areas outside the
        `exclude` boxes (x0,y0,x1,y1 in that frame's pixels: items, unknown
        objects) show the empty room under that frame's lighting. A change is
        then only reported where the scene also differs from it, which removes
        lighting effects (lamps, reflections) learned from that frame."""
        self.background_frames.append((str(path), [list(map(int, b)) for b in exclude]))
        self._state_cache = None

    @classmethod
    def from_config(cls, cfg_path: str) -> "Detector":
        cfg_path = Path(cfg_path)
        if cfg_path.is_dir():
            cfg_path = cfg_path / "room.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_dir = cfg_path.parent
        det = cls()
        det.escape_room = cfg.get("escape_room")
        det.room = cfg.get("room")
        det.ignore_regions = cfg.get("ignore_regions", [])

        def refs_of(e):
            r = e.get("refs", [])
            return r if isinstance(r, list) else [r]

        for it in cfg.get("items", []):
            name = it["name"]
            item = split_state(name)[0]
            if it.get("display_name"):
                det.display[item] = it["display_name"]
            for r in refs_of(it):
                det.add_reference(name, str(base_dir / r))
            for r in it.get("camera_refs", []):
                det.add_reference(name, str(base_dir / r), camera=True)
            for v in it.get("variants", []):
                for r in refs_of(v):
                    det.add_reference(name, str(base_dir / r), variant=v["name"])
                for r in v.get("camera_refs", []):
                    det.add_reference(name, str(base_dir / r), variant=v["name"], camera=True)
                if v.get("count") is not None:
                    det.set_expected(item, int(v["count"]), variant=v["name"])
            if it.get("count") is not None:
                det.set_expected(item, max(int(it["count"]), det.expected.get(item, 0)))
        for label, p in cfg.get("states", {}).items():
            det.add_state(label, str(base_dir / p))
        for bf in cfg.get("background_frames", []):
            det.add_background_frame(str(base_dir / bf["image"]), bf.get("exclude", []))
        return det

    # ---- reference sanity checks (before looking at the room)
    def reference_requests(self) -> list[dict]:
        reqs = []
        for r in self.refs:
            if not r.camera and len(r.kps) < LOW_TEXTURE_KP:
                reqs.append({
                    "type": "extra_angles",
                    "item": r.display,
                    "reason": f"a reference photo of '{r.display}' has little texture "
                              f"({len(r.kps)} keypoints); using the weaker template fallback "
                              f"(not rotation-invariant). More angles / closer, sharper "
                              f"photos would help.",
                })
        bf = cv2.BFMatcher(cv2.NORM_L2)
        flagged = set()
        for a in self.refs:
            for b in self.refs:
                pair = tuple(sorted((a.item, b.item)))
                if a.item >= b.item or pair in flagged:
                    continue  # same item (variants / states) never needs telling apart
                if a.desc is None or b.desc is None or len(a.kps) < 8 or len(b.kps) < 8:
                    continue
                m = [p[0] for p in bf.knnMatch(a.desc, b.desc, k=2)
                     if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
                if len(m) < MIN_INLIERS:
                    continue
                src = np.float32([a.kps[x.queryIdx].pt for x in m])
                dst = np.float32([b.kps[x.trainIdx].pt for x in m])
                _, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                n = int(inl.sum()) if inl is not None else 0
                if n >= LOOKALIKE_INLIERS:
                    flagged.add(pair)
                    reqs.append({
                        "type": "extra_angles",
                        "items": [a.display, b.display],
                        "reason": f"'{a.display}' and '{b.display}' look alike ({n} shared "
                                  f"geometric matches). Please provide angles showing what "
                                  f"distinguishes them.",
                    })
        return reqs

    # ---- feature-based instances for one reference
    def _feature_candidates(self, ref, s_kps, s_desc, s_pts, scene, bf):
        if ref.desc is None or s_desc is None or len(ref.kps) < 4 or len(s_kps) < 2:
            return []
        pairs = bf.knnMatch(s_desc, ref.desc, k=2)   # scene -> reference
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
        if len(good) < MIN_INLIERS:
            return []
        scene_ids = np.array([m.queryIdx for m in good])
        ref_pts = np.float32([ref.kps[m.trainIdx].pt for m in good])
        sc_pts = s_pts[scene_ids]
        alive = np.ones(len(good), bool)
        rh, rw = ref.image.shape[:2]
        out = []
        for _ in range(MAX_INSTANCES_PER_REF):
            idx = np.flatnonzero(alive)
            if len(idx) < MIN_INLIERS:
                break
            H, inl = cv2.findHomography(ref_pts[idx], sc_pts[idx], cv2.RANSAC,
                                        RANSAC_THRESH, maxIters=5000, confidence=0.999)
            if H is None:
                break
            inl = inl.ravel().astype(bool)
            used = idx[inl]
            if len(used) < MIN_INLIERS:
                break
            alive[used] = False
            ids = set(scene_ids[used].tolist())   # each scene keypoint votes once
            if len(ids) < MIN_INLIERS:
                continue
            quad = cv2.perspectiveTransform(ref.corners, H).reshape(4, 2)
            if not plausible_quad(quad, ref, scene.shape):
                continue
            spread = ref_pts[used]
            if np.ptp(spread[:, 0]) < 0.15 * rw and np.ptp(spread[:, 1]) < 0.15 * rh:
                continue  # inliers from one tiny patch only
            try:
                patch = cv2.warpPerspective(scene, np.linalg.inv(H), (rw, rh))
                col = color_similarity(ref.hist, hue_hist(patch, ref.mask))
            except np.linalg.LinAlgError:
                col = 0.5
            n = len(ids)
            conf = (1 - np.exp(-n / 25)) * (0.7 + 0.3 * col)
            out.append(Candidate(ref, "features", quad, float(n), ids, col, float(conf)))
        return out

    # ---- colour template matching (low-texture refs, and small objects)
    def _template_candidates(self, ref, scene_bgr, angles=(0,), fg=None):
        """Masked colour template matching over scales and rotations.

        fg (uint8 mask, scene coords) limits the search to changed regions
        (something placed/moved compared with the room-state images): much
        faster and far fewer false hits on floors and walls."""
        sh, sw = scene_bgr.shape[:2]
        f = min(1.0, TEMPLATE_SCENE_SIDE / max(sh, sw))
        scene = cv2.resize(scene_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else scene_bgr
        H, W = scene.shape[:2]
        if fg is not None:
            fgs = cv2.resize(fg, (W, H), interpolation=cv2.INTER_NEAREST)
            n, _, stats, _ = cv2.connectedComponentsWithStats(fgs)
            pad = 12
            crops = [(max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad))
                     for x, y, w, h, area in stats[1:] if area >= 40]
        else:
            fgs, crops = None, [(0, 0, W, H)]
        out = []
        for ang in angles:
            img, msk = rotate_rgba(ref.image, ref.mask, ang)
            rh, rw = img.shape[:2]
            obj_w = ref.image.shape[1]
            for frac in np.geomspace(0.015, 0.3, 13):      # object width / scene width
                s = frac * W / obj_w
                tw, th = int(rw * s), int(rh * s)
                if min(tw, th) < TEMPLATE_MIN_SIDE:
                    continue
                t = m = None
                for x0, y0, x1, y1 in crops:
                    if tw >= x1 - x0 or th >= y1 - y0:
                        continue
                    if t is None:
                        t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
                        m = cv2.resize(msk, (tw, th), interpolation=cv2.INTER_NEAREST)
                        if (m > 0).sum() < 60:
                            break
                    res = cv2.matchTemplate(scene[y0:y1, x0:x1], t, cv2.TM_CCOEFF_NORMED, mask=m)
                    res = np.nan_to_num(res, nan=0, posinf=0, neginf=0)
                    peaks = (res >= TEMPLATE_THRESH) & (res == cv2.dilate(res, np.ones((5, 5), np.uint8)))
                    for ry, rx in zip(*np.nonzero(peaks)):
                        score = float(res[ry, rx])
                        x, y = rx + x0, ry + y0
                        if fgs is not None:  # most of the object must be "new"
                            if (fgs[y:y + th, x:x + tw][m > 0] > 0).mean() < 0.35:
                                continue
                        poly = rotated_quad(ref.image.shape, ang, s, (x + tw / 2, y + th / 2))
                        col = color_similarity(ref.hist, hue_hist(scene[y:y + th, x:x + tw], m))
                        if ref.hist is not None and col < TEMPLATE_MIN_COLOR:
                            continue  # wrong colours
                        out.append(Candidate(ref, "template", poly / f, score, color=col,
                                             confidence=float(score * 0.6 * (0.7 + 0.3 * col))))
        out.sort(key=lambda c: -c.rank)
        kept = []
        for c in out:
            if all(iou(c.bbox, k.bbox) < 0.4 for k in kept):
                kept.append(c)
            if len(kept) >= MAX_INSTANCES_PER_REF:
                break
        return kept

    # ---- merging
    @staticmethod
    def _same_object(c: Candidate, a: Candidate) -> tuple[bool, bool]:
        """Return (duplicate, ambiguity_between_different_items)."""
        shared = len(c.inlier_ids & a.inlier_ids)
        kp_conflict = shared > KP_OVERLAP_DUP * max(1, min(len(c.inlier_ids), len(a.inlier_ids)))
        box_iou = iou(c.bbox, a.bbox)
        if c.item != a.item:
            amb = kp_conflict or (c.method == "template" and box_iou > 0.5)
            return amb, amb
        if kp_conflict:
            return True, False
        if c.ref.path == a.ref.path and c.method == a.method == "features":
            diag = np.linalg.norm(a.polygon[0] - a.polygon[2])
            if np.linalg.norm(c.polygon - a.polygon, axis=1).mean() < CORNER_DUP * diag:
                return True, False
        if c.ref.state != a.ref.state and box_iou > OTHER_STATE_IOU_DUP:
            return True, False      # open and closed view of one object
        if box_iou > SAME_ITEM_IOU_DUP:
            return True, False
        if "template" in (c.method, a.method) and box_iou > 0.4:
            return True, False
        return False, False

    # ---- room-level state comparison (per changing zone)
    def _align_to(self, img, base_kps, base_desc, base_shape, bf):
        """Warp img (BGR) onto the base state image. Returns (bgr, valid, H)."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, desc = self.sift.detectAndCompute(g, None)
        H = None
        if desc is not None and base_desc is not None and len(kps) > 20:
            m = [p[0] for p in bf.knnMatch(desc, base_desc, k=2)
                 if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
            if len(m) >= 20:
                H, _ = cv2.findHomography(np.float32([kps[x.queryIdx].pt for x in m]),
                                          np.float32([base_kps[x.trainIdx].pt for x in m]),
                                          cv2.RANSAC, 4.0)
        size = (base_shape[1], base_shape[0])
        if H is None:  # fall back to a plain resize
            sx, sy = size[0] / g.shape[1], size[1] / g.shape[0]
            H = np.float64([[sx, 0, 0], [0, sy, 0], [0, 0, 1]])
        warped = cv2.warpPerspective(img, H, size)
        valid = cv2.warpPerspective(video_area(img), H, size, flags=cv2.INTER_NEAREST)
        return warped, valid, H

    def _state_base(self):
        """Load and align the state images once (cached)."""
        if getattr(self, "_state_cache", None) is not None:
            return self._state_cache
        bf = cv2.BFMatcher(cv2.NORM_L2)
        labels = list(self.states)
        base_img = load_image(self.states[labels[0]])
        k = min(1.0, STATE_SIDE / max(base_img.shape[:2]))
        base_img = cv2.resize(base_img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        b_kps, b_desc = self.sift.detectAndCompute(cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY), None)
        ignore = rect_mask(base_img.shape, self.ignore_regions)
        imgs = {labels[0]: (base_img, video_area(base_img))}
        for lb in labels[1:]:
            w, v, _ = self._align_to(load_image(self.states[lb]), b_kps, b_desc, base_img.shape, bf)
            imgs[lb] = (w, v)
        backs = []
        for path, boxes in self.background_frames:
            img = load_image(path)
            empty = np.full(img.shape[:2], 255, np.uint8)
            pad = BACKGROUND_PAD
            for x0, y0, x1, y1 in boxes:
                empty[max(0, y0 - pad):max(0, y1 + pad), max(0, x0 - pad):max(0, x1 + pad)] = 0
            w, v, H = self._align_to(img, b_kps, b_desc, base_img.shape, bf)
            e = cv2.warpPerspective(empty, H, (base_img.shape[1], base_img.shape[0]),
                                    flags=cv2.INTER_NEAREST)
            backs.append((w, np.minimum(v, e)))
        self._state_cache = (labels, base_img.shape, b_kps, b_desc, ignore, imgs, backs)
        return self._state_cache

    def compare_states(self, scene_bgr) -> dict | None:
        if not self.states:
            return None
        bf = cv2.BFMatcher(cv2.NORM_L2)
        labels, bshape, b_kps, b_desc, ignore, raw, backs = self._state_base()

        def prep(bgr, valid):
            """Blurred float BGR, exposure-normalised per channel, + usable mask."""
            x = cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32)
            # stay clear of the image border / ignored overlays (warp and blur artefacts)
            use = cv2.erode(((valid > 128) & (ignore > 0)).astype(np.uint8),
                            np.ones((2 * EDGE_MARGIN + 1, 2 * EDGE_MARGIN + 1), np.uint8)) > 0
            for c in range(3):
                med = np.median(x[:, :, c][use]) if use.any() else 128.0
                x[:, :, c] *= 128.0 / max(med, 1.0)
            return x, use

        imgs, uses = {}, {}
        for lb in labels:
            imgs[lb], uses[lb] = prep(*raw[lb])
        cur_raw, cur_valid, H_cur = self._align_to(scene_bgr, b_kps, b_desc, bshape, bf)
        cur, cur_use = prep(cur_raw, cur_valid)
        grey = {lb: v.mean(axis=2) for lb, v in imgs.items()}
        cur_g = cur.mean(axis=2)

        # zones: where the reference states differ from each other
        change = np.zeros(bshape[:2], np.uint8)
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                d = np.abs(grey[a] - grey[b])
                change |= ((d > 28) & uses[a] & uses[b]).astype(np.uint8)
        change = cv2.morphologyEx(change * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(change)
        min_area = 0.004 * lab.size
        zones = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        if not zones:  # states identical apart from noise: whole image is one zone
            lab = np.ones(bshape[:2], np.int32)
            zones = [1]
            stats = np.array([[0, 0, 0, 0, 0], [0, 0, bshape[1], bshape[0], lab.size]])

        def score(region):
            out = []
            for lb in labels:
                use = region & uses[lb] & cur_use
                d = float(np.abs(cur_g - grey[lb])[use].mean()) if use.sum() > 50 else 255.0
                out.append({"label": lb, "mean_abs_diff": round(d, 2)})
            out.sort(key=lambda r: r["mean_abs_diff"])
            return out

        def describe(label):
            obj, st = split_state(label)
            return {"object": obj, "state": st} if st else {"object": None, "state": label}

        H_back = np.linalg.inv(H_cur)
        zone_out = []
        for zi, z in enumerate(zones, 1):
            x, y, w, h = stats[z, :4]
            ranking = score(lab == z)
            pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
            box = cv2.perspectiveTransform(pts, H_back).reshape(4, 2)
            d0 = ranking[0]["mean_abs_diff"]
            d1 = ranking[1]["mean_abs_diff"] if len(ranking) > 1 else 255.0
            zone_out.append({
                "zone": zi,
                "bbox_xyxy": [int(box[:, 0].min()), int(box[:, 1].min()),
                              int(box[:, 0].max()), int(box[:, 1].max())],
                **describe(ranking[0]["label"]),
                "matches": ranking[0]["label"],
                "ambiguous": (d1 - d0) < max(3.0, 0.2 * d1),
                "ranking": ranking,
            })
        overall = score(np.isin(lab, zones))
        d0 = overall[0]["mean_abs_diff"]
        d1 = overall[1]["mean_abs_diff"] if len(overall) > 1 else 255.0
        res = {**describe(overall[0]["label"]), "matches": overall[0]["label"],
               "ambiguous": (d1 - d0) < max(3.0, 0.2 * d1), "ranking": overall,
               "zones": zone_out}
        res["mixed"] = len({z["matches"] for z in zone_out if not z["ambiguous"]}) > 1

        # foreground: what differs from the best-matching state, zone by zone
        bg = imgs[overall[0]["label"]].copy()
        for z, zo in zip(zones, zone_out):
            sel = lab == z
            bg[sel] = imgs[zo["matches"]][sel]
        raw = []
        size = (scene_bgr.shape[1], scene_bgr.shape[0])
        fg = foreground_mask(cur, bg, cur_use, raw)
        weak = weak_mask(cur, bg, cur_use)
        for b_img, b_valid in backs:   # learned empty areas: must differ from those too
            both = np.minimum(b_valid, cur_valid)      # same area -> same exposure scaling
            bimg, buse = prep(b_img, both)
            cur_b, _ = prep(cur_raw, both)
            fg[(foreground_mask(cur_b, bimg, buse) == 0) & buse] = 0
            weak[(weak_mask(cur_b, bimg, buse) == 0) & buse] = 0
        if backs:
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        res["_foreground"] = cv2.warpPerspective(fg, H_back, size, flags=cv2.INTER_NEAREST)
        res["_weak"] = cv2.warpPerspective(weak, H_back, size, flags=cv2.INTER_NEAREST)
        res["_raw_diff"] = cv2.warpPerspective(raw[0], H_back, size, flags=cv2.INTER_NEAREST)
        return res

    # ---- change detection + identification (see blobs.py)
    def foreground(self, scene_bgr: np.ndarray) -> np.ndarray | None:
        """uint8 mask of what differs from the room-state images (None if none)."""
        rs = self.compare_states(scene_bgr)
        return None if rs is None else rs["_foreground"]

    def _change_stage(self, scene, fg, accepted: list, f: float, weak=None) -> list[dict]:
        from blobs import LARGE_BLOB_FRAC, MIN_BLOB_FRAC as MIN_BLOB_FRAC_SMALL_LIMIT
        from blobs import change_blobs, explain_blob
        H, W = scene.shape[:2]
        covered = np.zeros((H, W), np.uint8)
        for c in accepted:
            cv2.fillPoly(covered, [np.int32(np.round(c.polygon))], 255)
        def is_small(r):
            return r.camera and (r.mask > 0).sum() < SMALL_REF_AREA
        refs = [r for r in self.refs if not is_small(r)]   # tiny refs match anything in a big blob
        cache = getattr(self, "_orient_cache", None)
        if cache is None:
            cache = self._orient_cache = {}
        changes = []
        for i, b in enumerate(change_blobs(fg), 1):
            x0, y0, x1, y1 = b.bbox
            rec = {"change": i, "bbox_xyxy": self._scale_bbox(b.bbox, f),
                   "area_px": int(b.area / f / f)}
            inside = (covered[y0:y1, x0:x1][b.mask > 0] > 0).mean()
            if inside > 0.5:
                rec["kind"] = "explained_by_features"
                changes.append(rec)
                continue
            if b.area > LARGE_BLOB_FRAC * H * W:
                rec["kind"] = "large_change"       # person / moved furniture: not identified
                changes.append(rec)
                continue
            placements, leftover = explain_blob(b, scene, refs, cache)
            for p in placements:
                conf = p.score * (0.95 if p.ref.camera else 0.75)
                accepted.append(Candidate(p.ref, "change+camera_ref" if p.ref.camera else
                                          "change+photo_ref", p.polygon, p.score,
                                          color=p.color, confidence=float(conf)))
            rec["identified"] = [p.ref.display for p in placements]
            left = int((leftover > 0).sum())
            # nothing fits at all -> always ask; part fits -> ask if the rest is big
            if left > 0.35 * b.area and (not placements or left > MIN_UNKNOWN_FRAC * H * W):
                rec["kind"] = "unidentified" if not placements else "partly_identified"
                if placements:   # leftover still big: report it too
                    changes.append(dict(rec))
                    rec = {"change": i, "bbox_xyxy": rec["bbox_xyxy"], "kind": "unidentified",
                           "area_px": int(left / f / f)}
            else:
                rec["kind"] = "identified"
            changes.append(rec)

        # small changes (below the blob size, e.g. a padlock far from the camera):
        # only checked against small camera references, never reported as unknown
        small_refs = [r for r in self.refs if is_small(r)]
        if small_refs:
            big = {c["change"] for c in changes}
            for b in change_blobs(fg, SMALL_BLOB_FRAC):
                if b.area >= MIN_BLOB_FRAC_SMALL_LIMIT * H * W:
                    continue          # already handled above
                fit = [r for r in small_refs                 # similar size only
                       if 0.4 <= b.area / ((r.mask > 0).sum() * f * f) <= 2.5]
                if not fit:
                    continue
                placements, _ = explain_blob(b, scene, fit, cache)
                # a small blob holds at most one copy of an item: keep the best
                one = {}
                for p in placements:
                    if p.ref.item not in one or p.score > one[p.ref.item].score:
                        one[p.ref.item] = p
                placements = list(one.values())
                for p in placements:
                    accepted.append(Candidate(p.ref, "change+camera_ref", p.polygon, p.score,
                                              color=p.color, confidence=float(p.score * 0.7)))
                if placements:
                    changes.append({"change": len(big) + 1 + len([c for c in changes if c.get("small")]),
                                    "bbox_xyxy": self._scale_bbox(b.bbox, f),
                                    "area_px": int(b.area / f / f), "small": True,
                                    "identified": [p.ref.display for p in placements],
                                    "kind": "identified"})

        # weak changes (dark item on a dark table): known items only, strict fit
        if weak is not None:
            big_refs = [r for r in refs if r.camera]
            for b in change_blobs(weak):
                x0, y0, x1, y1 = b.bbox
                inside = b.mask > 0
                if (fg[y0:y1, x0:x1][inside] > 0).mean() > 0.5 or \
                        (covered[y0:y1, x0:x1][inside] > 0).mean() > 0.5:
                    continue                              # already handled as a normal change
                taken = np.zeros((H, W), np.uint8)
                for c in accepted:
                    cv2.fillPoly(taken, [np.int32(np.round(c.polygon))], 255)
                if (taken[y0:y1, x0:x1][inside] > 0).mean() > 0.5:
                    continue
                placements, _ = explain_blob(b, scene, big_refs, cache)
                placements = [p for p in placements if p.score >= WEAK_ACCEPT]
                for p in placements:
                    accepted.append(Candidate(p.ref, "weak_change+camera_ref", p.polygon, p.score,
                                              color=p.color, confidence=float(p.score * 0.8)))
                if placements:
                    changes.append({"change": len(changes) + 1, "weak": True,
                                    "bbox_xyxy": self._scale_bbox(b.bbox, f),
                                    "area_px": int(b.area / f / f),
                                    "identified": [p.ref.display for p in placements],
                                    "kind": "identified"})
        return changes

    # ---- main entry
    def detect(self, scene_bgr: np.ndarray, debug: bool = False,
               template_pass: bool = False, debug_images: bool = False) -> dict:
        H0, W0 = scene_bgr.shape[:2]
        f = min(1.0, MAX_SCENE_SIDE / max(H0, W0))
        scene = cv2.resize(scene_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else scene_bgr
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        s_kps, s_desc = self.sift.detectAndCompute(gray, None)
        s_pts = np.float32([k.pt for k in s_kps]) if s_kps else np.zeros((0, 2), np.float32)
        bf = cv2.BFMatcher(cv2.NORM_L2)

        room_state = self.compare_states(scene_bgr)
        fg = None
        if room_state is not None:
            fg = room_state.pop("_foreground")
            raw_diff = room_state.pop("_raw_diff")
            weak = room_state.pop("_weak")
            if f < 1:
                fg = cv2.resize(fg, (scene.shape[1], scene.shape[0]), interpolation=cv2.INTER_NEAREST)
                weak = cv2.resize(weak, (scene.shape[1], scene.shape[0]), interpolation=cv2.INTER_NEAREST)

        cands: list[Candidate] = []
        for ref in self.refs:
            if ref.camera:
                continue
            if len(ref.kps) >= LOW_TEXTURE_KP:
                cands += self._feature_candidates(ref, s_kps, s_desc, s_pts, scene, bf)
            else:
                cands += self._template_candidates(ref, scene, TEMPLATE_ANGLES, fg)
        # EXPERIMENTAL second pass (off by default): colour templates for items
        # still short of their expected count (small, blurry objects that
        # features miss). Only where the image differs from the room-state
        # images, so it needs state images. In tests it found some missed bags
        # but also produced wrong boxes, so it is opt-in (--template-pass).
        if template_pass and fg is not None:
            found = {}
            for c in cands:
                if c.method == "features":
                    found[c.item] = found.get(c.item, 0) + 1
            for ref in self.refs:
                if ref.camera:
                    continue
                exp = self.expected.get(ref.item)
                # only items with a known count: plain objects (e.g. a brown book)
                # otherwise match too many places
                if len(ref.kps) >= LOW_TEXTURE_KP and exp is not None and found.get(ref.item, 0) < exp:
                    cands += self._template_candidates(ref, scene, TEMPLATE_ANGLES, fg)

        # ---- greedy global merge, best first
        cands.sort(key=lambda c: (c.method != "features", -c.rank))
        accepted: list[Candidate] = []
        ambiguities = set()
        for c in cands:
            for a in accepted:
                dup, amb = self._same_object(c, a)
                if amb:
                    ambiguities.add(tuple(sorted((c.ref.display, a.ref.display))))
                if dup:
                    break
            else:
                accepted.append(c)

        # ---- change stage: identify what is new compared with the empty room
        changes = []
        if fg is not None:
            changes = self._change_stage(scene, fg, accepted, f, weak)

        requests: list[dict] = []
        for ch in changes:
            if ch["kind"] == "unidentified":
                requests.append({
                    "type": "clarification",
                    "bbox_xyxy": ch["bbox_xyxy"],
                    "reason": f"unidentified object at {ch['bbox_xyxy']} (change #{ch['change']}). "
                              f"What is it? It can then be added as a camera reference "
                              f"(make_camera_ref.py).",
                })
        for a, b in sorted(ambiguities):
            requests.append({"type": "extra_angles", "items": [a, b],
                             "reason": f"the same region matched both '{a}' and '{b}'. "
                                       f"Please provide angles that distinguish them."})

        # ---- enforce expected counts (per variant first, then per item)
        by_item: dict[str, list[Candidate]] = {}
        for c in accepted:
            by_item.setdefault(c.item, []).append(c)
        detections, summary = [], {}
        for item in sorted({r.item for r in self.refs}):
            disp = self.display.get(item, item)
            lst = sorted(by_item.get(item, []), key=lambda c: -c.confidence)
            dropped = []
            for (it, var), cap in self.variant_expected.items():
                if it != item:
                    continue
                of_var = [c for c in lst if c.ref.variant == var]
                if len(of_var) > cap:
                    extra = of_var[cap:]
                    dropped += extra
                    extra_ids = {id(c) for c in extra}
                    lst = [c for c in lst if id(c) not in extra_ids]
            exp = self.expected.get(item)
            if exp is not None and len(lst) > exp:
                dropped += lst[exp:]
                lst = lst[:exp]
            if dropped:
                requests.append({"type": "clarification", "item": disp,
                                 "reason": f"found {len(lst) + len(dropped)} possible '{disp}' "
                                           f"but expected {exp if exp is not None else len(lst)}; "
                                           f"kept the strongest. Is the count right, or is a "
                                           f"similar-looking object in the room?",
                                 "dropped_bboxes": [self._scale_bbox(d.bbox, f) for d in dropped]})
            if exp is not None and len(lst) < exp:
                requests.append({"type": "extra_angles", "item": disp,
                                 "reason": f"found {len(lst)} of {exp} expected '{disp}'. The "
                                           f"missing ones may be hidden, out of frame, too small "
                                           f"in this view, or seen from an angle not covered by "
                                           f"the references. Another room angle or reference "
                                           f"angle would help."})
            summary[disp] = {"found": len(lst), "expected": exp}
            states = sorted({c.ref.state for c in lst if c.ref.state})
            if states:
                summary[disp]["states"] = {s: sum(c.ref.state == s for c in lst) for s in states}
            lst.sort(key=lambda c: (c.bbox[0], c.bbox[1]))   # numbering left-to-right
            for i, c in enumerate(lst, 1):
                rec = {
                    "item": disp,
                    "instance": i,
                    "state": c.ref.state,
                    "confidence": round(c.confidence, 3),
                    "bbox_xyxy": self._scale_bbox(c.bbox, f),
                    "polygon": (c.polygon / f).round(1).tolist(),
                    "center": [round(float(c.polygon[:, 0].mean() / f), 1),
                               round(float(c.polygon[:, 1].mean() / f), 1)],
                    "method": c.method,
                    "support": int(c.support) if c.method == "features" else round(c.support, 3),
                    "reference": "camera" if c.ref.camera else "photo",
                }
                if rec["state"] is None:
                    del rec["state"]
                if debug:
                    rec["debug"] = {"variant": c.ref.variant, "reference": Path(c.ref.path).name,
                                    "color_similarity": round(c.color, 3)}
                weak = (c.method == "features" and c.support < STRONG_INLIERS) or \
                    c.method in ("template", "change+photo_ref")
                if weak:
                    rec["note"] = "low confidence"
                    requests.append({"type": "extra_angles", "item": disp, "instance": i,
                                     "reason": f"'{disp}' #{i} is a weak match (support "
                                               f"{rec['support']}). A clearer/closer view would "
                                               f"confirm it."})
                detections.append(rec)

        result = {
            "escape_room": self.escape_room,
            "room": self.room,
            "image_size": [W0, H0],
            "detections": detections,
            "summary": summary,
            "requests": self.reference_requests() + requests,
        }
        if fg is not None:
            result["changes"] = changes
            if debug_images:   # full-resolution masks for the diagnostic images
                full = (W0, H0)
                result["_debug"] = {
                    "raw": raw_diff,
                    "filtered": cv2.resize(fg, full, interpolation=cv2.INTER_NEAREST) if f < 1 else fg,
                }
        if room_state is not None:
            result["room_state"] = room_state
            if room_state["ambiguous"]:
                result["requests"].append({
                    "type": "clarification",
                    "reason": f"overall room state is unclear between "
                              f"'{room_state['ranking'][0]['label']}' and "
                              f"'{room_state['ranking'][1]['label']}'.",
                })
        return result

    @staticmethod
    def _scale_bbox(b, f):
        return [round(v / f) for v in b]


# ---------------------------------------------------------------- drawing

def draw(scene_bgr: np.ndarray, result: dict) -> np.ndarray:
    out = scene_bgr.copy()
    palette = [(0, 200, 0), (0, 128, 255), (255, 0, 200), (255, 200, 0), (0, 0, 255), (200, 0, 255)]
    items = sorted({d["item"] for d in result["detections"]})
    t = max(2, round(max(out.shape[:2]) / 600))

    def label_at(text, x, y, col):
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, t + 2)[0][0]
        x = max(0, min(int(x), out.shape[1] - tw - 4))     # keep the label inside the image
        y = max(15, y)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 0, 0), t + 2, cv2.LINE_AA)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, col, t, cv2.LINE_AA)

    for z in result.get("room_state", {}).get("zones", []):
        x0, y0, x1, y1 = z["bbox_xyxy"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), 1)
        st = z["state"] or z["matches"]
        label_at(f'zone {z["zone"]}: {st}{"?" if z["ambiguous"] else ""}', x0 + 4, y0 + 18,
                 (255, 255, 255))
    for ch in result.get("changes", []):
        if ch["kind"] == "unidentified":
            x0, y0, x1, y1 = ch["bbox_xyxy"]
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255), t)
            ly = y1 + 18 * t // 2 if y1 + 30 < out.shape[0] else y0 - 8
            label_at(f'unknown? (change {ch["change"]})', x0, ly, (0, 0, 255))
    for d in result["detections"]:
        col = palette[items.index(d["item"]) % len(palette)]
        cv2.polylines(out, [np.int32(np.round(d["polygon"]))], True, col, t)
        x0, y0 = d["bbox_xyxy"][:2]
        st = f' [{d["state"]}]' if d.get("state") else ""
        label_at(f'{d["item"]} #{d["instance"]}{st} ({d["confidence"]:.2f})', x0, y0 - 6, col)
    return out


def draw_raw_diff(scene_bgr: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Image 1: every changed pixel before filtering (shadows, overlays, noise)."""
    out = (scene_bgr * 0.45).astype(np.uint8)
    out[raw > 0] = (0, 0, 255)
    cv2.putText(out, f"raw differences: {int((raw > 0).sum())} px (before filtering)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_filtered(scene_bgr: np.ndarray, filtered: np.ndarray, result: dict) -> np.ndarray:
    """Image 2: changes left after removing shadows, ignored regions and specks,
    grouped into numbered blobs (labelled with what the change stage made of them)."""
    out = (scene_bgr * 0.45).astype(np.uint8)
    out[filtered > 0] = (0, 200, 255)
    colors = {"identified": (0, 255, 0), "unidentified": (0, 0, 255),
              "partly_identified": (0, 165, 255), "large_change": (255, 0, 255),
              "explained_by_features": (255, 255, 0)}
    seen = set()
    for ch in result.get("changes", []):
        x0, y0, x1, y1 = ch["bbox_xyxy"]
        col = colors.get(ch["kind"], (255, 255, 255))
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
        if ch["change"] in seen:
            continue
        seen.add(ch["change"])
        what = ", ".join(ch.get("identified", [])) or ch["kind"]
        txt = f'{ch["change"]}: {what}'
        cv2.putText(out, txt, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, txt, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    n = len(seen)
    cv2.putText(out, f"filtered differences: {n} blobs", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- capture

def grab_screen(monitor: int = 1) -> np.ndarray:
    try:
        import mss  # optional, free (MIT)
    except ImportError:
        sys.exit("screen capture needs `pip install mss` (or pass an image path)")
    with mss.mss() as s:
        shot = np.array(s.grab(s.monitors[monitor]))
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)


# ---------------------------------------------------------------- CLI

def _kv(s: str) -> tuple[str, str]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"expected name=value, got {s!r}")
    k, v = s.split("=", 1)
    return k.strip(), v.strip()


def format_runtime(times: dict) -> str:
    """Console block with the time of each step and the total, in seconds."""
    names = {"startup": "startup (loading libraries)", "load_room": "load room + references",
             "load_image": "load image", "detect": "detection", "save": "save results",
             "total": "TOTAL (end to end)"}
    w = max(len(names[k]) for k in times)
    lines = ["", "Runtime:"]
    for k, v in times.items():
        if k == "total":
            lines.append("  " + "-" * (w + 10))
        lines.append(f"  {names[k]:<{w}} {v:7.2f} s")
    return "\n".join(lines)


def main(argv=None, started: float | None = None):
    ap = argparse.ArgumentParser(
        description="Phase 1: detect escape-room items in one image (local, free).",
        epilog="Basic mode (default) writes only result.json and prints it. "
               "Debug mode (--debug) also writes the three images: "
               "1_raw_differences.png, 2_filtered_differences.png, 3_annotated.png.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="path to the current room image / screenshot")
    src.add_argument("--screen", action="store_true", help="grab the current screen (needs mss)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--config", help="room folder or room JSON (items, refs, counts, states)")
    ap.add_argument("--ref", action="append", type=_kv, default=[],
                    metavar="ITEM=PATH", help="reference image for an item (repeatable)")
    ap.add_argument("--count", action="append", type=_kv, default=[],
                    metavar="ITEM=N", help="expected number of identical copies")
    ap.add_argument("--state", action="append", type=_kv, default=[],
                    metavar="LABEL=PATH", help="whole-room state image (repeatable)")
    ap.add_argument("--out", default="out", help="output folder (default: out)")
    ap.add_argument("--debug", "--debug-images", dest="debug_images", action="store_true",
                    help="debug mode: also write the three diagnostic images")
    ap.add_argument("--show-internal", action="store_true",
                    help="developer only: add internal variant/reference names to the JSON")
    ap.add_argument("--template-pass", action="store_true",
                    help="EXPERIMENTAL: colour-template search for items below their expected "
                         "count, inside changed regions (needs state images; slower)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    times = {}
    if started is not None:                          # run from the command line
        times["startup"] = t0 - started
    det = Detector.from_config(args.config) if args.config else Detector()
    for item, p in args.ref:
        det.add_reference(item, p)
    for item, n in args.count:
        det.set_expected(item, int(n))
    for label, p in args.state:
        det.add_state(label, p)
    if not det.refs and not det.states:
        ap.error("give at least one --ref / --state or a --config")

    t1 = time.perf_counter()
    times["load_room"] = t1 - t0
    try:
        scene = grab_screen(args.monitor) if args.screen else load_image(args.image)
    except FileNotFoundError as e:
        ap.error(str(e))
    t2 = time.perf_counter()
    times["load_image"] = t2 - t1
    result = det.detect(scene, debug=args.show_internal, template_pass=args.template_pass,
                        debug_images=args.debug_images)
    t3 = time.perf_counter()
    times["detect"] = t3 - t2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dbg = result.pop("_debug", None)
    written = [out / "result.json"]
    if args.debug_images:
        imgs = {"3_annotated.png": draw(scene, result)}
        if dbg is not None:   # difference images need room-state images
            imgs = {"1_raw_differences.png": draw_raw_diff(scene, dbg["raw"]),
                    "2_filtered_differences.png": draw_filtered(scene, dbg["filtered"], result),
                    **imgs}
        for name, img in imgs.items():
            save_image(out / name, img)
            written.append(out / name)
    end = time.perf_counter()
    times["save"] = end - t3
    times["total"] = end - (started if started is not None else t0)
    result["runtime_seconds"] = {k: round(v, 3) for k, v in times.items()}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("\nwrote " + ", ".join(str(w) for w in written), file=sys.stderr)
    # console only (stderr), so the JSON on stdout stays machine-readable
    print(format_runtime(times), file=sys.stderr)
    return result


if __name__ == "__main__":
    main(started=_T_START)
