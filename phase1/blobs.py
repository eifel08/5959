"""Change-detection stage: find "something new" in the frame and identify it.

1. The frame is compared with the empty-room state images (see
   Detector.compare_states); pixels that changed, minus shadows, form the
   foreground. Nearby fragments are grouped into blobs.
2. Each blob is "explained" greedily by placing references into it:
   camera-scale references (crops from the real camera feed, same blur /
   compression / lighting) at their real size (+-30 %), or, for items that
   have none yet, the phone reference photos scaled to the blob.
   Every placement is scored by appearance (masked colour correlation), by
   how much of the placed silhouette lies on the blob, and by colour.
3. Pixels explained by a placement are removed, and the search repeats. So two
   touching or overlapping identical items become two placements, and one
   item is never counted twice (each pixel is explained once).
4. Whatever is left unexplained is reported as an unidentified object, so the
   user can say what it is (and turn it into a camera reference with
   make_camera_ref.py).

Everything is local OpenCV / NumPy: free, unlimited, no external services.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

_POOL = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)   # OpenCV releases the GIL

MIN_BLOB_FRAC = 0.0004     # ignore changes smaller than this fraction of the frame
LARGE_BLOB_FRAC = 0.06     # bigger than this: a person / moved furniture, not identified
GROUP_GAP = 25             # px: fragments closer than this are one blob
CAMERA_SCALES = (0.7, 0.8, 0.9, 1.0, 1.12, 1.25, 1.4)   # fixed cameras: true size most likely
COARSE_SLACK = 0.1          # coarse search keeps near misses; the fine search decides
PHOTO_AREA_RATIOS = (0.4, 0.6, 0.85, 1.1)   # phone refs: object area / blob area
ANGLES = range(0, 360, 30)
ACCEPT_CAMERA = 0.70       # minimum placement score, camera references
ACCEPT_PHOTO = 0.80        # minimum placement score, phone references
MIN_COVER = 0.55           # share of the placed silhouette that must be "changed"
LOOSE_COVER = 0.12         # camera refs: with a strong appearance match, this little change is enough
STRONG_NCC = 0.75          # appearance correlation that counts as strong
MIN_NEW = 0.3              # share that must be not yet explained by another placement
MIN_COLOR = 0.2            # colour similarity needed for coloured references
MAX_PER_BLOB = 8
AREA_BONUS = 0.1           # rank bonus for the share of the blob a placement explains
REFINE_TOP = 3             # references refined per step
SAME_PLACE_IOU = 0.6       # a placement overlapping an earlier one of the same item this much is a duplicate
SEARCH_SIDE = 60           # blobs are searched at about this size (px, longest side)
GOOD_ENOUGH = 0.75         # camera-ref score that skips the slower phone-photo search


@dataclass
class Blob:
    bbox: tuple[int, int, int, int]   # x0, y0, x1, y1 (scene coords)
    mask: np.ndarray                  # uint8, bbox-sized
    area: int


@dataclass
class Placement:
    ref: object
    polygon: np.ndarray               # 4x2 scene coords
    score: float
    ncc: float
    cover: float
    color: float
    mask: np.ndarray                  # uint8 in crop coords
    offset: tuple[int, int]           # crop top-left in scene coords
    window: tuple[int, int, int, int] # x, y, w, h of the template in crop coords


def change_blobs(fg: np.ndarray, min_frac: float = MIN_BLOB_FRAC) -> list[Blob]:
    """Group foreground fragments into blobs, sorted left-to-right."""
    H, W = fg.shape[:2]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GROUP_GAP, GROUP_GAP))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(fg, k))
    out = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        m = ((lab[y:y + h, x:x + w] == i) & (fg[y:y + h, x:x + w] > 0)).astype(np.uint8) * 255
        area = int((m > 0).sum())
        if area < min_frac * H * W:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,       # bridge small gaps inside the object
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m, cnts, -1, 255, -1)       # fill holes inside the object
        out.append(Blob((int(x), int(y), int(x + w), int(y + h)), m, int((m > 0).sum())))
    out.sort(key=lambda b: (b.bbox[0], b.bbox[1]))
    return out


def _orientations(ref, cache: dict):
    """Rotated/mirrored copies of a reference, cached. Phone photos are first
    shrunk (they are only ever placed at blob size). Returns
    [(img, mask, angle, shrink)]."""
    key = id(ref)
    if key not in cache:
        from detect import rotate_rgba
        shrink = 1.0 if ref.camera else min(1.0, 200 / max(ref.image.shape[:2]))
        img0 = cv2.resize(ref.image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        msk0 = cv2.resize(ref.mask, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_NEAREST)
        outs = []
        for flip in (False, True):                  # back side looks the same -> mirrored
            img = img0[:, ::-1].copy() if flip else img0
            msk = msk0[:, ::-1].copy() if flip else msk0
            for a in ANGLES:
                im, mk = rotate_rgba(img, msk, a)
                outs.append((im, mk, a, shrink))
        cache[key] = outs
    return cache[key]


def explain_blob(blob: Blob, scene: np.ndarray, refs: list, cache: dict):
    """Greedy placement of references into one blob.
    Returns (placements, leftover_mask_in_scene_bbox_coords)."""
    from detect import color_similarity, hue_hist, rotated_quad

    x0, y0, x1, y1 = blob.bbox
    bw, bh = x1 - x0, y1 - y0
    pad = int(0.5 * max(bw, bh)) + 8
    H, W = scene.shape[:2]
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
    # search at reduced resolution (k): placements are coarse anyway
    k = min(1.0, SEARCH_SIDE / max(bw, bh))
    full0 = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
    full0[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = blob.mask
    crop = cv2.resize(scene[cy0:cy1, cx0:cx1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    full = (cv2.resize(full0, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            ).astype(np.float32)
    remaining = full.copy()
    blob_area = full.sum()
    blob_hist = hue_hist(scene[y0:y1, x0:x1], blob.mask)

    # candidate references: colour-compatible; camera refs replace phone refs
    have_camera = {(r.item, r.variant, r.state) for r in refs if r.camera}
    cands = []
    for r in refs:
        if not r.camera and (r.item, r.variant, r.state) in have_camera:
            continue
        if r.hist is not None and blob_hist is not None and \
                color_similarity(r.hist, blob_hist) < MIN_COLOR / 2:
            continue
        ref_area = max(1, (r.mask > 0).sum())
        if r.camera:
            if blob.area / ref_area < 0.1:
                continue                              # blob far too small for this item
            scales = CAMERA_SCALES
        else:
            scales = [np.sqrt(blob.area * q / ref_area) for q in PHOTO_AREA_RATIOS]
        cands.append((r, [sc * k for sc in scales]))   # ref px -> search px
    cam_cands = [c for c in cands if c[0].camera]
    photo_cands = [c for c in cands if not c[0].camera]

    placements = []
    min_item = None   # smallest silhouette placed so far (search px)
    for _ in range(MAX_PER_BLOB):
        # thin slivers left at edges are not another object
        solid = cv2.morphologyEx(remaining, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        rem_area = remaining.sum()
        if placements and solid.sum() < 0.35 * min_item:
            break
        best = None          # (final, raw score, ...) of the best *acceptable* placement
        for group in (cam_cands, photo_cands):
            if group is photo_cands and best is not None and best[0] >= GOOD_ENOUGH:
                break                                 # a camera reference already fits well
            jobs = [(r, img, msk, ang, shrink, s) for r, scales in group
                    for img, msk, ang, shrink in _orientations(r, cache) for s in scales]

            def run(job, crop=crop, full=full, remaining=remaining, rem_area=rem_area):
                r, img, msk, ang, shrink, s = job
                res = _score_template(r, img, msk, s / shrink, crop, full, remaining, rem_area)
                if res is None:
                    return None
                sc, xx, yy, tw, th, m, ncc_v, cov_v = res
                final, _ = _final(r, sc, crop, xx, yy, tw, th, m, slack=COARSE_SLACK)
                if final is None:
                    return None
                return (final, sc, r, ang, s, xx, yy, tw, th, m, ncc_v, cov_v)

            found = [res for res in _POOL.map(run, jobs) if res is not None]
            # refine the best few references; keep the best that truly passes
            top, seen = [], set()
            for res in sorted(found, key=lambda t: -_rank(t, remaining, rem_area)):
                if id(res[2]) not in seen:
                    seen.add(id(res[2]))
                    top.append(res)
                if len(top) == REFINE_TOP:
                    break
            for res in top:
                if best is not None and _rank(res, remaining, rem_area) <= \
                        _rank(best, remaining, rem_area) - COARSE_SLACK:
                    break
                ref_best = _refine(res, crop, full, remaining, rem_area)
                if _final(ref_best[2], ref_best[1], crop, *ref_best[5:10])[0] is None:
                    continue
                if best is None or _rank(ref_best, remaining, rem_area) > \
                        _rank(best, remaining, rem_area):
                    best = ref_best
        if best is None:
            break
        final, sc, r, ang, s, xx, yy, tw, th, m, ncc_v, cov_v = best
        col = color_similarity(r.hist, hue_hist(crop[yy:yy + th, xx:xx + tw], m))
        placed = np.zeros_like(remaining)
        placed[yy:yy + th, xx:xx + tw] = m > 0
        dup = False
        for p in placements:
            if p.ref.item != r.item:
                continue
            prev = np.zeros_like(remaining)
            px, py, pw, ph = p.window
            prev[py:py + ph, px:px + pw] = p.mask > 0
            inter = (placed * prev).sum()
            if inter / max(1.0, min(placed.sum(), prev.sum())) > SAME_PLACE_IOU:
                dup = True
        if dup:
            break
        center = (cx0 + (xx + tw / 2) / k, cy0 + (yy + th / 2) / k)
        poly = rotated_quad(r.image.shape, ang, s / k, center)
        placed = cv2.dilate(placed, np.ones((3, 3), np.uint8))
        remaining[placed > 0] = 0
        placements.append(Placement(r, poly, float(final), ncc_v, cov_v, col, m,
                                    (cx0, cy0), (xx, yy, tw, th)))
        area = float((m > 0).sum())
        min_item = area if min_item is None else min(min_item, area)
    rem0 = cv2.resize(remaining, (full0.shape[1], full0.shape[0]), interpolation=cv2.INTER_NEAREST)
    rem0 = cv2.morphologyEx((rem0 > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    leftover = (rem0[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] > 0) & (blob.mask > 0)
    return placements, leftover.astype(np.uint8) * 255


def _rank(res, remaining, rem_area):
    """Order of greedy placement: score, plus a bonus for explaining more of
    what is still unexplained (one big item before small ones that would
    only cover parts of it)."""
    xx, yy, tw, th, m = res[5:10]
    new = float((remaining[yy:yy + th, xx:xx + tw] * (m > 0)).sum())
    return res[0] + AREA_BONUS * new / max(1.0, rem_area)


def _score_template(r, img, msk, f, crop, full, remaining, rem_area):
    """Best placement of one resized template; None if it fits nowhere."""
    tw, th = int(img.shape[1] * f), int(img.shape[0] * f)
    if min(tw, th) < 6 or tw >= crop.shape[1] or th >= crop.shape[0]:
        return None
    m = cv2.resize(msk, (tw, th), interpolation=cv2.INTER_NEAREST)
    mf = (m > 0).astype(np.float32)
    m_area = mf.sum()
    if m_area < 25:
        return None
    cover = cv2.matchTemplate(full, mf, cv2.TM_CCORR) / m_area
    new = cv2.matchTemplate(remaining, mf, cv2.TM_CCORR)
    strict = (cover >= MIN_COVER) & (new >= MIN_NEW * m_area)
    if r.camera:
        loose = (cover >= LOOSE_COVER) & (new >= LOOSE_COVER * m_area)
    else:
        loose = strict                      # phone photos: no appearance shortcut
    if not loose.any():
        return None
    t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    ncc = cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED, mask=m)
    ncc = np.nan_to_num(ncc, nan=-1, posinf=-1, neginf=-1)
    # normally most of the silhouette must be "changed"; an item whose colour is
    # close to the background is only partly changed, so a very strong
    # appearance match may stand in for the missing part
    shortcut = loose & (ncc >= STRONG_NCC) & ~strict
    ok = strict | shortcut
    if not ok.any():
        return None
    explain = np.minimum(1.0, new / max(1.0, min(m_area, rem_area)))
    cover_eff = np.where(shortcut, 0.9 * ncc, cover)   # appearance stands in for coverage
    score = 0.45 * np.clip(ncc, 0, 1) + 0.35 * cover_eff + 0.2 * explain
    score[~ok] = -1
    yy, xx = np.unravel_index(np.argmax(score), score.shape)
    return float(score[yy, xx]), xx, yy, tw, th, m, float(ncc[yy, xx]), float(cover[yy, xx])


def _final(r, sc, crop, xx, yy, tw, th, m, slack=0.0):
    """Colour-weighted score, or (None, col) if the placement is not acceptable."""
    from detect import color_similarity, hue_hist
    col = color_similarity(r.hist, hue_hist(crop[yy:yy + th, xx:xx + tw], m))
    if r.hist is not None and col < MIN_COLOR:
        return None, col
    final = sc * (0.75 + 0.25 * col)
    if final < (ACCEPT_CAMERA if r.camera else ACCEPT_PHOTO) - slack:
        return None, col
    return final, col


def _refine(best, crop, full, remaining, rem_area):
    """Fine search around the best coarse placement: angle +-15 deg, size +-10 %."""
    from detect import rotate_rgba
    fin, sc, r, ang, s, *_ = best
    shrink = 1.0 if r.camera else min(1.0, 200 / max(r.image.shape[:2]))
    base_i = cv2.resize(r.image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    base_m = cv2.resize(r.mask, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_NEAREST)
    flip_variants = [(base_i, base_m), (base_i[:, ::-1].copy(), base_m[:, ::-1].copy())]
    for img0, msk0 in flip_variants:
        for da in (-15, -10, -5, 0, 5, 10, 15):
            img, msk = rotate_rgba(img0, msk0, ang + da)
            for ds in (0.9, 1.0, 1.1):
                res = _score_template(r, img, msk, s * ds / shrink, crop, full, remaining, rem_area)
                if not res or res[0] <= sc:
                    continue
                f2, _ = _final(r, res[0], crop, *res[1:6])
                if f2 is not None and f2 > fin:
                    fin, sc = f2, res[0]
                    best = (f2, res[0], r, ang + da, s * ds) + res[1:]
    return best
