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
LEVEL_STEP = 1.5           # resolution step between search levels
MIN_ITEM_PX = 16           # smallest item side in the search image
TINY_REF_AREA = 1500       # camera crops smaller than this (px) are 'tiny' (a padlock)
MIN_COLOR_CAMERA = 0.5     # camera crops have the true colours: stricter colour match
MIN_NCC = 0.6              # minimum appearance match for camera references
EDGE_GOOD = 0.6            # edge fit accepted on its own
EDGE_MIN = 0.3             # below: never (a template inside a bigger object)
EDGE_NCC = 0.8             # between: only with a very similar look
EDGE_BONUS = 0.1           # rank bonus: clean-edged items first, squeezed ones after neighbours
EDGE_RING = 0.12           # ring width (share of item size) checked outside the outline
AREA_BONUS = 0.1           # rank bonus for the share of the blob a placement explains
REFINE_TOP = 3             # references refined per step
SAME_PLACE_IOU = 0.4       # a placement overlapping an earlier one of the same item this much is a duplicate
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
    edge: float = 1.0                 # share of the outline's outside that is not unexplained change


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
    full0 = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
    full0[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = blob.mask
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
            scales = list(CAMERA_SCALES)
        else:
            scales = [np.sqrt(blob.area * q / ref_area) for q in PHOTO_AREA_RATIOS]
        cands.append((r, scales))                     # ref px -> scene px

    # search at reduced resolution: a big blob coarsely, but each reference at
    # a resolution where it is still at least MIN_ITEM_PX across (pyramid levels)
    k_blob = min(1.0, SEARCH_SIDE / max(bw, bh))

    def need(r):
        if not r.camera:
            return k_blob
        return min(1.0, max(k_blob, MIN_ITEM_PX / (min(r.image.shape[:2]) * CAMERA_SCALES[0])))

    ks = [k_blob] + [need(r) for r, _ in cands]
    levels = [max(ks)]
    while levels[-1] / LEVEL_STEP >= k_blob * 0.999:
        levels.append(levels[-1] / LEVEL_STEP)
    k0 = levels[0]                                     # master (finest) level

    def level_of(r):
        kr = need(r)
        return max(i for i, kl in enumerate(levels) if kl >= kr * 0.999)

    sc_crop = scene[cy0:cy1, cx0:cx1]
    crops, sizes = [], []
    for kl in levels:
        sz = (max(1, int(round(sc_crop.shape[1] * kl))), max(1, int(round(sc_crop.shape[0] * kl))))
        sizes.append(sz)
        crops.append(cv2.resize(sc_crop, sz, interpolation=cv2.INTER_AREA))
    full = (cv2.resize(full0, sizes[0], interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

    def at_level(mask, i):
        if i == 0:
            return mask
        return (cv2.resize(mask, sizes[i], interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)

    fulls = [at_level(full, i) for i in range(len(levels))]
    remaining = full.copy()
    cam_cands = [(r, sc, level_of(r)) for r, sc in cands if r.camera]
    photo_cands = [(r, sc, level_of(r)) for r, sc in cands if not r.camera]

    placements = []
    smallest = min([float((r.mask > 0).sum()) * (k0 * CAMERA_SCALES[0]) ** 2 for r, _, _ in cam_cands]
                   or [np.inf])   # smallest item that could still be in there (master px)
    dead = set()      # templates whose coverage test failed everywhere
    min_item = None   # smallest silhouette placed so far (master px)
    for _ in range(MAX_PER_BLOB):
        # thin slivers left at edges are not another object
        solid = cv2.morphologyEx(remaining, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if placements and solid.sum() < 0.35 * min(min_item, smallest):
            break
        rems = [at_level(remaining, i) for i in range(len(levels))]
        areas = [float(rm.sum()) for rm in rems]

        def rank(res, rems=rems, areas=areas):
            return _rank(res, rems[res[13]], areas[res[13]])

        best = None          # (final, raw score, ..., level) of the best *acceptable* placement
        for group in (cam_cands, photo_cands):
            if group is photo_cands and best is not None and best[0] >= GOOD_ENOUGH:
                break                                 # a camera reference already fits well
            jobs = [(r, img, msk, ang, shrink, s, li) for r, scales, li in group
                    for img, msk, ang, shrink in _orientations(r, cache) for s in scales
                    if (id(r), ang, id(img), s, li) not in dead]

            def run(job, rems=rems, areas=areas):
                r, img, msk, ang, shrink, s, li = job
                res = _score_template(r, img, msk, s * levels[li] / shrink, crops[li], fulls[li],
                                      rems[li], areas[li], slack=COARSE_SLACK)
                if res is DEAD:      # fits nowhere now, so never later either
                    dead.add((id(r), ang, id(img), s, li))
                    return None
                if res is None:
                    return None
                sc, xx, yy, tw, th, m, ncc_v, cov_v, edge_v = res
                final, _ = _final(r, sc, crops[li], xx, yy, tw, th, m, slack=COARSE_SLACK)
                if final is None:
                    return None
                return (final, sc, r, ang, s, xx, yy, tw, th, m, ncc_v, cov_v, edge_v, li)

            found = [res for res in _POOL.map(run, jobs) if res is not None]
            # refine the best few references; keep the best that truly passes
            top, seen = [], set()
            for res in sorted(found, key=lambda t: -rank(t)):
                if id(res[2]) not in seen:
                    seen.add(id(res[2]))
                    top.append(res)
                if len(top) == REFINE_TOP:
                    break
            for res in top:
                if best is not None and rank(res) <= rank(best) - COARSE_SLACK:
                    break
                li = res[13]
                ref_best = _refine(res, levels[li], crops[li], fulls[li], rems[li], areas[li])
                if ref_best is None:
                    continue                          # passes only the relaxed coarse test
                if best is None or rank(ref_best) > rank(best):
                    best = ref_best
        if best is None:
            break
        final, sc, r, ang, s, xx, yy, tw, th, m, ncc_v, cov_v, edge_v, li = best
        kl = levels[li]
        col = color_similarity(r.hist, hue_hist(crops[li][yy:yy + th, xx:xx + tw], m))
        # the placed silhouette on the master level
        f = k0 / kl
        mw, mh = max(1, int(round(tw * f))), max(1, int(round(th * f)))
        m0 = cv2.resize(m, (mw, mh), interpolation=cv2.INTER_NEAREST)
        mx, my = int(round(xx * f)), int(round(yy * f))
        placed = np.zeros_like(remaining)
        _paste(placed, m0 > 0, mx, my)
        dup = False
        for p in placements:
            if p.ref.item != r.item:
                continue
            prev = np.zeros_like(remaining)
            px, py, _, _ = p.window
            _paste(prev, p.mask > 0, px, py)
            inter = (placed * prev).sum()
            if inter / max(1.0, min(placed.sum(), prev.sum())) > SAME_PLACE_IOU:
                dup = True
        if dup:
            break
        center = (cx0 + (xx + tw / 2) / kl, cy0 + (yy + th / 2) / kl)
        poly = rotated_quad(r.image.shape, ang, s, center)
        placed = cv2.dilate(placed, np.ones((3, 3), np.uint8))
        remaining[placed > 0] = 0
        placements.append(Placement(r, poly, float(final), ncc_v, cov_v, col, m0,
                                    (cx0, cy0), (mx, my, mw, mh), edge_v))
        area = float((m0 > 0).sum())
        min_item = area if min_item is None else min(min_item, area)
    rem0 = cv2.resize(remaining, (full0.shape[1], full0.shape[0]), interpolation=cv2.INTER_NEAREST)
    rem0 = cv2.morphologyEx((rem0 > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    leftover = (rem0[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] > 0) & (blob.mask > 0)
    return placements, leftover.astype(np.uint8) * 255


def _paste(dst, mask, x, y):
    """dst[y:y+h, x:x+w] |= mask, clipped to dst."""
    h, w = mask.shape
    xa, ya = max(0, x), max(0, y)
    xb, yb = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if xb > xa and yb > ya:
        dst[ya:yb, xa:xb] = np.maximum(dst[ya:yb, xa:xb], mask[ya - y:yb - y, xa - x:xb - x])


DEAD = object()   # _score_template: this template can never fit in this blob


def _rank(res, remaining, rem_area):
    """Order of greedy placement: score, plus a bonus for explaining more of
    what is still unexplained (one big item before small ones that would
    only cover parts of it)."""
    xx, yy, tw, th, m = res[5:10]
    new = float((remaining[yy:yy + th, xx:xx + tw] * (m > 0)).sum())
    return res[0] + AREA_BONUS * new / max(1.0, rem_area) + EDGE_BONUS * res[12]


def _score_template(r, img, msk, f, crop, full, remaining, rem_area, slack=0.0):
    """Best placement of one resized template; None if it fits nowhere.
    slack lowers the appearance/edge minimums (coarse search: rough angles)."""
    tw, th = int(img.shape[1] * f), int(img.shape[0] * f)
    if min(tw, th) < 6 or tw >= crop.shape[1] or th >= crop.shape[0]:
        return DEAD
    m = cv2.resize(msk, (tw, th), interpolation=cv2.INTER_NEAREST)
    mf = (m > 0).astype(np.float32)
    m_area = mf.sum()
    if m_area < 25:
        return DEAD
    cover = cv2.matchTemplate(full, mf, cv2.TM_CCORR) / m_area
    new = cv2.matchTemplate(remaining, mf, cv2.TM_CCORR)
    strict = (cover >= MIN_COVER) & (new >= MIN_NEW * m_area)
    if r.camera:
        loose = (cover >= LOOSE_COVER) & (new >= LOOSE_COVER * m_area)
    else:
        loose = strict                      # phone photos: no appearance shortcut
    if not loose.any():
        return DEAD
    t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    # appearance (the slow part) only where coverage allows a placement at all
    ys, xs = np.nonzero(loose)
    py0, py1, px0, px1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ncc = np.full(loose.shape, -1.0, np.float32)
    part = cv2.matchTemplate(crop[py0:py1 + th - 1, px0:px1 + tw - 1], t, cv2.TM_CCOEFF_NORMED, mask=m)
    ncc[py0:py1, px0:px1] = np.nan_to_num(part, nan=-1, posinf=-1, neginf=-1)
    # normally most of the silhouette must be "changed"; an item whose colour is
    # close to the background is only partly changed, so a very strong
    # appearance match may stand in for the missing part
    shortcut = loose & (ncc >= STRONG_NCC) & ~strict
    ok = strict | shortcut
    explain = np.minimum(1.0, new / max(1.0, min(m_area, rem_area)))
    # edge fit: just outside the outline there should be background or items
    # already placed, not more unexplained change (a template dropped into the
    # middle of a bigger object fits "inside the change" but not at its edges)
    pad = max(1, int(round(EDGE_RING * max(tw, th))))
    big = cv2.copyMakeBorder(mf, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ring = cv2.dilate(big, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) - big
    rp = cv2.copyMakeBorder(remaining, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    edge = 1.0 - cv2.matchTemplate(rp, ring, cv2.TM_CCORR) / max(1.0, ring.sum())
    # clean edges, or fair edges plus a very similar look
    ok &= (edge >= EDGE_GOOD - slack) | ((edge >= EDGE_MIN - slack) & (ncc >= EDGE_NCC - slack))
    if r.camera:   # a camera crop of the item must also look like it
        ok &= ncc >= MIN_NCC - slack
    if not ok.any():
        return None
    cover_eff = np.where(shortcut, 0.9 * ncc, cover)   # appearance stands in for coverage
    score = 0.45 * np.clip(ncc, 0, 1) + 0.35 * cover_eff + 0.2 * explain
    score[~ok] = -1
    yy, xx = np.unravel_index(np.argmax(score), score.shape)
    return (float(score[yy, xx]), xx, yy, tw, th, m, float(ncc[yy, xx]), float(cover[yy, xx]),
            float(edge[yy, xx]))


def _final(r, sc, crop, xx, yy, tw, th, m, slack=0.0):
    """Colour-weighted score, or (None, col) if the placement is not acceptable."""
    from detect import color_similarity, hue_hist
    col = color_similarity(r.hist, hue_hist(crop[yy:yy + th, xx:xx + tw], m))
    strict = r.camera and (r.mask > 0).sum() >= TINY_REF_AREA   # tiny crops: colours unreliable
    if r.hist is not None and col < (MIN_COLOR_CAMERA if strict else MIN_COLOR):
        return None, col
    final = sc * (0.75 + 0.25 * col)
    if final < (ACCEPT_CAMERA if r.camera else ACCEPT_PHOTO) - slack:
        return None, col
    return final, col


def _refine(best, k, crop, full, remaining, rem_area):
    """Fine search around a coarse placement: angle +-15 deg, size +-10 %.
    Uses the strict tests; None if no nearby placement passes them.
    s in the tuple is ref px -> scene px; k is the search level's scale."""
    from detect import rotate_rgba
    _, _, r, ang, s, *_ = best
    li = best[13]
    shrink = 1.0 if r.camera else min(1.0, 200 / max(r.image.shape[:2]))
    base_i = cv2.resize(r.image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    base_m = cv2.resize(r.mask, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_NEAREST)
    flip_variants = [(base_i, base_m), (base_i[:, ::-1].copy(), base_m[:, ::-1].copy())]
    out = None
    for img0, msk0 in flip_variants:
        for da in (-15, -10, -5, 0, 5, 10, 15):
            img, msk = rotate_rgba(img0, msk0, ang + da)
            for ds in (0.9, 1.0, 1.1):
                res = _score_template(r, img, msk, s * ds * k / shrink, crop, full, remaining,
                                      rem_area)
                if res is None or res is DEAD:
                    continue
                f2, _ = _final(r, res[0], crop, *res[1:6])
                if f2 is not None and (out is None or f2 > out[0]):
                    out = (f2, res[0], r, ang + da, s * ds) + res[1:] + (li,)
    return out
