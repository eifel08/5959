"""Phase 1 PoC: detect and locate escape-room items in a single image.

Approach (no training, works from a handful of isolated reference images):

1. Each reference image (ideally background-removed PNG with alpha) is turned
   into SIFT keypoints/descriptors, restricted to the object's mask.
2. Scene keypoints are matched *scene -> reference* with Lowe's ratio test.
   Matching in this direction matters: with identical items in the room, a
   reference keypoint has several equally good scene matches, so a
   reference -> scene ratio test would throw the true matches away.
3. Instances are pulled out one at a time with RANSAC homography; the inlier
   scene keypoints of each found instance are consumed so the next RANSAC
   round can only find a *different* physical copy. That is what separates
   identical items that sit side by side or partially overlap.
4. Candidates from all references are merged greedily (best first). A
   candidate is rejected as a duplicate of an accepted one if it shares
   scene keypoints with it, has nearly the same projected corners, or (for a
   different view of the same item) mostly the same box. Keypoint sharing
   between *different* items is reported as an ambiguity.
5. If an expected count is given, only the best N are kept; shortfalls,
   surpluses, weak matches and ambiguities become requests for extra angles
   or clarification.
6. Low-texture references (few keypoints) fall back to masked multi-scale
   template matching, flagged as low confidence.
7. Optional whole-room state images (e.g. "boxes_closed", "boxes_open") are
   aligned to the current image and ranked by pixel difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- parameters

MAX_SCENE_SIDE = 2000      # downscale big screenshots for speed
RATIO = 0.75               # Lowe ratio test
RANSAC_THRESH = 6.0        # px, in scene coordinates
MIN_INLIERS = 12           # minimum inliers for a feature-based instance
STRONG_INLIERS = 30        # below this an instance is flagged as weak
LOW_TEXTURE_KP = 40        # refs with fewer keypoints use template fallback
MAX_INSTANCES_PER_REF = 20
TEMPLATE_THRESH = 0.80
KP_OVERLAP_DUP = 0.25      # fraction of shared scene keypoints => same object
SAME_ITEM_IOU_DUP = 0.70   # different views of the same item, box IoU
CORNER_DUP = 0.15          # mean corner distance / ref diagonal => same object


# ---------------------------------------------------------------- data types

@dataclass
class Reference:
    item: str
    path: str
    image: np.ndarray
    mask: np.ndarray
    kps: list
    desc: np.ndarray | None

    @property
    def corners(self) -> np.ndarray:
        h, w = self.image.shape[:2]
        return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


@dataclass
class Candidate:
    item: str
    ref_path: str
    method: str                     # "features" | "template"
    polygon: np.ndarray             # 4x2, scene coords (working scale)
    score: float                    # inliers (features) or ncc*100 (template)
    inlier_ids: set = field(default_factory=set)
    confidence: float = 0.0

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x0, y0 = self.polygon.min(axis=0)
        x1, y1 = self.polygon.max(axis=0)
        return int(x0), int(y0), int(x1), int(y1)


# ---------------------------------------------------------------- utilities

def _sift():
    return cv2.SIFT_create()


def load_image(path: str, unchanged: bool = False) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


def object_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR image, uint8 mask). Uses alpha if present, otherwise
    treats pixels close to the border colour as background."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        mask = (img[:, :, 3] > 10).astype(np.uint8) * 255
        bgr = img[:, :, :3].copy()
        bgr[mask == 0] = 0
        return bgr, mask
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
    mask = (dist > 25).astype(np.uint8) * 255
    if mask.mean() < 1:  # nothing found: use whole image
        mask[:] = 255
    return img, mask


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
    # aspect ratio should not change wildly (allow perspective)
    asp_ref = rw / rh
    asp = (sides[0] + sides[2]) / (sides[1] + sides[3])
    if not (asp_ref / 4 < asp < asp_ref * 4):
        return False
    # opposite sides should be roughly similar (limits extreme perspective)
    if max(sides[0], sides[2]) > 4 * min(sides[0], sides[2]):
        return False
    if max(sides[1], sides[3]) > 4 * min(sides[1], sides[3]):
        return False
    return True


# ---------------------------------------------------------------- detector

class Detector:
    def __init__(self):
        self.sift = _sift()
        self.refs: list[Reference] = []
        self.expected: dict[str, int] = {}
        self.states: dict[str, str] = {}

    # ---- setup
    def add_reference(self, item: str, path: str):
        raw = load_image(path, unchanged=True)
        bgr, mask = object_mask(raw)
        # small references give few keypoints: upscale them
        if max(bgr.shape[:2]) < 300:
            f = 300 / max(bgr.shape[:2])
            bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.sift.detectAndCompute(gray, cv2.erode(mask, np.ones((3, 3), np.uint8)))
        self.refs.append(Reference(item, str(path), bgr, mask, list(kps), desc))

    def set_expected(self, item: str, count: int):
        self.expected[item] = count

    def add_state(self, label: str, path: str):
        self.states[label] = str(path)

    @classmethod
    def from_config(cls, cfg_path: str) -> "Detector":
        cfg_path = Path(cfg_path)
        cfg = json.loads(cfg_path.read_text())
        base = cfg_path.parent
        det = cls()
        for it in cfg.get("items", []):
            refs = it["refs"] if isinstance(it["refs"], list) else [it["refs"]]
            for r in refs:
                det.add_reference(it["name"], str(base / r))
            if it.get("count") is not None:
                det.set_expected(it["name"], int(it["count"]))
        for label, p in cfg.get("states", {}).items():
            det.add_state(label, str(base / p))
        return det

    # ---- reference sanity checks (before looking at the room)
    def reference_requests(self) -> list[dict]:
        reqs = []
        for r in self.refs:
            if len(r.kps) < LOW_TEXTURE_KP:
                reqs.append({
                    "type": "extra_angles",
                    "item": r.item,
                    "reason": f"reference {Path(r.path).name} has little texture "
                              f"({len(r.kps)} keypoints); using template fallback "
                              f"(not rotation-invariant). More angles / closer, "
                              f"sharper photos would help.",
                })
        # different items whose references look alike
        bf = cv2.BFMatcher(cv2.NORM_L2)
        seen = set()
        for a in self.refs:
            for b in self.refs:
                if a.item >= b.item or (a.item, b.item) in seen:
                    continue
                if a.desc is None or b.desc is None or len(a.kps) < 8 or len(b.kps) < 8:
                    continue
                m = [p[0] for p in bf.knnMatch(a.desc, b.desc, k=2)
                     if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
                if len(m) < MIN_INLIERS:
                    continue
                src = np.float32([a.kps[x.queryIdx].pt for x in m])
                dst = np.float32([b.kps[x.trainIdx].pt for x in m])
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                n = int(inl.sum()) if inl is not None else 0
                if n >= MIN_INLIERS:
                    seen.add((a.item, b.item))
                    reqs.append({
                        "type": "extra_angles",
                        "items": [a.item, b.item],
                        "reason": f"references of '{a.item}' and '{b.item}' look alike "
                                  f"({n} shared geometric matches). Please provide angles "
                                  f"showing what distinguishes them.",
                    })
        return reqs

    # ---- feature-based instances for one reference
    def _feature_candidates(self, ref, s_kps, s_desc, s_pts, scene_shape, bf):
        if ref.desc is None or s_desc is None or len(ref.kps) < 4:
            return []
        pairs = bf.knnMatch(s_desc, ref.desc, k=2)   # scene -> reference
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
        if len(good) < MIN_INLIERS:
            return []
        scene_ids = np.array([m.queryIdx for m in good])
        ref_pts = np.float32([ref.kps[m.trainIdx].pt for m in good])
        sc_pts = s_pts[scene_ids]
        alive = np.ones(len(good), bool)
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
            # one scene keypoint may only vote once; count distinct scene points
            ids = set(scene_ids[used].tolist())
            if len(ids) < MIN_INLIERS:
                continue
            quad = cv2.perspectiveTransform(ref.corners, H).reshape(4, 2)
            if not plausible_quad(quad, ref, scene_shape):
                continue
            # inliers must cover a reasonable part of the reference (not one tiny patch)
            spread = ref_pts[used]
            rh, rw = ref.image.shape[:2]
            if (np.ptp(spread[:, 0]) < 0.15 * rw) and (np.ptp(spread[:, 1]) < 0.15 * rh):
                continue
            n = len(ids)
            out.append(Candidate(ref.item, ref.path, "features", quad, float(n), ids,
                                 confidence=float(1 - np.exp(-n / 25))))
        return out

    # ---- template fallback for low-texture references
    def _template_candidates(self, ref, scene_bgr):
        sh, sw = scene_bgr.shape[:2]
        f = min(1.0, 1000 / max(sh, sw))
        scene = cv2.resize(scene_bgr, None, fx=f, fy=f) if f < 1 else scene_bgr
        rh, rw = ref.image.shape[:2]
        out = []
        for frac in np.geomspace(0.04, 0.5, 14):           # template width / scene width
            s = frac * scene.shape[1] / rw
            tw, th = int(rw * s), int(rh * s)
            if tw < 12 or th < 12 or tw >= scene.shape[1] or th >= scene.shape[0]:
                continue
            t = cv2.resize(ref.image, (tw, th), interpolation=cv2.INTER_AREA)
            m = cv2.resize(ref.mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            res = cv2.matchTemplate(scene, t, cv2.TM_CCOEFF_NORMED, mask=m)
            res = np.nan_to_num(res, nan=0, posinf=0, neginf=0)
            ys, xs = np.where(res >= TEMPLATE_THRESH)
            for y, x in zip(ys, xs):
                quad = np.float32([[x, y], [x + tw, y], [x + tw, y + th], [x, y + th]]) / f
                out.append(Candidate(ref.item, ref.path, "template", quad,
                                     float(res[y, x]) * 100, confidence=float(res[y, x]) * 0.6))
        # per-template NMS (keeps partially overlapping copies, IoU < 0.4)
        out.sort(key=lambda c: -c.score)
        kept = []
        for c in out:
            if all(iou(c.bbox, k.bbox) < 0.4 for k in kept):
                kept.append(c)
            if len(kept) >= MAX_INSTANCES_PER_REF:
                break
        return kept

    # ---- state comparison
    def compare_states(self, scene_bgr, s_kps, s_desc) -> dict | None:
        if not self.states:
            return None
        bf = cv2.BFMatcher(cv2.NORM_L2)
        small = 400
        g_scene = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
        results = []
        for label, path in self.states.items():
            img = load_image(path)
            f = min(1.0, MAX_SCENE_SIDE / max(img.shape[:2]))
            img = cv2.resize(img, None, fx=f, fy=f) if f < 1 else img
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kps, desc = self.sift.detectAndCompute(g, None)
            warped = None
            if desc is not None and s_desc is not None:
                m = [p[0] for p in bf.knnMatch(desc, s_desc, k=2)
                     if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
                if len(m) >= 20:
                    src = np.float32([kps[x.queryIdx].pt for x in m])
                    dst = np.float32([s_kps[x.trainIdx].pt for x in m])
                    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                    if H is not None:
                        warped = cv2.warpPerspective(g, H, g_scene.shape[::-1])
                        valid = cv2.warpPerspective(np.full_like(g, 255), H, g_scene.shape[::-1])
            if warped is None:
                warped = cv2.resize(g, g_scene.shape[::-1])
                valid = np.full_like(g_scene, 255)
            k = small / max(g_scene.shape)
            a = cv2.GaussianBlur(cv2.resize(g_scene, None, fx=k, fy=k), (5, 5), 0).astype(np.float32)
            b = cv2.GaussianBlur(cv2.resize(warped, None, fx=k, fy=k), (5, 5), 0).astype(np.float32)
            v = cv2.resize(valid, None, fx=k, fy=k) > 128
            diff = float(np.abs(a - b)[v].mean()) if v.any() else 255.0
            results.append({"state": label, "mean_abs_diff": round(diff, 2)})
        results.sort(key=lambda r: r["mean_abs_diff"])
        out = {"ranking": results, "best": results[0]["state"]}
        if len(results) > 1:
            d0, d1 = results[0]["mean_abs_diff"], results[1]["mean_abs_diff"]
            out["margin"] = round(d1 - d0, 2)
            out["ambiguous"] = (d1 - d0) < max(2.0, 0.15 * d1)
        return out

    # ---- main entry
    def detect(self, scene_bgr: np.ndarray) -> dict:
        H0, W0 = scene_bgr.shape[:2]
        f = min(1.0, MAX_SCENE_SIDE / max(H0, W0))
        scene = cv2.resize(scene_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else scene_bgr
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        s_kps, s_desc = self.sift.detectAndCompute(gray, None)
        s_pts = np.float32([k.pt for k in s_kps]) if s_kps else np.zeros((0, 2), np.float32)
        bf = cv2.BFMatcher(cv2.NORM_L2)

        cands: list[Candidate] = []
        for ref in self.refs:
            if len(ref.kps) >= LOW_TEXTURE_KP:
                cands += self._feature_candidates(ref, s_kps, s_desc, s_pts, scene.shape, bf)
            else:
                cands += self._template_candidates(ref, scene)

        # ---- greedy global merge: best candidates first
        cands.sort(key=lambda c: (c.method != "features", -c.score))
        accepted: list[Candidate] = []
        requests: list[dict] = []
        ambiguities = set()
        for c in cands:
            dup = False
            for a in accepted:
                shared = len(c.inlier_ids & a.inlier_ids)
                kp_conflict = shared > KP_OVERLAP_DUP * max(1, min(len(c.inlier_ids), len(a.inlier_ids)))
                if c.item == a.item:
                    if kp_conflict:
                        dup = True
                    elif c.ref_path == a.ref_path and c.method == "features":
                        diag = np.linalg.norm(a.polygon[0] - a.polygon[2])
                        if np.linalg.norm(c.polygon - a.polygon, axis=1).mean() < CORNER_DUP * diag:
                            dup = True
                    elif iou(c.bbox, a.bbox) > SAME_ITEM_IOU_DUP:
                        dup = True
                    elif c.method == "template" and iou(c.bbox, a.bbox) > 0.4:
                        dup = True
                else:
                    if kp_conflict or (c.method == "template" and iou(c.bbox, a.bbox) > 0.5):
                        dup = True
                        ambiguities.add(tuple(sorted((c.item, a.item))))
                if dup:
                    break
            if not dup:
                accepted.append(c)

        for a, b in sorted(ambiguities):
            requests.append({"type": "extra_angles", "items": [a, b],
                             "reason": f"the same region matched both '{a}' and '{b}'. "
                                       f"Please provide angles that distinguish them."})

        # ---- enforce expected counts
        by_item: dict[str, list[Candidate]] = {}
        for c in accepted:
            by_item.setdefault(c.item, []).append(c)
        items_out = []
        summary = {}
        all_items = sorted({r.item for r in self.refs})
        for item in all_items:
            lst = sorted(by_item.get(item, []), key=lambda c: -c.confidence)
            exp = self.expected.get(item)
            dropped = []
            if exp is not None and len(lst) > exp:
                dropped, lst = lst[exp:], lst[:exp]
                requests.append({"type": "clarification", "item": item,
                                 "reason": f"found {len(lst) + len(dropped)} candidates but "
                                           f"{exp} expected; kept the {exp} strongest. Is the "
                                           f"count right, or is a similar-looking object present?",
                                 "dropped_bboxes": [self._scale_bbox(d.bbox, f) for d in dropped]})
            if exp is not None and len(lst) < exp:
                requests.append({"type": "extra_angles", "item": item,
                                 "reason": f"found {len(lst)} of {exp} expected. Missing copies "
                                           f"may be occluded, out of frame, or seen from an "
                                           f"angle not in the references. Another room angle or "
                                           f"reference angle would help."})
            summary[item] = {"found": len(lst), "expected": exp}
            # stable instance numbering: left-to-right, top-to-bottom
            lst.sort(key=lambda c: (c.bbox[0], c.bbox[1]))
            for i, c in enumerate(lst, 1):
                weak = (c.method == "features" and c.score < STRONG_INLIERS) or c.method == "template"
                rec = {
                    "item": item,
                    "instance": i,
                    "method": c.method,
                    "confidence": round(c.confidence, 3),
                    "bbox_xyxy": self._scale_bbox(c.bbox, f),
                    "polygon": (c.polygon / f).round(1).tolist(),
                    "center": [round(float(c.polygon[:, 0].mean() / f), 1),
                               round(float(c.polygon[:, 1].mean() / f), 1)],
                    "matched_reference": Path(c.ref_path).name,
                    "support": int(c.score) if c.method == "features" else round(c.score / 100, 3),
                }
                if weak:
                    rec["note"] = "low confidence"
                    requests.append({"type": "extra_angles", "item": item, "instance": i,
                                     "reason": f"{item} #{i} is a weak match "
                                               f"({rec['method']}, support {rec['support']}). "
                                               f"A clearer/closer view would confirm it."})
                items_out.append(rec)

        result = {
            "image_size": [W0, H0],
            "detections": items_out,
            "summary": summary,
            "requests": self.reference_requests() + requests,
        }
        states = self.compare_states(scene, s_kps, s_desc)
        if states is not None:
            result["room_state"] = states
            if states.get("ambiguous"):
                result["requests"].append({
                    "type": "clarification",
                    "reason": f"room state is unclear between '{states['ranking'][0]['state']}' "
                              f"and '{states['ranking'][1]['state']}'.",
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
    for d in result["detections"]:
        col = palette[items.index(d["item"]) % len(palette)]
        poly = np.int32(np.round(d["polygon"]))
        cv2.polylines(out, [poly], True, col, t)
        x0, y0 = d["bbox_xyxy"][:2]
        label = f'{d["item"]} #{d["instance"]} ({d["confidence"]:.2f})'
        cv2.putText(out, label, (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * t, (0, 0, 0), t + 2, cv2.LINE_AA)
        cv2.putText(out, label, (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * t, col, t, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- capture

def grab_screen(monitor: int = 1) -> np.ndarray:
    try:
        import mss  # optional dependency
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 1: detect escape-room items in one image.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="path to the current room image / screenshot")
    src.add_argument("--screen", action="store_true", help="grab the current screen (needs mss)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--config", help="room JSON config (items, refs, counts, states)")
    ap.add_argument("--ref", action="append", type=_kv, default=[],
                    metavar="ITEM=PATH", help="reference image for an item (repeatable)")
    ap.add_argument("--count", action="append", type=_kv, default=[],
                    metavar="ITEM=N", help="expected number of identical copies")
    ap.add_argument("--state", action="append", type=_kv, default=[],
                    metavar="LABEL=PATH", help="whole-room state image (repeatable)")
    ap.add_argument("--out", default="out", help="output directory")
    args = ap.parse_args(argv)

    det = Detector.from_config(args.config) if args.config else Detector()
    for item, p in args.ref:
        det.add_reference(item, p)
    for item, n in args.count:
        det.set_expected(item, int(n))
    for label, p in args.state:
        det.add_state(label, p)
    if not det.refs:
        ap.error("give at least one --ref or a --config with items")

    scene = grab_screen(args.monitor) if args.screen else load_image(args.image)
    result = det.detect(scene)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "annotated.png"), draw(scene, result))
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nwrote {out / 'result.json'} and {out / 'annotated.png'}", file=sys.stderr)
    return result


if __name__ == "__main__":
    main()
