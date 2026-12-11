"""Synthetic interaction crops for stage 1 (built once, cached on disk).

A real training crop gets one or two real donor cells composited next to / over one of its cells (the anchor):
  touching       one donor touching the anchor (no overlap)
  overlapping    one donor overlapping the anchor (8-35 % of the smaller cell)
  multi_overlap  two donors overlapping the anchor
  end_to_end     one donor turned parallel to the anchor (+-12 deg) and slid along its axis until the poles touch; kept
                 only if the junction narrowing matches a depth drawn from the real end-to-end pairs (+-0.06)
Compositing is additive in raw space (raw / 255): donor residual = (donor patch - its local background) x a soft
cell + halo support, so at an overlap both cells stay visible. The composited crop is then preprocessed exactly as a
real crop (PlaneMaps.composite) and stored 16-bit encoded. Crops touching an ignore region and donors from it are
redrawn. The four relations are balanced.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter, rotate as ndi_rotate

from .common import (CROP, JunctionDepths, PlaneMaps, TrainPlane, encode, junction_narrowing, pack_masks,
                     principal_axis, rasterize_in_crop)

RELATIONS = ("touching", "overlapping", "multi_overlap", "end_to_end")


def masks_interact(a, b):
    """(overlap, touch) of two boolean masks"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if np.any(a & b):
        return True, False
    return False, bool(np.any(binary_dilation(a, iterations=1) & b))


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def overlap_pairs(masks: Sequence[np.ndarray]):
    """index pairs (i < j) of masks that overlap"""
    bools = [np.asarray(m) > 0.5 for m in masks]
    boxes = [_bbox(m) for m in bools]
    out = []
    for i in range(len(bools)):
        for j in range(i + 1, len(bools)):
            bi, bj = boxes[i], boxes[j]
            if bi is None or bj is None:
                continue
            x0, y0, x1, y1 = max(bi[0], bj[0]), max(bi[1], bj[1]), min(bi[2], bj[2]), min(bi[3], bj[3])
            if x0 < x1 and y0 < y1 and np.any(bools[i][y0:y1, x0:x1] & bools[j][y0:y1, x0:x1]):
                out.append((i, j))
    return out


def _rot(a, deg, order):
    return ndi_rotate(a, deg, reshape=True, order=order, mode="constant", cval=0, prefilter=False)


class PairCacheBuilder:
    def __init__(self, planes: List[TrainPlane], maps: PlaneMaps, ignore, depths: JunctionDepths, cache_root, *,
                 samples=3000, seed=20260926, max_instances=32, halo=8, overlap_range=(0.08, 0.35), attempts=180,
                 donor_patch_max=144):
        self.planes, self.maps, self.ignore, self.depths = planes, maps, ignore, depths
        self.n, self.seed, self.max_instances, self.halo = int(samples), int(seed), int(max_instances), int(halo)
        self.ov_lo, self.ov_hi = map(float, overlap_range)
        self.attempts, self.donor_max = int(attempts), int(donor_patch_max)
        self.donors = [(pi, ci) for pi, p in enumerate(planes) for ci in range(len(p.cells))]
        spec = {"version": "cellsweep-pairs-1", "planes": [[p.stack, p.z, len(p.cells)] for p in planes],
                "stats": maps.stats, "samples": self.n, "seed": self.seed, "max_instances": self.max_instances,
                "halo": self.halo, "overlap_range": [self.ov_lo, self.ov_hi], "attempts": self.attempts,
                "donor_patch_max": self.donor_max, "relations": list(RELATIONS)}
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
        self.dir = Path(cache_root) / f"pairs_{key}"
        self.spec = spec

    # -------------------------------------------------------------------------------------------------- base / donor
    def _base_crop(self, rng):
        for _ in range(200):
            b = self._base_crop_any(rng)
            if b is None:
                return None
            x0, y0 = b["xy"]
            if not self.ignore.crop_overlaps(b["stack"], b["z"], x0, y0, x0 + CROP, y0 + CROP):
                return b
        return None

    def _base_crop_any(self, rng):
        for _ in range(120):
            pi = int(rng.integers(0, len(self.planes)))
            p = self.planes[pi]
            if not p.cells:
                continue
            ai = int(rng.integers(0, len(p.cells)))
            cx, cy = p.cells[ai].center
            j = 0.08 * CROP
            x0 = max(0, min(int(round(cx - CROP / 2 + rng.uniform(-j, j))), self.maps.raw(p.stack, p.z).shape[1] - CROP))
            y0 = max(0, min(int(round(cy - CROP / 2 + rng.uniform(-j, j))), self.maps.raw(p.stack, p.z).shape[0] - CROP))
            image = self.maps.raw01(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP)
            owned, centers, dense = [], [], []
            a_owned = a_dense = None
            for ci, c in enumerate(p.cells):
                m = rasterize_in_crop(c.points, x0, y0, CROP)
                if not m.any():
                    continue
                dense.append(m)
                if ci == ai:
                    a_dense = len(dense) - 1
                gx, gy = c.center
                if x0 <= gx < x0 + CROP and y0 <= gy < y0 + CROP:
                    owned.append(m)
                    centers.append((gx - x0, gy - y0))
                    if ci == ai:
                        a_owned = len(owned) - 1
            if a_owned is None or a_dense is None or len(owned) > self.max_instances - 2:
                continue
            anchor = dense[a_dense]
            if any(any(masks_interact(anchor, o)) for k, o in enumerate(dense) if k != a_dense):
                continue
            return {"image": image, "owned": owned, "centers": centers, "dense": dense, "anchor_idx": a_owned,
                    "anchor": anchor, "anchor_center": centers[a_owned], "stack": p.stack, "z": p.z, "xy": (x0, y0)}
        return None

    def _donor(self, rng, forbidden=()):
        forbidden = set(forbidden)
        for _ in range(200):
            d = self._donor_any(rng, forbidden)
            if d is None:
                return None
            pi, ci = d["source"]
            p, pts = self.planes[pi], self.planes[pi].cells[ci].points
            if not self.ignore.crop_overlaps(p.stack, p.z, int(pts[:, 0].min()), int(pts[:, 1].min()),
                                             int(pts[:, 0].max()) + 1, int(pts[:, 1].max()) + 1):
                return d
            forbidden.add(d["source"])
        return None

    def _donor_any(self, rng, forbidden):
        """a real cell with a clean halo, as (residual, mask) rotated by a random angle"""
        for _ in range(160):
            cand = self.donors[int(rng.integers(0, len(self.donors)))]
            if cand in forbidden:
                continue
            pi, ci = cand
            p = self.planes[pi]
            cell = p.cells[ci]
            pts = cell.points
            side = int(math.ceil(max(pts[:, 0].max() - pts[:, 0].min() + 1, pts[:, 1].max() - pts[:, 1].min() + 1)
                                 + 2 * (self.halo + 8)))
            side = max(side, 48)
            if side > self.donor_max:
                continue
            H, W = self.maps.raw(p.stack, p.z).shape
            cx, cy = map(float, cell.center)
            x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
            if x0 < 0 or y0 < 0 or x0 + side > W or y0 + side > H:
                continue
            mask = rasterize_in_crop(pts, x0, y0, side)
            if mask.sum() < 12:
                continue
            halo = binary_dilation(mask, iterations=self.halo + 2)
            dirty = False
            for k, o in enumerate(p.cells):
                if k == ci:
                    continue
                op = o.points
                if op[:, 0].max() < x0 or op[:, 1].max() < y0 or op[:, 0].min() >= x0 + side or op[:, 1].min() >= y0 + side:
                    continue
                if np.any(halo & rasterize_in_crop(op, x0, y0, side)):
                    dirty = True
                    break
            if dirty:
                continue
            patch = self.maps.raw01(p.stack, p.z, x0, y0, x0 + side, y0 + side)
            support = binary_dilation(mask, iterations=self.halo)
            ring = ~binary_dilation(mask, iterations=self.halo + 5)
            if int(ring.sum()) < max(32, side):
                ring = ~support
            bg = float(np.median(patch[ring])) if np.any(ring) else float(np.median(patch))
            alpha = gaussian_filter(support.astype(np.float32), sigma=1.5)
            if alpha.max() > 0:
                alpha /= float(alpha.max())
            residual = (patch - bg) * np.maximum(alpha, mask.astype(np.float32))
            angle = float(rng.uniform(0.0, 180.0))
            res_r = _rot(residual, angle, 1).astype(np.float32)
            mask_r = _rot(mask.astype(np.uint8), angle, 0) > 0
            cmap = np.zeros_like(mask, np.uint8)
            ccx, ccy = int(round(cx - x0)), int(round(cy - y0))
            if 0 <= ccx < side and 0 <= ccy < side:
                cmap[ccy, ccx] = 1
            c_r = _rot(cmap, angle, 0) > 0
            bb = _bbox(_rot(support.astype(np.uint8), angle, 0) > 0)
            if bb is None:
                continue
            bx0, by0 = max(0, bb[0] - 2), max(0, bb[1] - 2)
            bx1, by1 = min(mask_r.shape[1], bb[2] + 2), min(mask_r.shape[0], bb[3] + 2)
            res_r, mask_r = np.ascontiguousarray(res_r[by0:by1, bx0:bx1]), np.ascontiguousarray(mask_r[by0:by1, bx0:bx1])
            ys, xs = np.nonzero(c_r[by0:by1, bx0:bx1])
            dc = (float(xs.mean()), float(ys.mean())) if len(xs) else ((mask_r.shape[1] - 1) / 2, (mask_r.shape[0] - 1) / 2)
            if not mask_r.any():
                continue
            return {"residual": res_r, "mask": mask_r, "center_local": dc, "source": cand, "angle": angle}
        return None

    # -------------------------------------------------------------------------------------------------- placement
    def _canvas(self, donor, cx, cy):
        ph, pw = donor["mask"].shape
        dcx, dcy = donor["center_local"]
        x0, y0 = int(round(cx - dcx)), int(round(cy - dcy))
        if x0 < 2 or y0 < 2 or x0 + pw > CROP - 2 or y0 + ph > CROP - 2:
            return None
        m = np.zeros((CROP, CROP), bool)
        m[y0:y0 + ph, x0:x0 + pw] = donor["mask"]
        return m, (x0, y0)

    @staticmethod
    def _scale(mask):
        bb = _bbox(mask)
        return 20.0 if bb is None else max(bb[2] - bb[0], bb[3] - bb[1], 8)

    @staticmethod
    def _free(cand, others):
        return all(not any(masks_interact(cand, np.asarray(m) > 0.5)) for m in others)

    def _place_overlap(self, rng, anchor, ac, donor, forbidden, lo=None, hi=None):
        lo = self.ov_lo if lo is None else lo
        hi = self.ov_hi if hi is None else hi
        rng.uniform(lo, hi)                                 # (drawn and unused: keeps the random stream; the first fit is used)
        scale = 0.5 * (self._scale(anchor) + self._scale(donor["mask"]))
        aa, ad = float(anchor.sum()), float(donor["mask"].sum())
        for _ in range(self.attempts):
            th = float(rng.uniform(0, 2 * math.pi))
            dist = float(rng.uniform(0.20 * scale, 1.15 * scale))
            cx, cy = ac[0] + math.cos(th) * dist, ac[1] + math.sin(th) * dist
            made = self._canvas(donor, cx, cy)
            if made is None:
                continue
            cand, origin = made
            inter = float(np.count_nonzero(anchor & cand))
            if inter <= 0 or inter / max(aa, 1.0) >= 0.60 or inter / max(ad, 1.0) >= 0.60:
                continue
            if not self._free(cand, forbidden):
                continue
            if lo <= inter / max(1.0, min(aa, ad)) <= hi:
                return cand, origin, (cx, cy)
        return None

    def _place_touch(self, rng, anchor, ac, donor, forbidden):
        for _ in range(max(20, self.attempts // 4)):
            placed = self._place_overlap(rng, anchor, ac, donor, forbidden, 0.03, 0.14)
            if placed is None:
                continue
            _, _, (cx, cy) = placed
            vx, vy = cx - ac[0], cy - ac[1]
            nrm = math.hypot(vx, vy)
            if nrm < 1e-6:
                continue
            ux, uy = vx / nrm, vy / nrm
            for step in range(1, int(self._scale(donor["mask"])) + 12):
                made = self._canvas(donor, cx + ux * step, cy + uy * step)
                if made is None:
                    break
                cand, origin = made
                if np.any(anchor & cand) or not self._free(cand, forbidden):
                    continue
                if np.any(binary_dilation(anchor, iterations=1) & cand):
                    return cand, origin, (cx + ux * step, cy + uy * step)
                if step > 3 and not np.any(binary_dilation(anchor, iterations=2) & cand):
                    break
        return None

    def _turn(self, donor, deg):
        m = _rot(donor["mask"].astype(np.uint8), deg, 0) > 0
        if not m.any():
            return None
        ys, xs = np.nonzero(m)
        return {**donor, "residual": np.ascontiguousarray(_rot(donor["residual"], deg, 1).astype(np.float32)),
                "mask": np.ascontiguousarray(m), "center_local": (float(xs.mean()), float(ys.mean()))}

    def _place_e2e(self, rng, anchor, donor, forbidden, target):
        ca, ua, La = principal_axis(anchor)
        _, ud, Ld = principal_axis(donor["mask"])
        ang_a, ang_d = math.degrees(math.atan2(ua[1], ua[0])), math.degrees(math.atan2(ud[1], ud[0]))
        for _ in range(12):
            d = self._turn(donor, -(ang_a - ang_d + rng.uniform(-12, 12)))      # ndimage rotates counter-clockwise
            if d is None:
                continue
            if abs(principal_axis(d["mask"])[1] @ ua) < math.cos(math.radians(14)):
                d = self._turn(donor, ang_a - ang_d + rng.uniform(-12, 12))
                if d is None or abs(principal_axis(d["mask"])[1] @ ua) < math.cos(math.radians(14)):
                    continue
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            start = ca + sgn * ua * (0.5 * La + 0.5 * Ld + 6) + np.array([-ua[1], ua[0]]) * rng.uniform(-1.5, 1.5)
            for step in range(0, int(Ld) + 12):
                c = start - sgn * ua * step
                made = self._canvas(d, c[0], c[1])
                if made is None:
                    break
                cand, origin = made
                if np.any(anchor & cand):
                    break
                if np.any(binary_dilation(anchor, iterations=1) & cand):
                    if not self._free(cand, forbidden):
                        break
                    nar = junction_narrowing(anchor, cand, ua)
                    if np.isfinite(nar) and abs(nar - target) <= JunctionDepths.TOL:
                        return cand, origin, (float(c[0]), float(c[1])), d
                    break
        return None

    @staticmethod
    def _relation_ok(owned, ai, relation):
        n_ov = n_touch = 0
        for j, m in enumerate(owned):
            if j != ai:
                ov, t = masks_interact(owned[ai], m)
                n_ov, n_touch = n_ov + int(ov), n_touch + int(t)
        if relation == "touching":
            return n_ov == 0 and n_touch == 1
        if relation == "overlapping":
            return n_ov == 1 and n_touch == 0
        return n_ov + n_touch >= 2

    def _make(self, rng, relation):
        for _ in range(100):
            b = self._base_crop(rng)
            if b is None:
                continue
            image = b["image"].copy()
            owned, dense, centers = list(b["owned"]), list(b["dense"]), list(b["centers"])
            ai, anchor = b["anchor_idx"], b["anchor"]
            others = [m for m in dense if not np.array_equal(m, anchor)]
            placed_all, used, ok = [], set(), True
            if relation == "end_to_end":
                donor = self._donor(rng)
                if donor is None:
                    continue
                r = self._place_e2e(rng, anchor, donor, others, self.depths.sample(rng))
                if r is None:
                    continue
                cand, origin, ctr, d = r
                placed_all.append((cand, origin, ctr, d))
            else:
                for _k in range(2 if relation == "multi_overlap" else 1):
                    donor = self._donor(rng, used)
                    if donor is None:
                        ok = False
                        break
                    used.add(donor["source"])
                    forb = others + [p[0] for p in placed_all]
                    if relation == "touching":
                        r = self._place_touch(rng, anchor, b["anchor_center"], donor, forb)
                    elif relation == "multi_overlap":
                        r = self._place_overlap(rng, anchor, b["anchor_center"], donor, forb,
                                                max(0.05, self.ov_lo * 0.75), min(0.28, self.ov_hi))
                    else:
                        r = self._place_overlap(rng, anchor, b["anchor_center"], donor, forb)
                    if r is None:
                        ok = False
                        break
                    placed_all.append((*r, donor))
                    cand, (x0, y0), _ = r
                    h, w = donor["residual"].shape
                    image[y0:y0 + h, x0:x0 + w] += donor["residual"]
                    image = np.clip(image, 0.0, 1.0)
                if not ok:
                    continue
            if relation == "end_to_end":
                cand, (x0, y0), _, d = placed_all[0]
                h, w = d["residual"].shape
                image[y0:y0 + h, x0:x0 + w] += d["residual"]
                image = np.clip(image, 0.0, 1.0)
            for cand, _o, ctr, _d in placed_all:
                owned.append(cand)
                dense.append(cand)
                centers.append((int(round(ctr[0])), int(round(ctr[1]))))
            if len(owned) > self.max_instances:
                continue
            if not self._relation_ok(owned, ai, "touching" if relation == "end_to_end" else relation):
                continue
            x0, y0 = b["xy"]
            return {"u16": encode(self.maps.composite(image, b["stack"], b["z"], x0, y0)), "owned": owned,
                    "dense": dense, "centers": centers, "relation": relation, "stack": b["stack"], "z": b["z"]}
        return None

    def ensure(self, log=print) -> Path:
        """build the cache once (reused when it exists with the same specification)"""
        if (self.dir / "manifest.csv").is_file():
            return self.dir
        tmp = self.dir.with_name(self.dir.name + ".building")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "samples").mkdir(parents=True)
        rng = np.random.default_rng(self.seed)
        labels = [RELATIONS[i % len(RELATIONS)] for i in range(self.n)]
        rng.shuffle(labels)
        rows = []
        for i, rel in enumerate(labels):
            s = self._make(rng, rel)
            if s is None:
                raise RuntimeError(f"could not synthesise sample {i} ({rel})")
            np.savez_compressed(tmp / "samples" / f"{i:06d}.npz", image_u16=s["u16"],
                                owned_packed=pack_masks(s["owned"], CROP, CROP), dense_packed=pack_masks(s["dense"], CROP, CROP),
                                owned_count=np.array([len(s["owned"])]), dense_count=np.array([len(s["dense"])]),
                                centers=np.asarray(s["centers"], np.int16).reshape(-1, 2))
            rows.append({"sample_id": i, "file": f"samples/{i:06d}.npz", "relation": rel, "base_stack": s["stack"],
                         "base_z": s["z"], "owned": len(s["owned"]), "dense": len(s["dense"])})
            if (i + 1) % 250 == 0 or i + 1 == self.n:
                log(f"pair cache {i + 1}/{self.n}")
        pd.DataFrame(rows).to_csv(tmp / "manifest.csv", index=False)
        json.dump(self.spec, open(tmp / "spec.json", "w"), indent=1)
        tmp.replace(self.dir)
        return self.dir
