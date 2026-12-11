"""Interaction-rich synthetic crops for stage 3 (built once, cached on disk).

Relations (35 / 30 / 35 %):
  end_to_end    a donor parallel to the anchor (+-12 deg) beyond one pole; gap 0 / 1 / 2 / 3 px (p .60 / .25 / .10 / .05);
                a 0-px junction is kept only if its narrowing matches a depth drawn from the real end-to-end pairs
                (+-0.06, up to 20 donors), else the gap is redrawn from 1 / 2 / 3 px
  side_by_side  a donor parallel (+-15 deg) slid sideways to 0 / 1 px (p .8 / .2), axial offset up to +-30 % of the anchor
  cluster       3-6 cells: donors attached one by one to a random member (end-to-end .3, side-by-side .4, 5-20 % overlap .3)
Blending in raw space (raw / 255): donor cell pixels replace the local background (background + donor residual, soft
rim), donor halos combine with max() and never cover another cell, true overlaps are additive, and the contact zone is
smoothed (Gaussian 1 px). The composited crop is then preprocessed as a real crop and stored 16-bit encoded.
Anchors are isolated cells (no other cell within 30 px, area >= 150 px); donors are isolated cells of 60-1200 px.
Crops touching an ignore region are redrawn.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, rotate as ndi_rotate

from .common import CROP, H_IMG, W_IMG, JunctionDepths, PlaneMaps, TrainPlane, encode, inst_in_crop, junction_narrowing, \
    principal_axis, representative_center

HALO = 8
MIX = ["end_to_end"] * 35 + ["side_by_side"] * 30 + ["cluster"] * 35


def _clean(inst, others, margin):
    """no other cell's bbox within `margin` px of inst's bbox"""
    for o in others:
        if o is inst:
            continue
        if o.x1 + margin < inst.x0 or inst.x1 + margin < o.x0 or o.y1 + margin < inst.y0 or inst.y1 + margin < o.y0:
            continue
        return False
    return True


class ClusterCacheBuilder:
    def __init__(self, planes: List[TrainPlane], maps: PlaneMaps, ignore, depths: JunctionDepths, cache_root, *,
                 samples=3000, seed=7):
        self.planes, self.maps, self.ignore, self.depths = planes, maps, ignore, depths
        self.n, self.seed = int(samples), int(seed)
        self.donors = [(pi, ci) for pi, p in enumerate(planes) for ci, c in enumerate(p.cells) if 60 <= c.inst.area <= 1200]
        spec = {"version": "cellsweep-clusters-1", "planes": [[p.stack, p.z, len(p.cells)] for p in planes],
                "stats": maps.stats, "samples": self.n, "seed": self.seed}
        self.spec = spec
        self.dir = Path(cache_root) / f"clusters_{hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]}"

    # -------------------------------------------------------------------------------------------------- donor / base
    def donor(self, angle_deg):
        for _ in range(200):
            pi, ci = self.donors[int(self.rng.integers(len(self.donors)))]
            p = self.planes[pi]
            I = p.cells[ci].inst
            if not _clean(I, p.insts, HALO + 4):
                continue
            side = int(max(I.x1 - I.x0, I.y1 - I.y0) + 2 * (HALO + 8))
            cx, cy = (I.x0 + I.x1) / 2, (I.y0 + I.y1) / 2
            x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
            if x0 < 0 or y0 < 0 or x0 + side > W_IMG or y0 + side > H_IMG:
                continue
            patch = self.maps.raw01(p.stack, p.z, x0, y0, x0 + side, y0 + side)
            m = np.zeros((side, side), bool)
            m[I.y0 - y0:I.y1 - y0, I.x0 - x0:I.x1 - x0] = I.mask
            support = binary_dilation(m, iterations=HALO)
            ring = ~binary_dilation(m, iterations=HALO + 5)
            bg = float(np.median(patch[ring])) if ring.sum() > 32 else float(np.median(patch))
            alpha = gaussian_filter(support.astype(np.float32), 1.5)
            alpha = np.maximum(alpha / max(alpha.max(), 1e-6), m.astype(np.float32))
            _, ax, _ = principal_axis(m)
            rot = math.degrees(math.atan2(ax[1], ax[0])) - angle_deg
            r = lambda a, o: ndi_rotate(a, rot, reshape=True, order=o, mode="constant", cval=0, prefilter=False)  # noqa: E731
            res_r = r((patch - bg) * alpha, 1).astype(np.float32)
            m_r, sup_r = r(m.astype(np.uint8), 0) > 0, r(support.astype(np.uint8), 0) > 0
            if m_r.sum() < 0.8 * m.sum():
                continue
            ys, xs = np.nonzero(sup_r)
            by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            return {"res": res_r[by0:by1, bx0:bx1], "mask": m_r[by0:by1, bx0:bx1], "sup": sup_r[by0:by1, bx0:bx1]}
        return None

    def base(self):
        for _ in range(100):
            b = self._base_any()
            if b is None:
                return None
            x0, y0 = b["xy"]
            if not self.ignore.crop_overlaps(b["stack"], b["z"], x0, y0, x0 + CROP, y0 + CROP):
                return b
        return None

    def _base_any(self):
        for _ in range(200):
            p = self.planes[int(self.rng.integers(len(self.planes)))]
            if not p.cells:
                continue
            A = p.cells[int(self.rng.integers(len(p.cells)))].inst
            if not _clean(A, p.insts, 30) or A.area < 150:
                continue
            cx = (A.x0 + A.x1) / 2 + self.rng.uniform(-40, 40)
            cy = (A.y0 + A.y1) / 2 + self.rng.uniform(-40, 40)
            x0, y0 = int(np.clip(cx - CROP / 2, 0, W_IMG - CROP)), int(np.clip(cy - CROP / 2, 0, H_IMG - CROP))
            masks, anchor = [], None
            for I in p.insts:
                m = inst_in_crop(I, x0, y0)
                if m is None:
                    continue
                if I is A:
                    anchor = len(masks)
                masks.append(m)
            if anchor is None:
                continue
            am = masks[anchor]
            if am[:6].any() or am[-6:].any() or am[:, :6].any() or am[:, -6:].any():
                continue
            return {"image": self.maps.raw01(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP), "masks": masks,
                    "anchor": anchor, "stack": p.stack, "z": p.z, "xy": (x0, y0)}
        return None

    # -------------------------------------------------------------------------------------------------- placement
    @staticmethod
    def canvas(d, cx, cy):
        h, w = d["mask"].shape
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        if x0 < 2 or y0 < 2 or x0 + w > CROP - 2 or y0 + h > CROP - 2:
            return None
        m = np.zeros((CROP, CROP), bool)
        m[y0:y0 + h, x0:x0 + w] = d["mask"]
        return m, (x0, y0)

    def slide(self, d, start, direction, target, others, gap_lo, gap_hi, overlap_range=None):
        """move the donor centre from `start` along `direction` until its gap to target is in [gap_lo, gap_hi]
        (or its overlap with target, as a fraction of the smaller cell, is in overlap_range)"""
        dt = distance_transform_edt(~target)
        for step in np.arange(0, 60, 0.5):
            c = start + direction * step
            made = self.canvas(d, c[0], c[1])
            if made is None:
                return None
            m, origin = made
            inter = (m & target).sum()
            if overlap_range is not None:
                f = inter / max(min(m.sum(), target.sum()), 1)
                if overlap_range[0] <= f <= overlap_range[1] and all(((m & o).sum() / max(m.sum(), 1)) < 0.25 for o in others):
                    return m, origin, c
                continue
            if inter:
                continue
            gap = dt[m].min() - 1
            if gap_lo <= gap <= gap_hi:
                if all(not (binary_dilation(o, iterations=1) & m).any() for o in others):
                    return m, origin, c
                return None
            if gap > gap_hi:
                return None
        return None

    def _end_to_end(self, target, others):
        c, u, L = principal_axis(target)
        ang = np.degrees(np.arctan2(u[1], u[0]))
        g = int(self.rng.choice([0, 1, 2, 3], p=[0.60, 0.25, 0.10, 0.05]))
        want = self.depths.sample(self.rng) if g == 0 else None
        for _ in range(20 if g == 0 else 1):
            d = self.donor(ang + self.rng.uniform(-12, 12))
            if d is None:
                return None
            sgn = 1 if self.rng.random() < 0.5 else -1
            _, _, Ld = principal_axis(d["mask"])
            r = self.slide(d, c + sgn * u * (0.5 * L + 0.5 * Ld - 6), sgn * u, target, others, g, g + 0.99)
            if g != 0:
                return None if r is None else (d, r)
            if r is None:
                continue
            nar = junction_narrowing(target, r[0], u)
            if np.isfinite(nar) and abs(nar - want) <= JunctionDepths.TOL:
                return d, r
        g = int(self.rng.choice([1, 2, 3], p=np.array([0.25, 0.10, 0.05]) / 0.40))
        d = self.donor(ang + self.rng.uniform(-12, 12))
        if d is None:
            return None
        sgn = 1 if self.rng.random() < 0.5 else -1
        _, _, Ld = principal_axis(d["mask"])
        r = self.slide(d, c + sgn * u * (0.5 * L + 0.5 * Ld - 6), sgn * u, target, others, g, g + 0.99)
        return None if r is None else (d, r)

    def attach(self, mode, target, others):
        if mode == "end_to_end":
            return self._end_to_end(target, others)
        c, u, L = principal_axis(target)
        ang = math.degrees(math.atan2(u[1], u[0]))
        if mode == "side_by_side":
            d = self.donor(ang + self.rng.uniform(-15, 15))
            if d is None:
                return None
            n = np.array([-u[1], u[0]]) * (1 if self.rng.random() < 0.5 else -1)
            start = c + u * self.rng.uniform(-0.3, 0.3) * L + n * 3
            g = int(self.rng.choice([0, 1], p=[0.8, 0.2]))
            r = self.slide(d, start, n, target, others, g, g + 0.99)
        else:
            rel = self.rng.uniform(-30, 30) if self.rng.random() < 0.95 else self.rng.uniform(30, 90) * self.rng.choice([-1, 1])
            d = self.donor(ang + rel)
            if d is None:
                return None
            th = self.rng.uniform(0, 2 * math.pi)
            dirv = np.array([math.cos(th), math.sin(th)])
            r = self.slide(d, c + dirv * 2, dirv, target, others, 0, 0, overlap_range=(0.05, 0.20))
        return None if r is None else (d, r)

    @staticmethod
    def render(image, d, origin, masks):
        x0, y0 = origin
        h, w = d["mask"].shape
        win = image[y0:y0 + h, x0:x0 + w]
        occupied = np.zeros((CROP, CROP), bool)
        for m in masks:
            occupied |= m
        occ = occupied[y0:y0 + h, x0:x0 + w]
        bgpix = image[distance_transform_edt(~occupied) > 10]
        bg = float(np.median(bgpix)) if bgpix.size > 100 else float(np.median(image))
        val = bg + d["res"]
        cell = d["mask"]
        out = win.copy()
        a = np.maximum(np.clip(gaussian_filter(cell.astype(np.float32), 0.8) * 1.6, 0, 1) * d["sup"], cell.astype(np.float32))
        overlap_px = cell & occ
        halo = d["sup"] & ~cell & ~occ
        out[halo] = np.maximum(win[halo], val[halo])
        body = (a > 0) & ~occ
        out[body] = (1 - a[body]) * out[body] + a[body] * val[body]
        out[overlap_px] = win[overlap_px] + d["res"][overlap_px]
        zone = binary_dilation(cell, iterations=3) & binary_dilation(occ, iterations=3) & ~cell & ~occ
        if zone.any():
            out[zone] = gaussian_filter(out, 1.0)[zone]
        image[y0:y0 + h, x0:x0 + w] = np.clip(out, 0, 1)

    def make(self, relation):
        for _ in range(60):
            b = self.base()
            if b is None:
                continue
            image, masks, members = b["image"].copy(), list(b["masks"]), [b["anchor"]]
            pair = relation in ("end_to_end", "side_by_side")
            n_add = 1 if pair else int(self.rng.integers(2, 6))
            ok = True
            for _k in range(n_add):
                mode = relation if pair else self.rng.choice(["end_to_end", "side_by_side", "overlap"], p=[0.3, 0.4, 0.3])
                tgt = members[int(self.rng.integers(len(members)))]
                others = [m for i, m in enumerate(masks) if i != tgt and (pair or i not in members)]
                placed = self.attach(mode, masks[tgt], others)
                if placed is None:
                    ok = False
                    break
                d, (m, origin, _c) = placed
                self.render(image, d, origin, masks)
                masks.append(m)
                members.append(len(masks) - 1)
            if not ok:
                continue
            owned = [not (m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any()) for m in masks]
            x0, y0 = b["xy"]
            return {"u16": encode(self.maps.composite(image, b["stack"], b["z"], x0, y0)), "masks": masks,
                    "owned": owned, "centres": [representative_center(m) for m in masks], "members": members,
                    "stack": b["stack"], "z": b["z"]}
        return None

    def ensure(self, log=print) -> Path:
        if (self.dir / "manifest.csv").is_file():
            return self.dir
        tmp = self.dir.with_name(self.dir.name + ".building")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "samples").mkdir(parents=True)
        self.rng = np.random.default_rng(self.seed)
        rows = []
        for k in range(self.n):
            rel = MIX[k % len(MIX)]
            s = self.make(rel)
            if s is not None:
                np.savez_compressed(tmp / "samples" / f"{k:06d}.npz", image_u16=s["u16"],
                                    masks_packed=np.stack([np.packbits(m, axis=None) for m in s["masks"]]),
                                    n=np.array([len(s["masks"])]), owned=np.array(s["owned"]),
                                    centres=np.array(s["centres"], np.int16), members=np.array(s["members"]))
                rows.append({"sample_id": k, "file": f"samples/{k:06d}.npz", "relation": rel, "n_cells": len(s["masks"]),
                             "base_stack": s["stack"], "base_z": s["z"]})
            if (k + 1) % 250 == 0 or k + 1 == self.n:
                log(f"cluster cache {k + 1}/{self.n}")
        pd.DataFrame(rows).to_csv(tmp / "manifest.csv", index=False)
        json.dump(self.spec, open(tmp / "spec.json", "w"), indent=1)
        tmp.replace(self.dir)
        return self.dir
