"""Shared training data: GT targets from the public annotation, model inputs of training crops (cached maps),
augmentation, and the geometry of end-to-end cell pairs."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from ..data import IgnoreRegions, Stack, gt_polygons, load_stack, rasterize
from ..preprocess import DZ, background, log_map, read_plane, standardise
from ..utils import IMAGE_HW, Instance

H_IMG, W_IMG = IMAGE_HW
CROP = 384
PAD = 16                              # raw context (px) around a composited synthetic crop
U_LO, U_HI = -124.5, 125.5            # 16-bit encoding range of cached synthetic inputs (u)


# ---------------------------------------------------------------------------------------------------------------- targets
def representative_center(mask: np.ndarray, x0: int = 0, y0: int = 0) -> Tuple[int, int]:
    """the mask pixel nearest to the mask centroid (a centre that always lies inside the cell)"""
    ys, xs = np.nonzero(mask)
    k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
    return int(xs[k]) + x0, int(ys[k]) + y0


@dataclass
class Cell:
    track_id: int
    points: np.ndarray                # (k, 2) polygon (x, y)
    inst: Instance                    # rasterised amodal mask
    center: Tuple[int, int]           # representative centre (x, y)


@dataclass
class TrainPlane:
    stack: str
    z: int
    cells: List[Cell]

    @property
    def insts(self) -> List[Instance]:
        return [c.inst for c in self.cells]


def training_planes(stacks: Sequence[Stack]) -> List[TrainPlane]:
    """every evaluated plane of the given stacks with its GT cells (polygons of >= 5 px, ordered by track)"""
    out = []
    for st in stacks:
        polys = gt_polygons(st)
        for z in st.evaluated:
            cells = []
            for p in sorted(polys.get(z, []), key=lambda r: r["track_id"]):
                m = rasterize(p["points"])
                if m.sum() < 5:
                    continue
                inst = Instance.from_mask(m, z=z, track_id=p["track_id"])
                cells.append(Cell(p["track_id"], np.asarray(p["points"], float), inst,
                                  representative_center(inst.mask, inst.x0, inst.y0)))
            out.append(TrainPlane(st.name, z, cells))
    return out


def load_training_set(data_root, stack_names: Sequence[str], ignore_path) -> Tuple[Dict[str, Stack], List[TrainPlane], IgnoreRegions]:
    stacks = {s: load_stack(data_root, s) for s in stack_names}
    return stacks, training_planes(stacks.values()), IgnoreRegions(ignore_path, training=True)


# ---------------------------------------------------------------------------------------------------------------- inputs
class PlaneMaps:
    """Model inputs of training crops. The standardised map u and the background of every plane used are computed once
    and cached on disk (memory-mapped, so DataLoader workers share them)."""

    def __init__(self, stacks: Dict[str, Stack], stats: dict, cache_dir):
        self.stacks, self.stats = stacks, stats
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def nearest(self, stack: str, z: int) -> int:
        idx = self.stacks[stack].images
        return z if z in idx else min(idx, key=lambda k: abs(k - z))

    def _file(self, kind, stack, z):
        s = self.stats
        return self.dir / f"{stack}_Z{z:04d}_{kind}_{s['mean']:.10g}_{s['sd']:.10g}_{s['u_scale']:g}.npy"

    def prepare(self, planes: Sequence[TrainPlane], log=print) -> None:
        """compute (once) the maps of every training plane and of its z-2..z+2 neighbours"""
        need = sorted({(p.stack, self.nearest(p.stack, p.z + d)) for p in planes for d in DZ})
        todo = [k for k in need if not self._file("u", *k).is_file()]
        for i, (stack, z) in enumerate(todo):
            raw = read_plane(self.stacks[stack].images[z])
            bg = background(raw)
            for kind, arr in (("bg", bg), ("u", standardise(log_map(raw, bg), self.stats))):
                tmp = self._file(kind, stack, z).with_suffix(f".tmp{os.getpid()}.npy")
                np.save(tmp, arr.astype(np.float32))
                tmp.replace(self._file(kind, stack, z))
            log(f"plane maps {i + 1}/{len(todo)}")

    @lru_cache(maxsize=None)
    def u(self, stack: str, z: int) -> np.ndarray:
        return np.load(self._file("u", stack, self.nearest(stack, z)), mmap_mode="r")

    @lru_cache(maxsize=None)
    def bg(self, stack: str, z: int) -> np.ndarray:
        return np.load(self._file("bg", stack, z), mmap_mode="r")

    @lru_cache(maxsize=256)
    def raw(self, stack: str, z: int) -> np.ndarray:
        return read_plane(self.stacks[stack].images[z])

    def five(self, stack, z, x0, y0, x1, y1) -> np.ndarray:
        """(5, h, w) network input of a real crop (planes z-2..z+2)"""
        return np.stack([np.asarray(self.u(stack, z + d)[y0:y1, x0:x1], np.float32) for d in DZ])

    def raw01(self, stack, z, x0, y0, x1, y1) -> np.ndarray:
        return (self.raw(stack, z)[y0:y1, x0:x1] / 255.0).astype(np.float32)

    def composite(self, raw01_crop, stack, z, x0, y0) -> np.ndarray:
        """u of a composited raw crop (raw / 255) whose top-left corner is (x0, y0) on plane (stack, z): the map is computed
        on the crop with a PAD-px raw context from the base plane and the base plane's background (an unchanged crop
        gives the real crop's u exactly, away from the image border)."""
        raw, bg = self.raw(stack, z), self.bg(stack, z)
        h, w = raw01_crop.shape
        X0, Y0 = max(x0 - PAD, 0), max(y0 - PAD, 0)
        X1, Y1 = min(x0 + w + PAD, raw.shape[1]), min(y0 + h + PAD, raw.shape[0])
        big = raw[Y0:Y1, X0:X1].astype(np.float32)
        big[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w] = np.asarray(raw01_crop, np.float32) * 255.0
        M = log_map(big, np.asarray(bg[Y0:Y1, X0:X1]))
        return standardise(M[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w], self.stats)


def encode(u: np.ndarray) -> np.ndarray:
    e = (np.asarray(u, np.float64) - U_LO) / (U_HI - U_LO)
    if ((e < 0) | (e > 1)).any():
        raise ValueError("input outside the cache encoding range")
    return np.round(e * 65535).astype(np.uint16)


def decode(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, np.float32) / 65535.0 * (U_HI - U_LO) + U_LO).astype(np.float32)


def pack_masks(masks: Sequence[np.ndarray], h: int, w: int) -> np.ndarray:
    if len(masks) == 0:
        return np.zeros((0, (h * w + 7) // 8), np.uint8)
    return np.packbits(np.stack([np.asarray(m, np.uint8) for m in masks]).reshape(len(masks), -1), axis=1)


def unpack_masks(packed: np.ndarray, n: int, h: int, w: int) -> List[np.ndarray]:
    if n == 0:
        return []
    flat = np.unpackbits(np.asarray(packed, np.uint8), axis=1)[:, :h * w]
    return [np.ascontiguousarray(m) for m in flat.reshape(n, h, w).astype(bool)]


# ---------------------------------------------------------------------------------------------------------------- crops
def rasterize_in_crop(points: np.ndarray, x0: int, y0: int, size: int) -> np.ndarray:
    canvas = Image.new("L", (size, size), 0)
    ImageDraw.Draw(canvas).polygon([(float(x - x0), float(y - y0)) for x, y in points], fill=1)
    return np.asarray(canvas) > 0


def inst_in_crop(inst: Instance, x0: int, y0: int, size: int = CROP) -> np.ndarray | None:
    """the part of an instance inside the crop as a (size, size) mask, None if it does not reach the crop"""
    ix0, iy0, ix1, iy1 = max(inst.x0, x0), max(inst.y0, y0), min(inst.x1, x0 + size), min(inst.y1, y0 + size)
    if ix0 >= ix1 or iy0 >= iy1:
        return None
    m = np.zeros((size, size), bool)
    m[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = inst.mask[iy0 - inst.y0:iy1 - inst.y0, ix0 - inst.x0:ix1 - inst.x0]
    return m if m.any() else None


def draw_gaussian_max(heatmap: np.ndarray, cx: int, cy: int, sigma: float) -> None:
    r = max(2, int(math.ceil(3.0 * sigma)))
    x0, y0 = max(0, cx - r), max(0, cy - r)
    x1, y1 = min(heatmap.shape[1], cx + r + 1), min(heatmap.shape[0], cy + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], g)


def centre_sigma(area: int) -> float:
    return float(np.clip(0.10 * math.sqrt(max(area, 1)), 1.5, 3.0))


# ---------------------------------------------------------------------------------------------------------------- augmentation
def geometric(image: np.ndarray, masks: List[np.ndarray], centers: List[Tuple[int, int]], rng):
    """random horizontal / vertical flip and rot90 of a (C, S, S) crop, its masks and centres (x, y)"""
    s = image.shape[-1]
    if rng.random() < 0.5:
        image, masks = image[:, :, ::-1], [m[:, ::-1] for m in masks]
        centers = [(s - 1 - x, y) for x, y in centers]
    if rng.random() < 0.5:
        image, masks = image[:, ::-1, :], [m[::-1, :] for m in masks]
        centers = [(x, s - 1 - y) for x, y in centers]
    k = int(rng.integers(0, 4))
    if k:
        image, masks = np.rot90(image, k=k, axes=(1, 2)), [np.rot90(m, k=k) for m in masks]
        out = []
        for x, y in centers:
            for _ in range(k):
                x, y = y, s - 1 - x
            out.append((int(x), int(y)))
        centers = out
    return np.ascontiguousarray(image), [np.ascontiguousarray(m) for m in masks], centers


def photometric(u: np.ndarray, rng, gamma=(0.9, 1.1), contrast=(0.9, 1.1), brightness=0.03, noise=0.01) -> np.ndarray:
    """the same random gamma (sign-preserving), contrast, brightness and Gaussian noise on all planes; not clipped"""
    g = float(rng.uniform(*gamma))
    c = float(rng.uniform(*contrast))
    b = float(rng.uniform(-brightness, brightness))
    out = np.sign(u) * np.abs(u) ** g
    out = (out - 0.5) * c + 0.5 + b
    if noise > 0:
        sigma = float(rng.uniform(0.0, noise))
        if sigma > 0:
            out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    return out.astype(np.float32)


def flip_rot(rng, image: np.ndarray, masks: List[np.ndarray], ignore: np.ndarray):
    """random rot90 and horizontal flip of an image (..., S, S), its masks and ignore mask (stages 2 and 3)"""
    k = int(rng.integers(4))
    fl = bool(rng.integers(2))
    f = lambda a: np.ascontiguousarray(np.rot90(a[..., ::-1] if fl else a, k, axes=(-2, -1)))  # noqa: E731
    return f(image), [f(m) for m in masks], f(ignore)


# ---------------------------------------------------------------------------------------------------------------- geometry
def principal_axis(mask: np.ndarray):
    """centroid, unit long axis (x, y) and length of a mask"""
    ys, xs = np.nonzero(mask)
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    u = np.linalg.svd(P - c, full_matrices=False)[2][0]
    t = (P - c) @ u
    return c, u, float(t.max() - t.min())


E2E_END_PX, E2E_COS_AXIS, E2E_COS_DIR, E2E_END_FRAC = 4.0, 0.90, 0.85, 0.20


def _axis_boundary(g: Instance):
    ys, xs = np.nonzero(g.mask)
    P = np.stack([xs + g.x0, ys + g.y0], 1).astype(float)
    c = P.mean(0)
    u = np.linalg.svd(P - c, full_matrices=False)[2][0]
    by, bx = np.nonzero(g.mask & ~ndi.binary_erosion(g.mask))
    return c, u, np.stack([bx + g.x0, by + g.y0], 1).astype(float)


def _end_frac(b, c, u, p):
    t, tp = (b - c) @ u, (p - c) @ u
    return min(tp - t.min(), t.max() - tp) / max(t.max() - t.min(), 1e-6)


def e2e_pairs(insts: Sequence[Instance]) -> List[Tuple[int, int, np.ndarray]]:
    """end-to-end pairs on one plane: near-collinear cells whose ends meet (<= 4 px apart), with the contact point"""
    ax = [_axis_boundary(g) for g in insts]
    out = []
    for i in range(len(insts)):
        for j in range(i + 1, len(insts)):
            (ci, ui, bi), (cj, uj, bj) = ax[i], ax[j]
            if np.linalg.norm(ci - cj) > 90 or abs(ui @ uj) < E2E_COS_AXIS:
                continue
            d = (cj - ci) / max(np.linalg.norm(cj - ci), 1e-6)
            if min(abs(d @ ui), abs(d @ uj)) < E2E_COS_DIR:
                continue
            dd, ii = cKDTree(bj).query(bi)
            if dd.min() > E2E_END_PX:
                continue
            jn = 0.5 * (bi[np.argmin(dd)] + bj[ii[np.argmin(dd)]])
            if _end_frac(bi, ci, ui, jn) > E2E_END_FRAC or _end_frac(bj, cj, uj, jn) > E2E_END_FRAC:
                continue
            out.append((i, j, jn))
    return out


def e2e_indices(insts: Sequence[Instance]) -> List[int]:
    return sorted({k for i, j, _ in e2e_pairs(insts) for k in (i, j)})


def junction_narrowing(a: np.ndarray, b: np.ndarray, u) -> float:
    """1 - (narrowest width of a | b within +-2 px of their contact, along axis u) / (median body width of a and b,
    central 60 % of each cell); NaN if a and b do not touch"""
    contact = ndi.binary_dilation(a, iterations=1) & b
    if not contact.any():
        return float("nan")
    u = np.asarray(u, float) / np.linalg.norm(u)
    n = np.array([-u[1], u[0]])

    def proj(m):
        ys, xs = np.nonzero(m)
        return xs * u[0] + ys * u[1], xs * n[0] + ys * n[1]

    def widths(t, sv):
        df = pd.DataFrame({"t": np.round(t).astype(int), "s": sv}).groupby("t").s.agg(["min", "max"])
        return df["max"] - df["min"] + 1

    body = []
    for m in (a, b):
        t, sv = proj(m)
        w = widths(t, sv)
        lo, hi = np.quantile(t, [0.2, 0.8])
        body.append(w[(w.index >= lo) & (w.index <= hi)].to_numpy())
    ref = float(np.median(np.concatenate(body)))
    w = widths(*proj(a | b))
    tj = float(np.mean(proj(contact)[0]))
    near = w[(w.index >= tj - 2) & (w.index <= tj + 2)]
    return float(1 - near.min() / ref) if len(near) and ref > 0 else float("nan")


def real_e2e_junctions(planes: Sequence[TrainPlane]) -> List[Tuple[str, int, float, float, float]]:
    """(stack, z, junction x, junction y, junction narrowing or NaN) of every real end-to-end pair of the training planes"""
    out = []
    for p in planes:
        ins = p.insts
        for i, j, jn in e2e_pairs(ins):
            a, b = ins[i], ins[j]
            x0, y0 = min(a.x0, b.x0) - 2, min(a.y0, b.y0) - 2
            x1, y1 = max(a.x1, b.x1) + 2, max(a.y1, b.y1) + 2
            A = np.zeros((y1 - y0, x1 - x0), bool)
            B = np.zeros_like(A)
            A[a.y0 - y0:a.y1 - y0, a.x0 - x0:a.x1 - x0] = a.mask
            B[b.y0 - y0:b.y1 - y0, b.x0 - x0:b.x1 - x0] = b.mask
            nar = junction_narrowing(A, B, _axis_boundary(b)[0] - _axis_boundary(a)[0])
            out.append((p.stack, p.z, float(jn[0]), float(jn[1]), nar))
    return out


class JunctionDepths:
    """target narrowing of synthetic end-to-end junctions, drawn from the real pairs"""
    TOL = 0.06

    def __init__(self, junctions):
        self.d = np.array([j[4] for j in junctions if np.isfinite(j[4])], float)
        if len(self.d) < 10:
            raise RuntimeError(f"only {len(self.d)} real end-to-end junctions in the training planes")

    def sample(self, rng) -> float:
        return float(rng.choice(self.d))


def interacting_flags(insts: Sequence[Instance]) -> List[bool]:
    """per cell: within 2 px of another cell, or >= 3 cells with bbox centres closer than 40 px"""
    flags = []
    for i, a in enumerate(insts):
        f, close = False, 0
        ca = np.array([(a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2])
        for k, b in enumerate(insts):
            if k == i:
                continue
            if np.hypot(*(ca - np.array([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2]))) < 40:
                close += 1
            if a.x1 + 2 < b.x0 or b.x1 + 2 < a.x0 or a.y1 + 2 < b.y0 or b.y1 + 2 < a.y0:
                continue
            x0, y0 = min(a.x0, b.x0) - 2, min(a.y0, b.y0) - 2
            x1, y1 = max(a.x1, b.x1) + 2, max(a.y1, b.y1) + 2
            A = np.zeros((y1 - y0, x1 - x0), np.uint8)
            A[a.y0 - y0:a.y1 - y0, a.x0 - x0:a.x1 - x0] = a.mask
            A = cv2.dilate(A, np.ones((5, 5), np.uint8)).astype(bool)
            if (A[b.y0 - y0:b.y1 - y0, b.x0 - x0:b.x1 - x0] & b.mask).any():
                f = True
        flags.append(f or close >= 3)
    return flags
