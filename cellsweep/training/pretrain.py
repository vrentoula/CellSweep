"""Pretraining: the single-plane network on the public Omnipose bacterial phase-contrast TRAINING set
(bact_phase train folder: images with integer label masks named <image>_masks.<ext>; the test set is never used).

Images are normalised per image (1st-99th percentile, clipped to [0, 1]); conventional visible label masks are the
targets (no overlap / identity terms). Same crops, augmentation, losses and schedule as stage 1, without synthetic
crops. The result initialises stage 1 (its stem is widened to 5 planes there).
"""
from __future__ import annotations

from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from ..model import AIS25Net
from .common import CROP, geometric
from .stage1 import cap_owned, collate, fit, init_random, sample_dict, save_network

EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def _read(path: Path) -> np.ndarray:
    return np.asarray(tifffile.imread(path)) if path.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(path))


@lru_cache(maxsize=24)
def read_image(path: str) -> np.ndarray:
    a = _read(Path(path))
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., :3].mean(-1)
    elif a.ndim == 3 and a.shape[0] in (3, 4):
        a = a[:3].mean(0)
    x = a.astype(np.float32)
    lo, hi = float(np.percentile(x, 1.0)), float(np.percentile(x, 99.0))
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    hi = hi if hi > lo else lo + 1.0
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


@lru_cache(maxsize=24)
def read_mask(path: str) -> np.ndarray:
    a = _read(Path(path))
    if a.ndim == 3 and a.shape[-1] in (3, 4) and np.all(a[..., 0] == a[..., 1]) and np.all(a[..., 0] == a[..., 2]):
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"{path}: expected a 2D label image")
    return np.rint(a).astype(np.int64) if np.issubdtype(a.dtype, np.floating) else a.astype(np.int64)


def find_pairs(folder) -> list:
    """(image, mask) path pairs of an Omnipose training folder"""
    folder = Path(folder)
    if any("test" in part.lower() for part in folder.resolve().parts):
        raise SystemExit(f"{folder} looks like a TEST folder; pretraining uses the bact_phase TRAIN folder only")
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    masks = sorted(p for p in files if p.stem.lower().endswith("_masks") and not p.stem.lower().endswith("_cp_masks"))
    pairs = []
    for m in masks:
        stem = m.stem[:-len("_masks")].lower()
        img = [p for p in files if p.parent == m.parent and p.stem.lower() == stem]
        if len(img) != 1:
            raise RuntimeError(f"expected one image for {m}, found {img}")
        pairs.append((str(img[0]), str(m)))
    if not pairs:
        raise SystemExit(f"no <image>_masks files under {folder}")
    return pairs


class OmniposeCrops(Dataset):
    def __init__(self, pairs, *, samples, seed, positive_fraction=0.9, max_instances=32):
        self.pairs, self.samples, self.seed, self.pos, self.max_instances = pairs, samples, seed, positive_fraction, max_instances
        self.epoch, self.meta, self.anchors = 0, [], []
        for ri, (_, mp) in enumerate(pairs):
            mask = read_mask(mp)
            objs = ndi.find_objects(mask)
            meta = []
            for lab in np.unique(mask)[np.unique(mask) > 0]:
                sl = objs[lab - 1]
                ys, xs = np.nonzero(mask[sl] == lab)
                if len(xs):
                    meta.append((int(lab), sl[1].start + xs.mean(), sl[0].start + ys.mean()))
            self.meta.append(meta)
            self.anchors += [(ri, k) for k in range(len(meta))]

    def __len__(self):
        return self.samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + int(index) * 7919)
        if rng.random() < self.pos:
            ri, mi = self.anchors[int(rng.integers(0, len(self.anchors)))]
        else:
            ri, mi = int(rng.integers(0, len(self.pairs))), None
        image, mask = read_image(self.pairs[ri][0]), read_mask(self.pairs[ri][1])
        h, w = image.shape
        ph, pw = max(0, CROP - h), max(0, CROP - w)
        if ph or pw:
            image = np.pad(image, ((0, ph), (0, pw)), mode="reflect")
            mask = np.pad(mask, ((0, ph), (0, pw)))
            h, w = image.shape
        if mi is not None:
            _, cx, cy = self.meta[ri][mi]
            j = 0.18 * CROP
            x0 = max(0, min(int(round(cx - CROP / 2 + rng.uniform(-j, j))), w - CROP))
            y0 = max(0, min(int(round(cy - CROP / 2 + rng.uniform(-j, j))), h - CROP))
        else:
            x0, y0 = int(rng.integers(0, w - CROP + 1)), int(rng.integers(0, h - CROP + 1))
        lab = mask[y0:y0 + CROP, x0:x0 + CROP]
        dense = [lab == v for v in np.unique(lab) if v > 0]
        owned, centers = [], []
        for v, cx, cy in self.meta[ri]:
            gx, gy = int(cx), int(cy)
            if x0 <= gx < x0 + CROP and y0 <= gy < y0 + CROP and (lab == v).any():
                owned.append(lab == v)
                centers.append((gx - x0, gy - y0))
        owned, centers = cap_owned(owned, centers, self.max_instances)
        img, comb, centers = geometric(image[y0:y0 + CROP, x0:x0 + CROP][None], owned + dense, centers, rng)
        g, c, b = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.9, 1.1)), float(rng.uniform(-0.03, 0.03))
        img = (np.clip(img, 0, 1) ** g - 0.5) * c + 0.5 + b
        sigma = float(rng.uniform(0, 0.01))
        if sigma > 0:
            img = img + rng.normal(0, sigma, size=img.shape).astype(np.float32)
        s = sample_dict(np.clip(img, 0, 1), comb[:len(owned)], comb[len(owned):], centers, "omnipose")
        s["overlap_pairs"] = torch.zeros((0, 2), dtype=torch.long)
        return s


def run(folder, *, cfg: dict, device, out_dir: Path, num_workers=2, max_iters=None, log=print) -> Path:
    data = OmniposeCrops(find_pairs(folder), samples=cfg["samples_per_epoch"], seed=cfg["seed"],
                         positive_fraction=cfg["positive_fraction"], max_instances=cfg["max_instances"])
    loss = dict(cfg["loss"], overlap=0.0, identity=0.0)
    net = init_random(AIS25Net(in_planes=1))
    net = fit(net, data, cfg=dict(cfg, loss=loss), device=device, out_dir=out_dir, tag="pretrain",
              collate_fn=partial(collate, planes=1), num_workers=num_workers, max_iters=max_iters, log=log)
    path = out_dir / "pretrain_init.pt"
    save_network(path, net, "single-plane network pretrained on the Omnipose bact_phase training set")
    return path
