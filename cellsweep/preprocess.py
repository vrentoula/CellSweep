"""Input preprocessing of AIS 2.5.

Per plane (raw uint8 phase-contrast image, 0..255 units):
  bg  background: the plane downsampled 8x (area), median filter 13 px, Gaussian 60/8 px, upsampled (bilinear)
  M   = -LoG_sigma(log(raw / bg * 100 + 1)), sigma = 1.75 px (flat-field, log, Laplacian of Gaussian)
  u   = ((M - mean) / sd) / 8 + 0.5      (mean / sd: fixed statistics in the config; u is NOT clipped)
The network input for plane z is the 5 planes z-2..z+2; a plane outside the stack is replaced by the nearest
available plane.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, gaussian_laplace, median_filter

from .utils import IMAGE_HW

DZ = (-2, -1, 0, 1, 2)
CENTRE = DZ.index(0)


def background(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, np.float32)
    h, w = raw.shape
    small = cv2.resize(raw, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    small = gaussian_filter(median_filter(small, size=13), 60 / 8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def log_map(raw: np.ndarray, bg: np.ndarray | None = None) -> np.ndarray:
    """un-standardised map M of a raw plane (bg: its background, computed from raw if not given)"""
    bg = background(raw) if bg is None else bg
    ff = np.asarray(raw, np.float32) / np.maximum(bg, 1e-3)
    return (-gaussian_laplace(np.log(ff * 100 + 1), 1.75)).astype(np.float32)


def standardise(M: np.ndarray, stats: dict) -> np.ndarray:
    return (((np.asarray(M, np.float32) - stats["mean"]) / stats["sd"]) / stats["u_scale"] + 0.5).astype(np.float32)


def read_plane(path) -> np.ndarray:
    a = np.asarray(tifffile.imread(str(path)))
    if a.dtype != np.uint8 or a.shape != IMAGE_HW:
        raise ValueError(f"{path}: expected a uint8 {IMAGE_HW} plane, got {a.dtype} {a.shape}")
    return a


class PlaneInputs:
    """Standardised maps of one stack's planes (cached), and the 5-plane network input."""

    def __init__(self, image_paths: dict, stats: dict, cache_size: int = 8):
        self.paths = {int(z): p for z, p in image_paths.items()}
        self.stats = stats
        self._u = lru_cache(maxsize=cache_size)(self._compute)

    def _compute(self, z: int) -> np.ndarray:
        return standardise(log_map(read_plane(self.paths[z])), self.stats)

    def nearest(self, z: int) -> int:
        return z if z in self.paths else min(self.paths, key=lambda k: abs(k - z))

    def plane(self, z: int) -> np.ndarray:
        """u of one plane (H, W)"""
        return self._u(self.nearest(int(z)))

    def five(self, z: int) -> np.ndarray:
        """network input (5, H, W) for plane z"""
        return np.stack([self.plane(z + d) for d in DZ])


def tile(norm: np.ndarray, x0: int, y0: int, T: int) -> np.ndarray:
    """(C, T, T) model tile of a (C, H, W) input"""
    return norm[:, y0:y0 + T, x0:x0 + T]
