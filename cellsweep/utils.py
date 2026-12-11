"""Instances (sparse per-plane masks), mask geometry and the per-plane file format."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

IMAGE_HW = (2076, 3088)


@dataclass
class Instance:
    """One per-plane instance with a bbox-cropped boolean mask (x1 / y1 exclusive)."""

    z: int
    track_id: int
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray
    category: Optional[str] = None
    gt_index: int = -1
    score: float = 1.0
    ignore: bool = False

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    @classmethod
    def from_mask(cls, mask, *, z, track_id=-1, x0=0, y0=0, **kw) -> "Instance":
        """Build from a (possibly offset) boolean mask, cropped to its tight bbox."""
        mask = np.asarray(mask, dtype=bool)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise ValueError("empty instance mask")
        lx0, ly0 = int(xs.min()), int(ys.min())
        lx1, ly1 = int(xs.max()) + 1, int(ys.max()) + 1
        return cls(z=int(z), track_id=int(track_id), x0=int(x0) + lx0, y0=int(y0) + ly0, x1=int(x0) + lx1, y1=int(y0) + ly1,
                   mask=mask[ly0:ly1, lx0:lx1].copy(), **kw)


def load_config(path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------------------------------------------- geometry
def intersection(a, b) -> int:
    """pixel intersection of two sparse masks"""
    ix0, iy0, ix1, iy1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0
    aa = a.mask[iy0 - a.y0:iy1 - a.y0, ix0 - a.x0:ix1 - a.x0]
    bb = b.mask[iy0 - b.y0:iy1 - b.y0, ix0 - b.x0:ix1 - b.x0]
    return int(np.count_nonzero(aa & bb))


def iou(a, b) -> float:
    it = intersection(a, b)
    return it / max(int(a.mask.sum()) + int(b.mask.sum()) - it, 1)


def inside_frac(a, b) -> float:
    """share of mask a inside mask b"""
    x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    return float((a.mask[y0 - a.y0:y1 - a.y0, x0 - a.x0:x1 - a.x0] & b.mask[y0 - b.y0:y1 - b.y0, x0 - b.x0:x1 - b.x0]).sum() / max(a.area, 1))


def ikey(i):
    """identity key of an instance (plane, position, area)"""
    return (int(i.z), int(i.x0), int(i.y0), int(np.count_nonzero(i.mask)))


def centroid(i):
    ys, xs = np.nonzero(i.mask)
    return np.array([xs.mean() + i.x0, ys.mean() + i.y0])


def clip_to_image(i, z):
    """the instance cut to the image; None if nothing is left"""
    H, W = IMAGE_HW
    x0, y0, x1, y1 = max(i.x0, 0), max(i.y0, 0), min(i.x1, W), min(i.y1, H)
    if x0 >= x1 or y0 >= y1:
        return None
    m = i.mask[y0 - i.y0:y1 - i.y0, x0 - i.x0:x1 - i.x0]
    return Instance.from_mask(m, z=z, x0=x0, y0=y0) if m.any() else None


# ---------------------------------------------------------------------------------------------------------------- per-plane files
def plane_file(d, kind: str, z: int) -> Path:
    return Path(d) / f"{kind}_Z{z:04d}.npz"


def save_instances(d, z: int, preds: Sequence) -> None:
    """instances_Z####.npz: per instance bbox origin, score and the packed mask"""
    rec = {"n": np.int64(len(preds))}
    for i, p in enumerate(preds):
        m = np.asarray(p.mask).astype(bool)
        rec[f"x0_{i}"] = np.int64(p.x0)
        rec[f"y0_{i}"] = np.int64(p.y0)
        rec[f"score_{i}"] = np.float64(p.score)
        rec[f"mask_{i}"] = np.packbits(m, axis=None)
        rec[f"shape_{i}"] = np.array(m.shape, np.int64)
    Path(d).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(plane_file(d, "instances", z), **rec)


def load_instances(d, z: int) -> List[Instance]:
    f = np.load(plane_file(d, "instances", z))
    out = []
    for i in range(int(f["n"])):
        shp = tuple(int(v) for v in f[f"shape_{i}"])
        m = np.unpackbits(f[f"mask_{i}"])[: shp[0] * shp[1]].reshape(shp).astype(bool)
        out.append(Instance.from_mask(m, z=z, x0=int(f[f"x0_{i}"]), y0=int(f[f"y0_{i}"]), score=float(f[f"score_{i}"])))
    return out


def to_u8(p: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(p, np.float32) * 255.0), 0, 255).astype(np.uint8)


def save_maps(d, z: int, maps: Dict[str, np.ndarray]) -> None:
    """maps_Z####.npz: full-plane uint8 probability maps (value = round(255 x probability))"""
    Path(d).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(plane_file(d, "maps", z), **{k: to_u8(v) if v.dtype != np.uint8 else v for k, v in maps.items()})


def load_foreground(d, z: int) -> np.ndarray:
    return np.load(plane_file(d, "maps", z))["foreground"].astype(np.float32) / 255


# ---------------------------------------------------------------------------------------------------------------- tracks
TRACK_KEY = ("z", "x0", "y0", "h", "w", "area")


def instance_key(z, inst):
    return (int(z), int(inst.x0), int(inst.y0), int(inst.mask.shape[0]), int(inst.mask.shape[1]), int(np.count_nonzero(inst.mask)))


def save_tracks(d, planes, leftovers, tracks) -> None:
    """Final per-plane instances (instances not in a kept track first, then the kept tracks' instances by track id) and
    track_map.csv (which saved instance belongs to which kept track)."""
    rows = []
    for z in planes:
        insts = list(leftovers.get(z, []))
        for tid, tr in sorted(tracks.items()):
            if z in tr:
                insts.append(tr[z])
                rows.append((*instance_key(z, tr[z]), int(tid)))
        save_instances(d, z, insts)
    keys = [r[:6] for r in rows]
    assert len(set(keys)) == len(keys), "two track instances with the same position and mask"
    with open(Path(d) / "track_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([*TRACK_KEY, "track"])
        w.writerows(rows)


def load_tracks(d, planes):
    """-> (all saved instances per plane, kept tracks {track id: {z: Instance}})"""
    preds = {z: load_instances(d, z) for z in planes}
    with open(Path(d) / "track_map.csv") as fh:
        m = {tuple(int(v) for v in r[:6]): int(r[6]) for r in list(csv.reader(fh))[1:]}
    tracks: Dict[int, dict] = {}
    for z in planes:
        for p in preds[z]:
            t = m.get(instance_key(z, p))
            if t is not None:
                assert z not in tracks.get(t, {}), f"track {t}: two instances on plane {z}"
                tracks.setdefault(t, {})[z] = p
    assert sum(len(v) for v in tracks.values()) == len(m), "mapped instances missing from the saved planes"
    return preds, tracks


# ---------------------------------------------------------------------------------------------------------------- command line
REPO = Path(__file__).resolve().parents[1]


def add_common_args(ap, weights=True):
    ap.add_argument("--data_root", required=True, help="dataset folder (contains metadata/ and real/)")
    ap.add_argument("--stack", default="test", help="Stack_XX, a comma list, or one of: test, dev, all (default: test)")
    ap.add_argument("--out", required=True, help="output folder (one subfolder per stack)")
    ap.add_argument("--config", default=str(REPO / "configs/cellsweep.yaml"))
    if weights:
        ap.add_argument("--weights", default=str(REPO / "weights/cellsweep_ais25.pt"))
    ap.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu")
    return ap


def resolve_stacks(data_root, spec: str) -> List[str]:
    import json
    split = json.load(open(Path(data_root) / "metadata/splits.json"))
    named = {"test": split["test"], "dev": split["train_dev"], "all": split["train_dev"] + split["test"]}
    return list(named[spec]) if spec in named else [s.strip() for s in spec.split(",") if s.strip()]


def get_device(name: str):
    import torch
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; use --device cpu")
    return torch.device(name)
