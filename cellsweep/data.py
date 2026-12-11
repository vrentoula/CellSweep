"""The released dataset: stacks, image planes, annotations (GT) and the dev ignore regions.

Layout (data_root = the dataset folder):
  metadata/metadata.json              per stack: annotation file, frame -> Z offset, evaluated / published Z range, full stack
  metadata/splits.json                dev ("train_dev") and test stacks
  real/Stack_XX/images/               the planes the network reads (evaluated range + up to 2 context planes per side)
  real/Stack_XX/full_stack/           the complete focal series; used only for the darkness-hill fit of track refinement (TR)
  real/Stack_XX/Stack_XX_annotations.xml   CVAT track export: one track per cell, one polygon per plane
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from .utils import IMAGE_HW, Instance


def _planes(folder: Path) -> Dict[int, Path]:
    out = {}
    if folder.is_dir():
        for p in folder.iterdir():
            m = re.search(r"_Z(\d{4})\.tiff?$", p.name)
            if m:
                out[int(m.group(1))] = p
    return dict(sorted(out.items()))


@dataclass
class Stack:
    name: str
    root: Path
    xml: Path
    frame_to_z_offset: int
    evaluated: List[int]
    images: Dict[int, Path] = field(default_factory=dict)
    full_stack: Dict[int, Path] = field(default_factory=dict)

    @property
    def focus_planes(self) -> Dict[int, Path]:
        """planes for the darkness-hill fit: the full focal series if present, else the published planes"""
        return self.full_stack or self.images


def load_split(data_root) -> Dict[str, List[str]]:
    return json.load(open(Path(data_root) / "metadata/splits.json"))


def load_stack(data_root, name: str) -> Stack:
    data_root = Path(data_root)
    meta = json.load(open(data_root / "metadata/metadata.json"))["stacks"][name]
    z0, z1 = meta["evaluated_z_range"]
    st = Stack(name=name, root=data_root / "real" / name, xml=data_root / meta["annotation_file"],
               frame_to_z_offset=int(meta["frame_to_z_offset"]), evaluated=list(range(int(z0), int(z1) + 1)))
    st.images = _planes(st.root / "images")
    st.full_stack = _planes(data_root / meta["full_stack_dir"]) if meta.get("full_stack_dir") else {}
    missing = [z for z in st.evaluated if z not in st.images]
    if missing:
        raise FileNotFoundError(f"{name}: evaluated planes missing from images/: {missing}")
    return st


# ---------------------------------------------------------------------------------------------------------------- GT
def parse_points(text) -> List[tuple]:
    pts = []
    for item in str(text or "").split(";"):
        item = item.strip()
        if item:
            x, y = item.split(",")
            pts.append((float(x), float(y)))
    return pts


def cell_label(xml) -> str:
    """the label of the cell tracks (the most common track label)"""
    return Counter(t.get("label") for t in ET.parse(str(xml)).getroot().iter("track")).most_common(1)[0][0]


def gt_polygons(st: Stack) -> Dict[int, List[dict]]:
    """z -> [{"track_id", "points"}] of the active (outside = 0) polygons on the evaluated planes, in XML order"""
    label = cell_label(st.xml)
    planes = set(st.evaluated)
    by_z: Dict[int, List[dict]] = defaultdict(list)
    for track in ET.parse(str(st.xml)).getroot().findall(".//track"):
        if track.get("label") != label:
            continue
        for poly in track.findall("polygon"):
            if poly.get("outside", "0") == "1":
                continue
            z = int(poly.get("frame")) + st.frame_to_z_offset
            if z not in planes:
                continue
            pts = parse_points(poly.get("points"))
            if len(pts) < 3:
                raise RuntimeError(f"{st.name}: degenerate polygon on Z{z}, track {track.get('id')}")
            by_z[z].append({"track_id": int(track.get("id")), "points": pts})
    return dict(sorted(by_z.items()))


def rasterize(points, h=IMAGE_HW[0], w=IMAGE_HW[1]) -> np.ndarray:
    canvas = Image.new("1", (int(w), int(h)), 0)
    ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in points], fill=1)
    return np.asarray(canvas, dtype=bool)


def gt_instances(st: Stack, categories: Optional[Dict] = None) -> List[Instance]:
    """GT cell-planes as instances (track_id = cell, category = per-plane crowding category if given)"""
    out = []
    for z, ps in gt_polygons(st).items():
        for gi, p in enumerate(ps):
            out.append(Instance.from_mask(rasterize(p["points"]), z=z, track_id=p["track_id"], gt_index=gi,
                                          category=(categories or {}).get((z, p["track_id"]))))
    return out


# ---------------------------------------------------------------------------------------------------------------- ignore regions
class IgnoreRegions:
    """Regions on two dev stacks (an aggregate of cells that cannot be annotated, and one cell under review).
    Evaluation: an instance with >= 50 % of its area inside its plane's region is not scored.
    Training (training=True): only the regions flagged use_in_training are loaded; crops touching them are redrawn.
    The file stores per (stack, plane) polygons with integer pixel vertices; the region is their cv2.fillPoly raster."""

    def __init__(self, path=None, training: bool = False):
        self.r = {}
        if path is None or not Path(path).is_file():
            return
        import cv2
        for rec in json.load(open(path))["regions"]:
            if training and not rec.get("use_in_training", False):
                continue
            full = np.zeros(IMAGE_HW, np.uint8)
            cv2.fillPoly(full, [np.asarray(p, np.int32).reshape(-1, 1, 2) for p in rec["polygons"]], 1)
            ys, xs = np.nonzero(full)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            self.r[(rec["stack"], int(rec["plane"]))] = ((x0, y0, x1, y1), full[y0:y1, x0:x1].astype(bool))

    def region(self, stack: str, z: int):
        """((x0, y0, x1, y1), mask) of the plane's region, or None"""
        return self.r.get((stack, int(z)))

    def inside_fraction(self, stack: str, inst) -> float:
        r = self.r.get((stack, int(inst.z)))
        if r is None:
            return 0.0
        (x0, y0, x1, y1), m = r
        ix0, iy0, ix1, iy1 = max(inst.x0, x0), max(inst.y0, y0), min(inst.x1, x1), min(inst.y1, y1)
        if ix0 >= ix1 or iy0 >= iy1:
            return 0.0
        a = inst.mask[iy0 - inst.y0:iy1 - inst.y0, ix0 - inst.x0:ix1 - inst.x0]
        return float((a & m[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]).sum()) / max(int(inst.mask.sum()), 1)

    def ignored(self, stack: str, inst, frac: float = 0.5) -> bool:
        return self.inside_fraction(stack, inst) >= frac

    def crop_overlaps(self, stack: str, z: int, x0: int, y0: int, x1: int, y1: int) -> bool:
        """True if the crop [x0, x1) x [y0, y1) touches the region of (stack, z)"""
        r = self.r.get((stack, int(z)))
        if r is None:
            return False
        (rx0, ry0, rx1, ry1), m = r
        ix0, iy0, ix1, iy1 = max(x0, rx0), max(y0, ry0), min(x1, rx1), min(y1, ry1)
        if ix0 >= ix1 or iy0 >= iy1:
            return False
        return bool(m[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0].any())
