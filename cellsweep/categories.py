"""Crowding category of every GT cell-plane and GT cell (vector geometry of the annotated polygons).

Per plane, two cells are
  overlapping  if their polygons intersect with area > 1e-8 px^2,
  touching     if their boundaries are <= 1 px apart,
  close        if their boundaries are <= w apart, w = median GT cell width of the stack
               (cell width = 2 x the largest interior distance of the polygon's raster mask).
Cells linked by any of these relations form groups; a cell in a group of >= 4 cells is "cluster". A cell-plane's category is
the first that applies of cluster, overlapping, touching, close, isolated. A cell's category is the most frequent category
over its planes (ties: cluster > overlapping > touching > close > isolated).
Category groups: Isolated = isolated; Close = close + touching; Overlapping = overlapping; Cluster = cluster.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

TOUCH_DISTANCE_PX = 1.0
CLUSTER_MIN_CELLS = 4
INTERSECTION_AREA_EPS = 1e-8
CATEGORIES = ["isolated", "close", "touching", "overlapping", "cluster"]
TIE_PRIORITY = ["cluster", "overlapping", "touching", "close", "isolated"]
CATEGORY_GROUPS = {"Isolated": ["isolated"], "Close": ["close", "touching"], "Overlapping": ["overlapping"], "Cluster": ["cluster"]}


def make_polygon(points) -> Polygon:
    poly = Polygon(points)
    if poly.is_empty:
        raise RuntimeError("empty polygon")
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.is_empty:
            raise RuntimeError("invalid polygon could not be repaired")
    return poly


def cell_width(points: np.ndarray) -> float:
    """2 x the maximum of the distance transform of the polygon's raster mask"""
    minx, maxx = int(math.floor(points[:, 0].min())) - 3, int(math.ceil(points[:, 0].max())) + 3
    miny, maxy = int(math.floor(points[:, 1].min())) - 3, int(math.ceil(points[:, 1].max())) + 3
    mask = np.zeros((maxy - miny + 1, maxx - minx + 1), np.uint8)
    shifted = points.copy()
    shifted[:, 0] -= minx
    shifted[:, 1] -= miny
    cv2.fillPoly(mask, [np.round(shifted).astype(np.int32).reshape(-1, 1, 2)], 1)
    return 2.0 * float(cv2.distanceTransform(mask, cv2.DIST_L2, 5).max())


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def classify_plane(polys: List[Polygon], close_threshold: float) -> List[str]:
    n = len(polys)
    ovl, tch, cls = [set() for _ in range(n)], [set() for _ in range(n)], [set() for _ in range(n)]
    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            b1, b2 = polys[i].bounds, polys[j].bounds
            if math.hypot(max(b1[0] - b2[2], b2[0] - b1[2], 0.0), max(b1[1] - b2[3], b2[1] - b1[3], 0.0)) > close_threshold:
                continue
            area = float(polys[i].intersection(polys[j]).area)
            dist = float(polys[i].distance(polys[j]))
            if area > INTERSECTION_AREA_EPS:
                ovl[i].add(j), ovl[j].add(i)
            elif dist <= TOUCH_DISTANCE_PX:
                tch[i].add(j), tch[j].add(i)
            elif dist > close_threshold:
                continue
            cls[i].add(j), cls[j].add(i)
            uf.union(i, j)
    size = Counter(uf.find(i) for i in range(n))
    out = []
    for i in range(n):
        if size[uf.find(i)] >= CLUSTER_MIN_CELLS:
            out.append("cluster")
        elif ovl[i]:
            out.append("overlapping")
        elif tch[i]:
            out.append("touching")
        elif cls[i]:
            out.append("close")
        else:
            out.append("isolated")
    return out


def classify_stack(polys_by_z: Dict[int, List[dict]]) -> Dict[Tuple[int, int], str]:
    """polys_by_z: z -> [{"track_id", "points" (n, 2)}] in XML order (evaluated planes only) -> {(z, track id): category}"""
    widths = [cell_width(np.asarray(p["points"], float)) for z in sorted(polys_by_z) for p in polys_by_z[z]]
    close = float(np.median(widths))
    cat = {}
    for z, ps in polys_by_z.items():
        shapes = [make_polygon(np.asarray(p["points"], float)) for p in ps]
        for p, c in zip(ps, classify_plane(shapes, close)):
            cat[(z, int(p["track_id"]))] = c
    return cat


def cell_category(per_plane: Iterable[Optional[str]]) -> Optional[str]:
    cats = [c for c in per_plane if c is not None]
    if not cats:
        return None
    cnt = Counter(cats)
    best = max(cnt.values())
    tied = [c for c, v in cnt.items() if v == best]
    for c in TIE_PRIORITY:
        if c in tied:
            return c
    return sorted(tied)[0]
