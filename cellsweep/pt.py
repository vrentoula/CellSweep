"""PT: plane tracking of the per-plane instances, and the track filter.

Tracker (detections = instance centroid, area, major-axis angle, objectness score):
  1. plane-to-plane linking: Hungarian assignment, cost = distance to the track's predicted position (constant velocity
     once a track has 2 points) + shape cost G x (w_area |log area ratio| + w_angle angle difference / 90 deg), gate G on
     the distance; a track stays open for up to max_gap missed planes (the most recently seen track is preferred);
  2. stitching: a track ending at z joins one starting within max_gap + 1 planes if the extrapolated positions are within G.
Filter: a track is removed if it is short (< L planes), small (mean area < a x the median instance area of the stack), a
fragment (on >= 50 % of its planes >= 50 % of its pixels lie inside a longer track's mask dilated by 2 px) or has a low
score (mean objectness < s).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .utils import iou, ikey

INF = 1e9


@dataclass
class Detection:
    z: int
    cx: float
    cy: float
    area: float
    angle: float                 # major-axis orientation, degrees in [0, 180)
    score: float
    ref: object = None           # the Instance


def detection(inst) -> Detection:
    ys, xs = np.nonzero(inst.mask)
    x, y = xs + inst.x0, ys + inst.y0
    cx, cy = float(x.mean()), float(y.mean())
    mu20, mu02, mu11 = ((x - cx) ** 2).mean(), ((y - cy) ** 2).mean(), ((x - cx) * (y - cy)).mean()
    angle = float(np.degrees(0.5 * np.arctan2(2 * mu11, mu20 - mu02)) % 180.0)
    return Detection(z=int(inst.z), cx=cx, cy=cy, area=float(len(x)), angle=angle, score=float(inst.score), ref=inst)


@dataclass
class TrackerConfig:
    gate_px: float
    max_gap: int = 2
    w_area: float = 1.0
    w_angle: float = 0.25
    offset_max_nn_px: float = 30.0


@dataclass
class Track:
    tid: int
    dets: List[Detection] = field(default_factory=list)
    pos: List[np.ndarray] = field(default_factory=list)       # plane-offset coordinates

    def velocity(self):
        if len(self.dets) < 2:
            return np.zeros(2)
        return (self.pos[-1] - self.pos[-2]) / max(self.dets[-1].z - self.dets[-2].z, 1)

    def predict(self, z):
        if len(self.dets) >= 2:
            return self.pos[-1] + self.velocity() * (z - self.dets[-1].z)
        return self.pos[-1]

    def predict_back(self, z):
        if len(self.dets) >= 2:
            v0 = (self.pos[1] - self.pos[0]) / max(self.dets[1].z - self.dets[0].z, 1)
            return self.pos[0] - v0 * (self.dets[0].z - z)
        return self.pos[0]


def _plane_offsets(dets_by_z, zs, max_nn):
    offset = {zs[0]: np.zeros(2)}
    for za, zb in zip(zs[:-1], zs[1:]):
        A = np.array([[d.cx, d.cy] for d in dets_by_z.get(za, [])]).reshape(-1, 2)
        B = np.array([[d.cx, d.cy] for d in dets_by_z.get(zb, [])]).reshape(-1, 2)
        shift = np.zeros(2)
        if len(A) and len(B):
            D = np.linalg.norm(B[:, None, :] - A[None, :, :], axis=2)
            j = D.argmin(axis=1)
            ok = D[np.arange(len(B)), j] <= max_nn
            if ok.sum():
                shift = np.median(B[ok] - A[j[ok]], axis=0)
        offset[zb] = offset[za] + shift
    return offset


def _shape_cost(tr: Track, d: Detection, cfg: TrackerConfig):
    last = tr.dets[-1]
    da = abs(np.log(max(d.area, 1.0) / max(last.area, 1.0)))
    dth = abs(d.angle - last.angle) % 180.0
    dth = min(dth, 180.0 - dth)
    return cfg.gate_px * (cfg.w_area * da + cfg.w_angle * dth / 90.0)


def run_tracker(detections: Sequence[Detection], planes: Sequence[int], cfg: TrackerConfig) -> List[Track]:
    zs = sorted(int(z) for z in planes)
    dets_by_z: Dict[int, List[Detection]] = {z: [] for z in zs}
    for d in detections:
        if d.z in dets_by_z:
            dets_by_z[d.z].append(d)
    offset = _plane_offsets(dets_by_z, zs, cfg.offset_max_nn_px)
    opos = lambda d: np.array([d.cx, d.cy]) - offset[d.z]  # noqa: E731
    tracks: List[Track] = []
    next_id = 0
    for z in zs:
        dets = dets_by_z[z]
        cand = [t for t in tracks if 0 < z - t.dets[-1].z <= cfg.max_gap + 1]
        assigned = set()
        if cand and dets:
            P = np.array([t.predict(z) for t in cand])
            X = np.array([opos(d) for d in dets])
            dist = np.linalg.norm(P[:, None, :] - X[None, :, :], axis=2)
            cost = dist.copy()
            for i, t in enumerate(cand):
                for j, d in enumerate(dets):
                    if dist[i, j] <= cfg.gate_px:
                        cost[i, j] += _shape_cost(t, d, cfg)
            recency = np.array([z - t.dets[-1].z - 1 for t in cand], float)[:, None] * 1e-3
            cost = np.where(dist <= cfg.gate_px, cost + recency, INF)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] >= INF:
                    continue
                cand[i].dets.append(dets[j])
                cand[i].pos.append(opos(dets[j]))
                assigned.add(j)
        for j, d in enumerate(dets):
            if j not in assigned:
                tracks.append(Track(next_id, [d], [opos(d)]))
                next_id += 1
    if cfg.max_gap > 0:                                   # stitching
        changed = True
        while changed:
            changed = False
            pairs = []
            for a in tracks:
                for b in tracks:
                    if a is b:
                        continue
                    gap = b.dets[0].z - a.dets[-1].z
                    if not (1 <= gap <= cfg.max_gap + 1):
                        continue
                    d = min(np.linalg.norm(a.predict(b.dets[0].z) - b.pos[0]), np.linalg.norm(b.predict_back(a.dets[-1].z) - a.pos[-1]))
                    if d <= cfg.gate_px:
                        pairs.append((a, b, d))
            if pairs:
                A = list({id(p[0]): p[0] for p in pairs}.values())
                B = list({id(p[1]): p[1] for p in pairs}.values())
                ia, ib = {id(t): k for k, t in enumerate(A)}, {id(t): k for k, t in enumerate(B)}
                M = np.full((len(A), len(B)), INF)
                for a, b, d in pairs:
                    M[ia[id(a)], ib[id(b)]] = d
                r, c = linear_sum_assignment(M)
                touched, absorbed = set(), set()
                for i, j in zip(r, c):
                    a, b = A[i], B[j]
                    if M[i, j] >= INF or a is b or id(a) in touched or id(b) in touched:
                        continue
                    a.dets += b.dets
                    a.pos += b.pos
                    touched |= {id(a), id(b)}
                    absorbed.add(id(b))
                    changed = True
                tracks = [t for t in tracks if id(t) not in absorbed]
    for k, t in enumerate(sorted(tracks, key=lambda t: (t.dets[0].z, t.dets[0].cx))):
        t.tid = k
    return tracks


# ---------------------------------------------------------------------------------------------------------------- filter
FRAG_DILATE_PX, FRAG_PIX_FRAC, FRAG_PLANE_FRAC = 2, 0.5, 0.5
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FRAG_DILATE_PX + 1, 2 * FRAG_DILATE_PX + 1))


def _frac_inside_dilated(t_inst, u_inst):
    pad = FRAG_DILATE_PX + 1
    if t_inst.x1 + pad < u_inst.x0 or u_inst.x1 + pad < t_inst.x0 or t_inst.y1 + pad < u_inst.y0 or u_inst.y1 + pad < t_inst.y0:
        return 0.0
    x0, y0 = min(t_inst.x0, u_inst.x0) - pad, min(t_inst.y0, u_inst.y0) - pad
    x1, y1 = max(t_inst.x1, u_inst.x1) + pad, max(t_inst.y1, u_inst.y1) + pad
    U = np.zeros((y1 - y0, x1 - x0), np.uint8)
    U[u_inst.y0 - y0:u_inst.y1 - y0, u_inst.x0 - x0:u_inst.x1 - x0] = u_inst.mask
    U = cv2.dilate(U, _KERNEL).astype(bool)
    T = U[t_inst.y0 - y0:t_inst.y1 - y0, t_inst.x0 - x0:t_inst.x1 - x0] & t_inst.mask
    return float(T.sum()) / max(t_inst.area, 1)


def track_features(tracks: List[Track]) -> Dict[int, dict]:
    by_tid = {t.tid: {d.z: d for d in t.dets} for t in tracks}
    lens = {t: len(v) for t, v in by_tid.items()}
    areas = [d.area for v in by_tid.values() for d in v.values()]
    med_area = float(np.median(areas)) if areas else np.nan
    by_z = defaultdict(list)
    for t, v in by_tid.items():
        for z, d in v.items():
            by_z[z].append((t, d))
    rows = {}
    for t, v in by_tid.items():
        zs = sorted(v)
        attach = Counter()
        for z in zs:
            for u, du in by_z[z]:
                if u != t and lens[u] > lens[t] and _frac_inside_dilated(v[z].ref, du.ref) >= FRAG_PIX_FRAC:
                    attach[u] += 1
        parent, n_att = attach.most_common(1)[0] if attach else (None, 0)
        is_frag = n_att >= FRAG_PLANE_FRAC * len(zs) and n_att > 0
        scores = [d.score for d in v.values()]
        rows[t] = {"length": len(zs), "mean_score": float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan,
                   "area_rel": float(np.mean([d.area for d in v.values()])) / med_area,
                   "fragment_of": is_frag, "fragment_parent": parent if is_frag else None}
    return rows


def filter_decisions(feats: Dict[int, dict], L: int, a: float, s: float):
    """track id -> (kept, reason)"""
    out = {}
    for t, f in feats.items():
        why = []
        if f["length"] < L:
            why.append(f"short ({f['length']} < L={int(L)})")
        if f["area_rel"] < a:
            why.append(f"small (area_rel {f['area_rel']:.2f} < {a})")
        if f["fragment_of"]:
            why.append(f"fragment of track {f['fragment_parent']}")
        if not (f["mean_score"] >= s):
            why.append(f"low score ({f['mean_score']:.2f} < {s})")
        out[t] = (not why, "; ".join(why))
    return out


class KeepRule:
    def __init__(self, foreground: Callable[[int], np.ndarray], fg: float, iou_max: float):
        self.foreground, self.fg, self.iou_max = foreground, fg, iou_max
        self._cache = {}

    def mean_fg(self, i) -> float:
        k = ikey(i)
        if k not in self._cache:
            f = self.foreground(int(i.z))[i.y0:i.y1, i.x0:i.x1]
            m = i.mask.astype(bool)[:f.shape[0], :f.shape[1]]
            self._cache[k] = float(f[m].mean()) if m.any() else 0.0
        return self._cache[k]

    def apply(self, tracks: List[Track], dec):
        tr = {int(t.tid): {d.z: d for d in t.dets} for t in tracks}
        if {int(t) for t in dec} != set(tr):
            return dec
        kept = {int(t) for t, (k, _) in dec.items() if k}
        out = dict(dec)
        for t0, (k, why) in dec.items():
            t = int(t0)
            if k or any(not w.startswith("low score") for w in why.split("; ")):
                continue
            dd = tr[t]
            if np.mean([self.mean_fg(d.ref) for d in dd.values()]) < self.fg:
                continue
            if any(iou(dd[z].ref, tr[u][z].ref) >= self.iou_max for u in kept if u != t for z in dd if z in tr[u]):
                continue
            out[t0] = (True, "")
        return out


def build(preds: Dict[int, list], planes: Sequence[int], cfg: dict, rule: Optional[KeepRule]):
    """PT on the instances of the planes: -> {"planes", "preds", "tracks", "feats", "dec"}"""
    dets = [detection(p) for z in planes for p in preds[z]]
    tracks = run_tracker(dets, list(planes), tracker_config(cfg))
    feats = track_features(tracks)
    dec = decide(tracks, feats, cfg, rule)
    return {"planes": list(planes), "preds": preds, "tracks": tracks, "feats": feats, "dec": dec}


def decide(tracks, feats, cfg, rule):
    f = cfg["filter"]
    dec = filter_decisions(feats, f["min_length"], f["min_area_rel"], f["min_score"])
    return rule.apply(tracks, dec) if rule is not None else dec


def tracker_config(cfg: dict) -> TrackerConfig:
    t = cfg["tracker"]
    return TrackerConfig(gate_px=float(t["gate_px"]), max_gap=int(t["max_gap"]), w_area=float(t["shape_cost_area"]),
                         w_angle=float(t["shape_cost_angle"]), offset_max_nn_px=float(t["offset_max_nn_px"]))


def kept_tracks(D) -> Dict[int, dict]:
    """{track id: {z: Instance}} of the tracks the filter keeps"""
    return {int(t.tid): {d.z: d.ref for d in t.dets} for t in D["tracks"] if D["dec"][t.tid][0]}
