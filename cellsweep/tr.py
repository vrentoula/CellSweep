"""TR: track refinement of the kept PT tracks, then the count.

Darkness hill: for every kept track, the darkness of the cell (1 - the background-normalised minimum of intensity profiles
across its major axis) is measured on every plane of the stack's full focal series, at the track's mask on its own planes
and at its extrapolated position elsewhere (clamped to 30 planes beyond the track). A Gaussian b + a exp(-(z - mu)^2 / 2
sigma^2) is fitted; the target planes are those where the Gaussian is >= 30 % of its peak.
On every target plane of the evaluated range the track gets a mask if it has none ("missing") or a better one if its mask is
weak (area < 0.7 x the track's median area, or IoU < 0.5 with the prior):
  prior   = the track's mask from the nearest plane, moved to this plane by the centroid drift of the track;
  link    = an instance on this plane that no kept track uses with IoU >= 0.5 with the prior, else
  re-read = Otsu threshold of the saved foreground probability inside the prior dilated by 6 px (the component with the
            largest overlap with the prior), accepted if IoU with the prior >= 0.4, area 0.7-2.4 x the median, IoU <= 0.6
            with every other kept track; a weak mask is replaced only if the new one agrees better with both neighbours.
Instances >= 70 % inside an added mask (and in no kept track) are removed. Then PT is re-run on the result (relink; the
score of a track counts its original instances, the fragment flag comes from the track they came from) and the filter is
applied again. The whole refinement repeats until no kept track changes (at most 5 passes). Count N = number of kept tracks.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares

from . import pt
from .utils import IMAGE_HW, Instance, centroid, clip_to_image, ikey, inside_frac, iou

STEP, TIP = 3, 2                       # profile spacing / end margin along the axis (px)
TT = np.arange(-12, 12.01, 0.5)        # samples across the axis (px)
CAP = 30                               # extrapolation clamp (planes beyond the track)


# ---------------------------------------------------------------------------------------------------------------- darkness hill
def axis_of(mask):
    ys, xs = np.nonzero(mask)
    p = np.stack([xs, ys], 1).astype(np.float32)
    c = p.mean(0)
    _, v = np.linalg.eigh(np.cov((p - c).T))
    u = v[:, 1]
    proj = (p - c) @ u
    return c, u, float(proj.max() - proj.min() + 1)


def _profiles(img, c, u, ss):
    n = np.array([-u[1], u[0]])
    a = np.arange(-2, 2.01, 1.0)
    S, T, A = np.meshgrid(ss, TT, a, indexing="ij")
    x = c[0] + (S + A) * u[0] + T * n[0]
    y = c[1] + (S + A) * u[1] + T * n[1]
    v = map_coordinates(img, [y, x], order=1, mode="nearest").mean(2)
    bg = np.median(np.concatenate([v[:, :6], v[:, -6:]], 1))
    return gaussian_filter1d(v / max(bg, 1.0), 2.0, axis=1)


def _min_darkness(P):
    mid = len(TT) // 2
    out = np.full(P.shape[0], np.nan)
    for i, p in enumerate(P):
        k0 = max(mid - 12, 0) + int(np.argmin(p[mid - 12:mid + 13]))
        out[i] = 1 - p[k0]
    return out


def darkness(img, c, u, L) -> float:
    half = int((L / 2 - TIP) // STEP) * STEP
    ss = np.arange(-half, half + 1, STEP, dtype=float) if half >= STEP else np.array([0.0])
    return float(np.nanmean(_min_darkness(_profiles(img, np.asarray(c, float), np.asarray(u, float), ss))))


def _geom(tr):
    zs = sorted(tr)
    g = {}
    for z in zs:
        i = tr[z]
        c, u, L = axis_of(i.mask)
        g[z] = (c + [i.x0, i.y0], u, L)
    ref = g[zs[len(zs) // 2]][1]
    g = {z: (c, u if u @ ref >= 0 else -u, L) for z, (c, u, L) in g.items()}

    def vel(sel):
        return np.zeros(2) if len(sel) < 2 else (g[sel[-1]][0] - g[sel[0]][0]) / max(sel[-1] - sel[0], 1)
    return g, vel(zs[:3]), vel(zs[-3:])


def _predict(g, v0, v1, z):
    zs = sorted(g)
    if z < zs[0]:
        c, u, L = g[zs[0]]
        return c + v0 * (z - zs[0]), u, L
    if z > zs[-1]:
        c, u, L = g[zs[-1]]
        return c + v1 * (z - zs[-1]), u, L
    near = min(zs, key=lambda q: abs(q - z))
    a = max([q for q in zs if q <= z], default=near)
    b = min([q for q in zs if q >= z], default=near)
    w = 0.0 if b == a else (z - a) / (b - a)
    return (1 - w) * g[a][0] + w * g[b][0], g[near][1], g[near][2]


def fit_hill(z, y):
    """Gaussian b + a exp(-(z - mu)^2 / 2 sig^2) on the darkness curve; None if < 5 finite points"""
    z, y = np.asarray(z, float), np.asarray(y, float)
    ok = np.isfinite(y)
    z, y = z[ok], y[ok]
    if len(z) < 5:
        return None
    ys = np.convolve(y, np.ones(3) / 3, mode="same")
    k = int(np.argmax(ys))
    b0 = float(np.percentile(y, 10))
    p0 = [min(max(b0, -0.09), 0.39), max(float(ys[k]) - b0, 1e-3), float(z[k]), 8.0]
    lo, hi = [-0.1, 0, z.min() - 15, 1.0], [0.4, 3, z.max() + 15, 25.0]
    p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    r = least_squares(lambda p: p[0] + p[1] * np.exp(-(z - p[2]) ** 2 / (2 * p[3] ** 2)) - y, p0, bounds=(lo, hi))
    b, a, mu, sig = r.x
    return {"b": b, "a": a, "mu": mu, "sig": sig}


def hill_value(f, z) -> float:
    return math.exp(-(z - f["mu"]) ** 2 / (2 * f["sig"] ** 2)) if f is not None else 0.0


class Hills:
    """darkness-hill fits of tracks over the full focal series (cached per track)"""

    def __init__(self, plane_paths: Dict[int, object]):
        self.paths = dict(sorted(plane_paths.items()))
        self.cache = {}

    def img(self, z):
        return cv2.imread(str(self.paths[z]), cv2.IMREAD_UNCHANGED).astype(np.float32)

    def compute(self, tracks: Dict[int, dict]) -> Dict[int, dict]:
        """{name: {z: Instance}} -> {name: fit or None}"""
        todo = {}
        for tr in tracks.values():
            k = tuple(sorted(ikey(i) for i in tr.values()))
            if k not in self.cache:
                todo[k] = _geom(tr)
        if todo:
            cur = {k: {} for k in todo}
            for z in self.paths:
                im = self.img(z)
                for k, (g, v0, v1) in todo.items():
                    zz = sorted(g)
                    c, u, L = g[z] if z in g else _predict(g, v0, v1, min(max(z, zz[0] - CAP), zz[-1] + CAP))
                    cur[k][z] = darkness(im, c, u, L)
            for k, cv in cur.items():
                self.cache[k] = fit_hill(list(cv), list(cv.values()))
        return {n: self.cache[tuple(sorted(ikey(i) for i in tr.values()))] for n, tr in tracks.items()}


# ---------------------------------------------------------------------------------------------------------------- priors / re-read
def area(i) -> int:
    return int(np.count_nonzero(i.mask))


def shifted(i, d):
    return Instance.from_mask(i.mask, z=i.z, x0=i.x0 + int(round(d[0])), y0=i.y0 + int(round(d[1])))


def _drift_position(c, zs, z):
    if zs[0] < z < zs[-1]:
        a = max(q for q in zs if q < z)
        b = min(q for q in zs if q > z)
        w = (z - a) / (b - a)
        return (1 - w) * c[a] + w * c[b]
    sel = zs[:3] if z < zs[0] else zs[-3:]
    v = (c[sel[-1]] - c[sel[0]]) / max(sel[-1] - sel[0], 1) if len(sel) >= 2 else np.zeros(2)
    near = zs[0] if z < zs[0] else zs[-1]
    return c[near] + v * (z - near)


def prior_missing(tr, z):
    """prior for a plane without a mask: the nearest plane's mask moved by the drift"""
    zs = sorted(tr)
    c = {q: centroid(tr[q]) for q in zs}
    zn = min(zs, key=lambda q: (abs(q - z), q))
    if zs[0] < z < zs[-1]:
        pos = _drift_position(c, zs, z)
    else:
        sel = zs[:3] if z < zs[0] else zs[-3:]
        v = (c[sel[-1]] - c[sel[0]]) / max(sel[-1] - sel[0], 1) if len(sel) >= 2 else np.zeros(2)
        pos = c[zn] + v * (z - zn)
    return shifted(tr[zn], pos - c[zn]), zn


def shift_to(tr, z, zn):
    """the track's mask on plane zn moved to plane z (drift from the track's other planes)"""
    others = {q: i for q, i in tr.items() if q != z}
    c = {q: centroid(i) for q, i in others.items()}
    return shifted(others[zn], _drift_position(c, sorted(c), z) - c[zn])


def reread(prob, x0, y0, prior, z, dilation):
    """Otsu inside the prior dilated by `dilation` px on a probability crop (x0, y0 = crop origin) -> Instance or None"""
    from skimage.filters import threshold_otsu
    H, W = prob.shape
    m = np.zeros((H, W), bool)
    ya, yb, xa, xb = max(prior.y0 - y0, 0), min(prior.y1 - y0, H), max(prior.x0 - x0, 0), min(prior.x1 - x0, W)
    if ya >= yb or xa >= xb:
        return None
    m[ya:yb, xa:xb] = prior.mask[ya - (prior.y0 - y0):yb - (prior.y0 - y0), xa - (prior.x0 - x0):xb - (prior.x0 - x0)]
    reg = ndi.binary_dilation(m, iterations=dilation)
    v = prob[reg]
    if v.size < 10 or v.max() - v.min() < 1e-3:
        return None
    lab, n = ndi.label((prob > threshold_otsu(v)) & reg)
    if not n:
        return None
    ov = ndi.sum(m, lab, index=np.arange(1, n + 1))
    if ov.max() <= 0:
        return None
    return Instance.from_mask(lab == int(np.argmax(ov)) + 1, z=z, x0=x0, y0=y0)


# ---------------------------------------------------------------------------------------------------------------- one pass
def refine_pass(D, hills: Hills, foreground: Callable[[int], np.ndarray], cfg: dict, rule):
    """one TR pass on the PT result D -> (kept tracks {id: {z: Instance}}, instances {z: [Instance]}, PT result after relink)"""
    T = cfg["refinement"]
    kept0 = pt.kept_tracks(D)
    fits = hills.compute(kept0)
    kept_keys = {ikey(i) for tr in kept0.values() for i in tr.values()}
    kept = {g: dict(tr) for g, tr in kept0.items()}
    preds = {z: list(D["preds"][z]) for z in D["planes"]}
    on = {z: {g: tr[z] for g, tr in kept.items() if z in tr} for z in D["planes"]}
    used, added = set(), set()
    for g, tr0 in sorted(kept0.items()):
        f = fits[g]
        med = float(np.median([area(i) for i in tr0.values()]))
        sc = float(np.median([i.score for i in tr0.values()]))
        good = {q: i for q, i in tr0.items() if area(i) >= T["weak_area"] * med}
        for z in D["planes"]:
            if not (f is not None and hill_value(f, z) >= T["hill"]):
                continue
            g_ex = {q: i for q, i in good.items() if q != z}
            if not g_ex:
                continue
            old = tr0.get(z)
            if old is not None:
                zn = min(g_ex, key=lambda q: (abs(q - z), q))
                prior = shift_to({**g_ex, z: old}, z, zn)
                if not (area(old) < T["weak_area"] * med or iou(old, prior) < T["agree_iou"]):
                    continue
            else:
                prior, _ = prior_missing(g_ex, z)
            prior.z = z
            others = [m for h, m in on[z].items() if h != g]
            new, how = None, None
            cand = [(iou(i, prior), i) for i in preds[z] if ikey(i) not in kept_keys and ikey(i) not in used]
            cand = [c for c in cand if c[0] >= T["agree_iou"]]
            if cand:
                new, how = max(cand, key=lambda c: c[0])[1], "linked"
                used.add(ikey(new))
            if new is None:
                pad = T["dilation_px"] + 4
                y0, x0 = max(prior.y0 - pad, 0), max(prior.x0 - pad, 0)
                new = reread(foreground(z)[y0:prior.y1 + pad, x0:prior.x1 + pad], x0, y0, prior, z, T["dilation_px"])
                how = "re-read"
                new = clip_to_image(new, z) if new is not None else None
                if new is None:
                    continue
                if iou(new, prior) < T["accept_prior_iou"]:
                    continue
                if not T["accept_area_range"][0] <= area(new) / med <= T["accept_area_range"][1]:
                    continue
                if max([iou(new, m) for m in others], default=0.0) > T["accept_max_overlap"]:
                    continue
            if old is not None and how != "linked":
                nbs = [q for q in (max([q for q in g_ex if q < z], default=None), min([q for q in g_ex if q > z], default=None)) if q is not None]
                refs = [shift_to({**g_ex, z: old}, z, q) for q in nbs]
                if not all(iou(new, r_) > iou(old, r_) for r_ in refs):
                    continue
            new.z, new.score = z, sc                 # a linked instance takes the track's median score (in place)
            kept[g][z] = new
            on[z][g] = new
            if old is not None:
                preds[z] = [i for i in preds[z] if ikey(i) != ikey(old)]
            if all(ikey(i) != ikey(new) for i in preds[z]):
                preds[z].append(new)
            added.add(ikey(new))
            gone = {ikey(i) for i in preds[z] if ikey(i) not in kept_keys and ikey(i) not in added and inside_frac(i, new) >= T["absorb_inside"]}
            if gone:
                preds[z] = [i for i in preds[z] if ikey(i) not in gone]
    fin, Dn = relink(D, preds, cfg, rule)
    return fin, {z: list(v) for z, v in Dn["preds"].items()}, Dn


def relink(D, preds, cfg, rule):
    """PT again on the refined instances; score and fragment flag of each new track from its original instances"""
    Dn = pt.build(preds, D["planes"], cfg, rule)
    orig = {ikey(i) for z in D["planes"] for i in D["preds"][z]}
    pre = {ikey(d.ref): int(t.tid) for t in D["tracks"] for d in t.dets}
    feats = {k: dict(v) for k, v in Dn["feats"].items()}
    for t in Dn["tracks"]:
        o = [d for d in t.dets if ikey(d.ref) in orig]
        if not o:
            continue
        feats[t.tid]["mean_score"] = float(np.nanmean([d.score for d in o]))
        src = max({pre[ikey(d.ref)] for d in o}, key=lambda p: sum(pre[ikey(d.ref)] == p for d in o))
        feats[t.tid]["fragment_of"] = D["feats"][src]["fragment_of"]
        feats[t.tid]["fragment_parent"] = D["feats"][src]["fragment_parent"]
    Dn = dict(Dn, feats=feats, dec=pt.decide(Dn["tracks"], feats, cfg, rule))
    return pt.kept_tracks(Dn), Dn


def keyset(F):
    return sorted(tuple(sorted((z, ikey(i)) for z, i in tr.items())) for tr in F.values())


def run(preds: Dict[int, list], planes: List[int], hills: Hills, foreground: Callable[[int], np.ndarray], cfg: dict):
    """PT + TR iterated. -> (kept tracks {id: {z: Instance}}, all instances {z: [Instance]}, passes used)"""
    kr = cfg["filter"]["keep_rule"]
    rule = pt.KeepRule(foreground, kr["min_mean"], kr["max_iou"]) if kr["enabled"] else None
    D = pt.build(preds, planes, cfg, rule)
    prev, used = None, 0
    for k in range(1, int(cfg["refinement"]["max_passes"]) + 1):
        if prev is not None:
            D = pt.build(prev[1], planes, cfg, rule)
        cur = refine_pass(D, hills, foreground, cfg, rule)
        if prev is not None and keyset(cur[0]) == keyset(prev[0]):
            return prev[0], prev[1], k - 1
        prev, used = cur, k
    return prev[0], prev[1], used
