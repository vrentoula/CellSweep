"""Evaluation: per-plane segmentation, cell tracking (Cell Tracking Challenge and TrackEval metrics) and the count.

Segmentation (every saved instance of a plane):
  F1 at IoU t = 0.50, 0.55, ..., 0.95: greedy one-to-one matching (pairs with IoU >= t, highest IoU first). An unmatched
  instance is an FP of the category of the GT cell it overlaps most (else background).
  SEG (CTC): mean over GT cell-planes of the IoU with the instance covering > 50 % of the GT mask (0 if none).
Tracking (the kept tracks): label images in CTC format (larger masks painted first; a track with a gap = consecutive
  tracklets, each the parent of the next); py-ctcmetrics gives TRA, DET, LNK, CT and TF. CT counts tracklets:
  CT = 2 T_rc / (T_r + T_c) (CT TP = T_rc, FN = T_r - T_rc, FP = T_c - T_rc). HOTA (alpha 0.05-0.95), CLEAR and Identity
  (IoU 0.5) follow TrackEval on mask IoU, from per-cell / per-track contributions so that they can be pooled over stacks and
  split by category. Mostly tracked / partially / lost: share of a cell's planes matched in CLEAR >= 80 % / 20-80 % / < 20 %.
  A predicted track's category = that of the GT cell it overlaps most, else background.
Count: dN = kept tracks - GT cells.
Ignore regions (dev only): GT cell-planes and instances >= 50 % inside are not scored; a kept track's instances inside are
  dropped from the tracking evaluation, and a track with >= half of its instances inside is not counted.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .categories import CATEGORIES, CATEGORY_GROUPS
from .utils import IMAGE_HW, Instance, intersection

THRS = [round(0.5 + 0.05 * k, 2) for k in range(10)]
ALPHAS = np.arange(0.05, 0.99, 0.05)
EPS = np.finfo("float").eps
FRAC = 0.5


def _centre(g):
    ys, xs = np.nonzero(g.mask)
    return float(xs.mean() + g.x0), float(ys.mean() + g.y0)


# ---------------------------------------------------------------------------------------------------------------- per plane
def match_masks(preds, gts, threshold):
    """greedy one-to-one matching: pairs with IoU >= threshold, highest IoU first (ties: lower pred, then GT index)"""
    if not preds or not gts:
        return []
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if p.x1 <= g.x0 or g.x1 <= p.x0 or p.y1 <= g.y0 or g.y1 <= p.y0:
                continue
            it = intersection(p, g)
            union = p.area + g.area - it
            v = float(it / union) if union > 0 else 0.0
            if v >= float(threshold):
                pairs.append((v, i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p, used_g, out = set(), set(), []
    for v, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j, v))
    return out


def _overlap_matrix(preds, gts):
    inter = np.zeros((len(preds), len(gts)), dtype=np.int64)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if not (p.x1 <= g.x0 or g.x1 <= p.x0 or p.y1 <= g.y0 or g.y1 <= p.y0):
                inter[i, j] = intersection(p, g)
    return inter


def plane_records(preds, gts, thr):
    """TP / FN per GT cell-plane and the FP instances (with the category of the GT they overlap most) at one threshold"""
    matched = match_masks(preds, gts, thr)
    p2g = {i: j for i, j, _ in matched}
    g2p = {j: i for i, j, _ in matched}
    inter = _overlap_matrix(preds, gts)
    out = [{"kind": "gt", "gj": j, "tp": j in g2p} for j in range(len(gts))]
    for i in range(len(preds)):
        if i in p2g:
            continue
        if not len(gts) or inter[i].max() == 0:
            out.append({"kind": "fp", "pi": i, "gj": None, "cat": "background"})
        else:
            j = int(np.argmax(inter[i]))
            out.append({"kind": "fp", "pi": i, "gj": j, "cat": gts[j].category})
    return out


def seg_stack(stack, planes, preds, gt, cell_cat, ignore=None):
    """per GT cell-plane rows and per FP-instance rows (tp / fp at every threshold, SEG IoU, DET pieces)"""
    ign = (lambda i: ignore.ignored(stack, i)) if ignore is not None else (lambda i: False)
    gt = [g for g in gt if not ign(g)]
    gtz = defaultdict(list)
    for g in gt:
        if g.z in set(planes):
            gtz[g.z].append(g)
    stack_c = defaultdict(list)
    for g in gt:
        stack_c[int(g.track_id)].append(_centre(g))
    stack_c = {k: tuple(np.mean(v, axis=0)) for k, v in stack_c.items()}
    gt_rows, fp_rows = [], []
    for z in planes:
        pz, sc = [p for p in preds[z] if not ign(p)], gtz.get(z, [])
        cen = {j: _centre(g) for j, g in enumerate(sc)}
        cov = np.array([[intersection(p, g) / max(g.area, 1) for g in sc] for p in pz]) if pz and sc else np.zeros((len(pz), len(sc)))
        seg_iou = {}
        for j, g in enumerate(sc):
            c = np.flatnonzero(cov[:, j] > 0.5) if len(pz) else []
            if len(c):
                i = int(c[np.argmax(cov[c, j])])
                it = intersection(pz[i], g)
                seg_iou[j] = (it / (pz[i].area + g.area - it), i)
        used = defaultdict(int)
        for _, (_, i) in seg_iou.items():
            used[i] += 1
        rec, fps = {}, {}
        for t in THRS:
            for r in plane_records(pz, sc, t):
                if r["kind"] == "gt":
                    rec.setdefault(r["gj"], {})[t] = bool(r["tp"])
                    continue
                p = pz[r["pi"]]
                if r["gj"] is not None:
                    cell = int(sc[r["gj"]].track_id)
                elif sc:
                    c0 = _centre(p)
                    cell = int(sc[min(cen, key=lambda j: (cen[j][0] - c0[0]) ** 2 + (cen[j][1] - c0[1]) ** 2)].track_id)
                else:
                    c0 = _centre(p)
                    cell = min(stack_c, key=lambda j: (stack_c[j][0] - c0[0]) ** 2 + (stack_c[j][1] - c0[1]) ** 2)
                fps.setdefault(r["pi"], {"stack": stack, "z": z, "category": r["cat"], "cell": cell})[t] = True
        for j, g in enumerate(sc):
            gt_rows.append({"stack": stack, "z": z, "cell": int(g.track_id), "category": g.category,
                            "cell_category": cell_cat.get(int(g.track_id)), "seg_iou": seg_iou.get(j, (0.0, None))[0],
                            "det_fn": j not in seg_iou, **{f"tp{t:.2f}": rec[j][t] for t in THRS}})
        for i, f in fps.items():
            fp_rows.append({**{k: f[k] for k in ("stack", "z", "category", "cell")}, **{f"fp{t:.2f}": bool(f.get(t, False)) for t in THRS},
                            "det_fp": used.get(i, 0) == 0, "det_ns": max(used.get(i, 0) - 1, 0)})
        for i in range(len(pz)):                          # DET FP / NS of instances that are a TP at every threshold
            if i not in fps and used.get(i, 0) != 1:
                j = int(np.argmax(cov[i])) if sc and cov[i].max() > 0 else None
                fp_rows.append({"stack": stack, "z": z, "category": sc[j].category if j is not None else "background",
                                "cell": int(sc[j].track_id) if j is not None else None, **{f"fp{t:.2f}": False for t in THRS},
                                "det_fp": used.get(i, 0) == 0, "det_ns": max(used.get(i, 0) - 1, 0)})
    return gt_rows, fp_rows


# ---------------------------------------------------------------------------------------------------------------- CTC format
def _paint(insts):
    lab = np.zeros(IMAGE_HW, np.uint16)
    for label, ins in sorted(insts, key=lambda li: -li[1].area):
        lab[ins.y0:ins.y1, ins.x0:ins.x1][ins.mask] = label
    return lab


def _segments(tracks, planes):
    out, nxt = {}, 1
    for t in sorted(tracks):
        zs = sorted(z for z in tracks[t] if z in planes)
        if not zs:
            continue
        runs, cur = [], [zs[0]]
        for z in zs[1:]:
            if z == cur[-1] + 1:
                cur.append(z)
            else:
                runs.append(cur)
                cur = [z]
        runs.append(cur)
        parent = 0
        for r in runs:
            out[nxt] = (t, r, parent)
            parent = nxt
            nxt += 1
    return out


def to_ctc(planes, tracks):
    """{track: {z: Instance}} -> label images (one per plane) and the track table (label, first, last, parent)"""
    segs = _segments(tracks, set(planes))
    t0 = planes[0]
    present = defaultdict(set)
    imgs = []
    for z in planes:
        insts = [(lab, tracks[t][z]) for lab, (t, zs, _) in segs.items() if z in zs]
        img = _paint(insts)
        vis = set(np.unique(img)) - {0}
        for lab, _ in insts:
            if lab in vis:
                present[lab].add(z)
        imgs.append(img)
    rows = []
    for lab, (t, zs, parent) in segs.items():
        zz = sorted(present[lab])
        if not zz:
            continue
        assert zz == list(range(zz[0], zz[-1] + 1)), f"label {lab}: hidden in the middle of its segment"
        rows.append([lab, zz[0] - t0, zz[-1] - t0, parent if parent in present and present[parent] else 0])
    return imgs, np.array(rows, int).reshape(-1, 4)


def _match_arrays(ref, comp):
    """CTC rule: a result label matches a reference label if it covers > 50 % of it"""
    lr, lc = np.unique(ref), np.unique(comp)
    lr, lc = lr[lr != 0], lc[lc != 0]
    if not len(lc):
        return lr.tolist(), [], [], [], []
    m = (ref > 0) & (comp > 0)
    a, b = ref[m].astype(np.int64), comp[m].astype(np.int64)
    key, cnt = np.unique(a * 100000 + b, return_counts=True)
    ra = dict(zip(*np.unique(ref[ref > 0], return_counts=True)))
    ca = dict(zip(*np.unique(comp[comp > 0], return_counts=True)))
    mr, mc, ious = [], [], []
    for k, n in zip(key, cnt):
        r, c = int(k // 100000), int(k % 100000)
        if n / ra[r] > 0.5:
            mr.append(r)
            mc.append(c)
            ious.append(n / (ra[r] + ca[c] - n))
    order = np.lexsort((mc, mr))
    return lr.tolist(), lc.tolist(), [mr[i] for i in order], [mc[i] for i in order], [ious[i] for i in order]


def ctc_eval(gimgs, gtr, rimgs, rtr, keep_ref=None, keep_comp=None):
    """py-ctcmetrics TRA / DET / LNK / CT / TF (+ AOGM parts) on label images; keep_*: label subsets"""
    from ctc_metrics.scripts.evaluate import calculate_metrics
    if keep_ref is not None:
        kr, kc = np.array(sorted(keep_ref), int), np.array(sorted(keep_comp), int)
        gimgs = [np.where(np.isin(g, kr), g, 0) for g in gimgs]
        rimgs = [np.where(np.isin(r, kc), r, 0) for r in rimgs]
        gtr, rtr = gtr[np.isin(gtr[:, 0], kr)], rtr[np.isin(rtr[:, 0], kc)]
    if not len(rtr):
        v = int(sum(int((g == l).any()) for g in gimgs for l in gtr[:, 0]))
        e = int(sum(r[2] - r[1] for r in gtr) + sum(1 for r in gtr if r[3] in set(gtr[:, 0])))
        a0 = 10 * v + 1.5 * e
        return {"TRA": 0.0, "DET": 0.0, "LNK": 0.0 if e else np.nan, "CT": 0.0, "TF": 0.0, "AOGM": a0, "AOGM_0": a0, "AOGM_NS": 0,
                "AOGM_FN": v, "AOGM_FP": 0, "AOGM_ED": 0, "AOGM_EA": e, "AOGM_EC": 0}, None
    traj = {k: [] for k in ("labels_ref", "labels_comp", "mapped_ref", "mapped_comp", "ious")}
    for g, r in zip(gimgs, rimgs):
        for k, v in zip(traj, _match_arrays(g, r)):
            traj[k].append(v)
    res = calculate_metrics(rtr.copy(), gtr.copy(), traj, {}, metrics=["TRA", "DET", "LNK", "CT", "TF"], is_valid=True)
    return res, traj


def ct_tf_per_ref(gtr, rtr, traj):
    """per GT tracklet: complete (CT rule) and track fraction (TF rule), as py-ctcmetrics"""
    from ctc_metrics.utils.representations import assign_comp_to_ref
    asg = assign_comp_to_ref(traj["labels_ref"], traj["mapped_ref"], traj["mapped_comp"])
    complete = {int(k): 0 for k in gtr[:, 0]}
    for k, v in asg.items():
        s0, e0 = gtr[gtr[:, 0] == k][0, 1], gtr[gtr[:, 0] == k][0, 2]
        lab = np.unique(v[~np.isnan(v)])
        if len(lab) > 1 or lab[0] == 0:
            continue
        q = rtr[rtr[:, 0] == lab[0]]
        if q[0, 1] == s0 and q[0, 2] == e0:
            complete[int(k)] = 1
    comp_fr = {}
    for k, v in asg.items():
        s0, e0 = gtr[gtr[:, 0] == k][0, 1], gtr[gtr[:, 0] == k][0, 2]
        length = int(e0 - s0 + 1)
        arr = v[s0:e0 + 1]
        lab = np.unique(arr)
        if len(lab) == 1 and lab[0] == 0:
            continue
        n, last = 0, 0
        for i in arr:
            if last != i or i == 0:
                n = 0
            if i > 0:
                n += 1
                comp_fr.setdefault(i, {})
                comp_fr[i][k] = max(comp_fr[i].get(k, 0), n / length)
            last = i
    tfs = {int(k): 0.0 for k in gtr[:, 0]}
    for _, v in sorted(comp_fr.items()):
        for k2, v2 in sorted(v.items()):
            if tfs[int(k2)] == 1:
                continue
            if v2 > tfs[int(k2)]:
                tfs[int(k2)] = v2
            if v2 == 1:
                break
    return complete, tfs


def rebuild_tracks(rimgs, rtr, planes, preds):
    """the kept tracks as scored: each label region of the result images -> the saved instance containing it (>= 95 % of the
    region inside; the highest IoU among those), else the region itself"""
    parent = {int(l): int(p) for l, _, _, p in rtr}
    root = {}
    for l in parent:
        r = l
        while parent.get(r, 0):
            r = parent[r]
        root[l] = r
    tracks = defaultdict(dict)
    for k, img in enumerate(rimgs):
        z = planes[k]
        labs = np.unique(img)
        for l in labs[labs != 0]:
            ys, xs = np.nonzero(img == l)
            best, bi = None, 0.0
            for ins in preds[z]:
                if ins.x0 <= xs.max() and xs.min() < ins.x1 and ins.y0 <= ys.max() and ys.min() < ins.y1:
                    inside = (ys >= ins.y0) & (ys < ins.y1) & (xs >= ins.x0) & (xs < ins.x1)
                    o = int(ins.mask[ys[inside] - ins.y0, xs[inside] - ins.x0].sum())
                    v = o / (int(ins.mask.sum()) + len(ys) - o)
                    if o >= 0.95 * len(ys) and v > bi:
                        best, bi = ins, v
            if best is None:
                y0, x0 = ys.min(), xs.min()
                m = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), bool)
                m[ys - y0, xs - x0] = True
                best = Instance(z=z, track_id=-1, x0=int(x0), y0=int(y0), x1=int(xs.max() + 1), y1=int(ys.max() + 1), mask=m)
            tracks[root[int(l)]][z] = best
    return dict(tracks)


# ---------------------------------------------------------------------------------------------------------------- TrackEval
def _ious(P, G):
    inter = np.zeros((len(P), len(G)))
    for i, p in enumerate(P):
        for j, g in enumerate(G):
            inter[i, j] = intersection(p, g)
    pa = np.array([p.area for p in P], float)[:, None]
    ga = np.array([g.area for g in G], float)[None, :]
    return inter / np.maximum(pa + ga - inter, 1) if inter.size else inter


def trackeval_data(planes, pred_tracks, gt_tracks):
    gmap = {g: k for k, g in enumerate(sorted(gt_tracks))}
    pmap = {t: k for k, t in enumerate(sorted(pred_tracks))}
    data = {"num_timesteps": len(planes), "num_gt_ids": len(gmap), "num_tracker_ids": len(pmap),
            "gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for z in planes:
        G = [(g, tr[z]) for g, tr in gt_tracks.items() if z in tr]
        P = [(t, tr[z]) for t, tr in pred_tracks.items() if z in tr]
        iou = _ious([p for _, p in P], [g for _, g in G])
        data["gt_ids"].append(np.array([gmap[g] for g, _ in G], int))
        data["tracker_ids"].append(np.array([pmap[t] for t, _ in P], int))
        data["similarity_scores"].append(iou.T if iou.size else np.zeros((len(G), len(P))))
    return data


def te_mirror(data, gt_keys, pr_keys):
    """per GT cell / per track contributions to HOTA, CLEAR (0.5) and Identity (0.5), as TrackEval's eval_sequence"""
    ng, nt = data["num_gt_ids"], data["num_tracker_ids"]
    A = len(ALPHAS)
    g_tp, g_fn, g_ass = np.zeros((A, ng)), np.zeros((A, ng)), np.zeros((A, ng))
    p_fp = np.zeros((A, nt))
    pot = np.zeros((ng, nt))
    gcnt, tcnt = np.zeros((ng, 1)), np.zeros((1, nt))
    for gi, ti, sim in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        den = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
        si = np.zeros_like(sim)
        mk = den > 0 + EPS
        si[mk] = sim[mk] / den[mk]
        pot[gi[:, None], ti[None, :]] += si
        gcnt[gi] += 1
        tcnt[0, ti] += 1
    gas = pot / (gcnt + tcnt - pot) if ng and nt else pot
    mc = [np.zeros((ng, nt)) for _ in ALPHAS]
    for gi, ti, sim in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        if len(gi) == 0:
            p_fp[:, ti] += 1
            continue
        if len(ti) == 0:
            g_fn[:, gi] += 1
            continue
        rr, cc = linear_sum_assignment(-(gas[gi[:, None], ti[None, :]] * sim))
        for a, al in enumerate(ALPHAS):
            ok = sim[rr, cc] >= al - EPS
            r_, c_ = rr[ok], cc[ok]
            g_tp[a, gi[r_]] += 1
            g_fn[a, gi[np.setdiff1d(np.arange(len(gi)), r_)]] += 1
            p_fp[a, ti[np.setdiff1d(np.arange(len(ti)), c_)]] += 1
            mc[a][gi[r_], ti[c_]] += 1
    for a in range(A):
        g_ass[a] = (mc[a] * (mc[a] / np.maximum(1, gcnt + tcnt - mc[a]))).sum(1)
    thr = 0.5                                                     # CLEAR
    c_tp, c_fn, c_idsw, c_fp = np.zeros(ng), np.zeros(ng), np.zeros(ng), np.zeros(nt)
    gidc, gmat = np.zeros(ng), np.zeros(ng)
    prev, prev_t = np.full(ng, np.nan), np.full(ng, np.nan)
    for gi, ti, sim in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        if len(gi) == 0:
            c_fp[ti] += 1
            continue
        if len(ti) == 0:
            c_fn[gi] += 1
            gidc[gi] += 1
            continue
        sc = 1000 * (ti[None, :] == prev_t[gi[:, None]]) + sim
        sc[sim < thr - EPS] = 0
        rr, cc = linear_sum_assignment(-sc)
        ok = sc[rr, cc] > 0 + EPS
        rr, cc = rr[ok], cc[ok]
        mg, mt = gi[rr], ti[cc]
        pm = prev[mg]
        sw = (~np.isnan(pm)) & (mt != pm)
        c_idsw[mg[sw]] += 1
        gidc[gi] += 1
        gmat[mg] += 1
        prev[mg] = mt
        prev_t[:] = np.nan
        prev_t[mg] = mt
        c_tp[mg] += 1
        c_fn[np.setdiff1d(gi, mg)] += 1
        c_fp[np.setdiff1d(ti, mt)] += 1
    potm = np.zeros((ng, nt))                                     # Identity
    gc, tc = np.zeros(ng), np.zeros(nt)
    for gi, ti, sim in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        a_, b_ = np.nonzero(sim >= thr)
        potm[gi[a_], ti[b_]] += 1
        gc[gi] += 1
        tc[ti] += 1
    fp_m, fn_m = np.zeros((ng + nt, ng + nt)), np.zeros((ng + nt, ng + nt))
    fp_m[ng:, :nt] = 1e10
    fn_m[:ng, nt:] = 1e10
    for g in range(ng):
        fn_m[g, :nt] = gc[g]
        fn_m[g, nt + g] = gc[g]
    for t in range(nt):
        fp_m[:ng, t] = tc[t]
        fp_m[t + ng, t] = tc[t]
    fn_m[:ng, :nt] -= potm
    fp_m[:ng, :nt] -= potm
    rr, cc = linear_sum_assignment(fn_m + fp_m)
    i_tp, i_fn, i_fp = np.zeros(ng), gc.copy(), tc.copy()
    for r, c in zip(rr, cc):
        if r < ng and c < nt:
            i_tp[r] = potm[r, c]
            i_fn[r] = gc[r] - potm[r, c]
            i_fp[c] = tc[c] - potm[r, c]
    per_gt = {k: {"hota_tp": g_tp[:, i], "hota_fn": g_fn[:, i], "hota_ass": g_ass[:, i], "clr_tp": c_tp[i], "clr_fn": c_fn[i],
                  "idsw": c_idsw[i], "frac": gmat[i] / gidc[i] if gidc[i] else 0.0, "idtp": i_tp[i], "idfn": i_fn[i], "dets": gc[i]}
              for i, k in enumerate(gt_keys)}
    per_pr = {k: {"hota_fp": p_fp[:, j], "clr_fp": c_fp[j], "idfp": i_fp[j], "dets": tc[j]} for j, k in enumerate(pr_keys)}
    return per_gt, per_pr


def scores(G, P):
    """HOTA / IDF1 / MOTA / mostly tracked from summed per-id contributions (any subset)"""
    tp = sum((g["hota_tp"] for g in G), np.zeros(len(ALPHAS)))
    fn = sum((g["hota_fn"] for g in G), np.zeros(len(ALPHAS)))
    fp = sum((p["hota_fp"] for p in P), np.zeros(len(ALPHAS)))
    ass = sum((g["hota_ass"] for g in G), np.zeros(len(ALPHAS)))
    deta = tp / np.maximum(1, tp + fn + fp)
    assa = ass / np.maximum(1, tp)
    idtp, idfn, idfp = sum(g["idtp"] for g in G), sum(g["idfn"] for g in G), sum(p["idfp"] for p in P)
    cfn, cfp, sw = sum(g["clr_fn"] for g in G), sum(p["clr_fp"] for p in P), sum(g["idsw"] for g in G)
    ndet = sum(g["dets"] for g in G)
    fr = np.array([g["frac"] for g in G])
    return {"HOTA": float(np.sqrt(deta * assa).mean()), "DetA": float(deta.mean()), "AssA": float(assa.mean()),
            "IDF1": 2 * idtp / max(2 * idtp + idfp + idfn, 1), "MOTA": 1 - (cfn + cfp + sw) / max(ndet, 1) if ndet else np.nan,
            "ID switches": int(sw), "mostly tracked": int((fr >= 0.8).sum()), "partially tracked": int(((fr >= 0.2) & (fr < 0.8)).sum()),
            "mostly lost": int((fr < 0.2).sum())}


# ---------------------------------------------------------------------------------------------------------------- one stack
def track_stack(stack, planes, preds, kept, gt_tracks, cell_cat, ignore=None):
    """kept {track: {z: Instance}}, gt_tracks {cell: {z: Instance}} (ignored cell-planes already removed)"""
    ign = (lambda i: ignore.ignored(stack, i)) if ignore is not None else (lambda i: False)
    pred_tracks = {}
    for t, tr in kept.items():
        inst = {z: i for z, i in tr.items() if not ign(i)}
        if inst:
            pred_tracks[int(t)] = inst
    counted = {int(t) for t, tr in kept.items() if sum(ign(i) for i in tr.values()) < 0.5 * len(tr)}
    gimgs, gtr = to_ctc(planes, gt_tracks)
    rimgs, rtr = to_ctc(planes, pred_tracks)
    tracks = rebuild_tracks(rimgs, rtr, planes, preds)
    glab = {}
    for k, img in enumerate(gimgs):
        z = planes[k]
        for l in np.unique(img)[1:]:
            ys, xs = np.nonzero(img == int(l))
            best = max(((sum(1 for y, x in zip(ys[::7], xs[::7]) if g.y0 <= y < g.y1 and g.x0 <= x < g.x1 and g.mask[y - g.y0, x - g.x0]), c)
                        for c, tr in gt_tracks.items() if z in tr for g in [tr[z]]), default=(0, None))
            glab.setdefault(int(l), best[1])
    parent = {int(l): int(p) for l, _, _, p in rtr}
    root = {}
    for l in parent:
        r = l
        while parent.get(r, 0):
            r = parent[r]
        root[l] = r
    gcen = {c: tuple(np.mean([_centre(i) for i in tr.values()], axis=0)) for c, tr in gt_tracks.items()}
    tcat, tcell = {}, {}
    for t, tr in tracks.items():
        ov = defaultdict(int)
        for z, i in tr.items():
            for c, g in gt_tracks.items():
                if z in g:
                    ov[c] += intersection(i, g[z])
        if ov and max(ov.values()) > 0:
            c = max(ov, key=ov.get)
            tcat[t], tcell[t] = cell_cat[c], c
        else:
            c0 = tuple(np.mean([_centre(i) for i in tr.values()], axis=0))
            tcat[t], tcell[t] = "background", min(gcen, key=lambda c: (gcen[c][0] - c0[0]) ** 2 + (gcen[c][1] - c0[1]) ** 2)
    res_all, traj = ctc_eval(gimgs, gtr, rimgs, rtr)
    ctc = [{"stack": stack, "category": "ALL", **res_all}]
    comp, tfs = ct_tf_per_ref(gtr, rtr, traj)
    for cat in CATEGORIES + ["background"]:
        kr = [l for l, c in glab.items() if c is not None and cell_cat[c] == cat]
        kc = [l for l in parent if tcat.get(root[l]) == cat]
        if not kr and not kc:
            continue
        r_ = ctc_eval(gimgs, gtr, rimgs, rtr, kr, kc)[0] if kr else \
            {"AOGM_FP": float(sum(int((img == l).any()) for img in rimgs for l in kc))}
        ctc.append({"stack": stack, "category": cat, **r_})
    d = trackeval_data(planes, tracks, gt_tracks)
    gk, pk = sorted(gt_tracks), sorted(tracks)
    pg, pp = te_mirror(d, gk, pk)
    cells = []
    for c in gk:
        labs = [l for l, cc in glab.items() if cc == c]
        cells.append({"stack": stack, "cell": c, "category": cell_cat[c], "planes": len(gt_tracks[c]), "gt_tracklets": len(labs),
                      "ct_complete": sum(comp.get(l, 0) for l in labs), "tf": max([tfs.get(l, 0.0) for l in labs], default=0.0), **pg[c]})
    trk = [{"stack": stack, "track": t, "category": tcat[t], "cell": tcell[t], "planes": len(tracks[t]),
            "tracklets": sum(1 for l in parent if root[l] == t), **pp[t]} for t in pk]
    return {"ctc": ctc, "cells": cells, "tracks": trk, "kept_tracks": len(counted)}


# ---------------------------------------------------------------------------------------------------------------- pooled
def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan


def seg_metrics(g: pd.DataFrame, f: pd.DataFrame) -> dict:
    out = {}
    for t in THRS:
        tp, fn, fp = int(g[f"tp{t:.2f}"].sum()), int((~g[f"tp{t:.2f}"]).sum()), int(f[f"fp{t:.2f}"].sum()) if len(f) else 0
        out.update({f"TP@{t:.2f}": tp, f"FP@{t:.2f}": fp, f"FN@{t:.2f}": fn, f"F1@{t:.2f}": float(_f1(tp, fp, fn))})
    out["SEG"] = float(g.seg_iou.mean()) if len(g) else np.nan
    return out


def track_metrics(cells: pd.DataFrame, tracks: pd.DataFrame, ctc: pd.DataFrame, n_vertices: Dict[str, int], kept_tracks: int) -> dict:
    """cells / tracks: rows of track_stack (any subset); ctc: the matching py-ctcmetrics rows (one per stack)"""
    sc = scores(cells.to_dict("records"), tracks.to_dict("records")) if len(cells) or len(tracks) else {}
    trc, tr, tc = int(cells.ct_complete.sum()), int(cells.gt_tracklets.sum()), int(tracks.tracklets.sum()) if len(tracks) else 0
    out = {"GT cells": len(cells), "CT": 2 * trc / (tr + tc) if tr + tc else np.nan, "CT TP": trc, "CT FP": tc - trc, "CT FN": tr - trc,
           "TF": float(cells.tf[cells.tf > 0].mean()) if (cells.tf > 0).any() else (0.0 if len(cells) else np.nan)}
    out["Precision"] = trc / tc if tc else np.nan
    out["Recall"] = trc / tr if tr else np.nan
    if len(cells):
        aogm = {k: float(ctc[f"AOGM_{k}"].sum()) for k in ("NS", "FN", "FP", "ED", "EA", "EC")}
        V = float(sum(n_vertices[s] for s in ctc["stack"]))
        Ed = float(((ctc["AOGM_0"] - 10 * ctc["stack"].map(n_vertices)) / 1.5).sum())
        a = 5 * aogm["NS"] + 10 * aogm["FN"] + aogm["FP"] + aogm["ED"] + 1.5 * aogm["EA"] + aogm["EC"]
        ad = 5 * aogm["NS"] + 10 * aogm["FN"] + aogm["FP"]
        out.update({"TRA": 1 - min(a, 10 * V + 1.5 * Ed) / (10 * V + 1.5 * Ed), "DET": 1 - min(ad, 10 * V) / (10 * V)})
    out.update(sc)
    out["kept tracks"] = kept_tracks
    out["count error"] = kept_tracks - len(cells)
    return out


def summarise(results: List[dict], groups: Optional[Dict[str, List[str]]] = None) -> pd.DataFrame:
    """pooled rows over the given per-stack results (and one row per stack): ALL + the category groups"""
    seg_gt = pd.DataFrame([r for x in results for r in x["seg_gt"]])
    seg_fp = pd.DataFrame([r for x in results for r in x["seg_fp"]])
    cells = pd.DataFrame([r for x in results for r in x["cells"]])
    tracks = pd.DataFrame([r for x in results for r in x["tracks"]])
    ctc = pd.DataFrame([r for x in results for r in x["ctc"]])
    if not len(seg_fp):
        seg_fp = pd.DataFrame(columns=["stack", "z", "category", "cell", *[f"fp{t:.2f}" for t in THRS], "det_fp", "det_ns"])
    rows = []
    for name, sts in [("ALL", [x["stack"] for x in results])] + [(x["stack"], [x["stack"]]) for x in results]:
        q = lambda df: df[df["stack"].isin(sts)] if len(df) else df  # noqa: E731
        c = q(cells)
        nv = c.groupby("stack")["planes"].sum().to_dict()
        kept = sum(x["kept_tracks"] for x in results if x["stack"] in sts)
        rows.append({"stacks": name, "category": "ALL", **track_metrics(c, q(tracks), q(ctc)[q(ctc).category == "ALL"], nv, kept),
                     **seg_metrics(q(seg_gt), q(seg_fp))})
        if name != "ALL":
            continue
        for gname, cats in (groups or CATEGORY_GROUPS).items():
            cc = c[c.category.isin(cats)]
            g_, f_ = seg_gt[seg_gt.category.isin(cats)], seg_fp[seg_fp.category.isin(cats)]
            if not len(cc):
                if len(g_):
                    rows.append({"stacks": name, "category": gname, "GT cells": 0, **seg_metrics(g_, f_)})
                continue
            nvc = cc.groupby("stack")["planes"].sum().to_dict()
            ctc_c = ctc[ctc.category.isin(cats) & ctc["stack"].isin(list(nvc))]
            m = track_metrics(cc, tracks[tracks.category.isin(cats)], ctc_c, nvc, 0)
            for k in ("kept tracks", "count error"):
                m.pop(k)
            rows.append({"stacks": name, "category": gname, **m, **seg_metrics(g_, f_)})
    return pd.DataFrame(rows)
