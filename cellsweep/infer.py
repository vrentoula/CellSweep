"""AIS 2.5 inference on one plane.

1. The plane is cut into 512 x 512 tiles (overlap 160). Each tile owns the pixels closer to its centre than to its
   neighbours' (ownership box); outputs are kept only where the tile owns them.
2. Centre candidates = top-K local maxima of the tile's heatmap. Seam candidates: a peak of the stitched (owned) heatmap
   that lies on an ownership boundary and that no tile kept is added to its owner tile's candidates.
3. Objectness >= 0.5 accepts a candidate; its centre is refined by the predicted sub-pixel offset. A candidate whose
   (unrefined) position the tile does not own is dropped.
4. The mask decoder (two passes) gives one amodal mask per accepted centre: threshold 0.5, the connected component at
   the centre, area >= 20 px.
5. Duplicate removal (greedy, by objectness then area): a mask is dropped if IoU >= 0.8 and its centroid is within 6
   px of a kept mask, or if >= 0.9 of the smaller mask is shared and the centroids are within 4 px.
6. End-of-rod rule: a mask with >= c of its area inside a higher-scoring kept mask is dropped.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.ndimage import label as cc_label
from scipy.ndimage import maximum_filter

from .model import HALF, WIN, decode_two_pass, detect_proposal_candidates
from .preprocess import tile as cut_tile
from .utils import Instance, intersection

MAP_KEYS = {"heat": "proposal_logits", "foreground": "foreground_logits", "boundary": "boundary_logits",
            "overlap": "overlap_logits"}


# ---------------------------------------------------------------------------------------------------------------- tiling
def tile_starts(length: int, tile: int, overlap: int) -> List[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, max(length - tile, 0) + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def ownership_bounds(starts: Sequence[int], tile: int, length: int) -> List[Tuple[float, float]]:
    bounds = []
    for i, s in enumerate(starts):
        left = 0.0 if i == 0 else 0.5 * (starts[i - 1] + tile + s)
        right = float(length) if i == len(starts) - 1 else 0.5 * (s + tile + starts[i + 1])
        bounds.append((left, right))
    return bounds


def plane_tiles(h, w, T, overlap):
    xs, ys = tile_starts(w, T, overlap), tile_starts(h, T, overlap)
    xo, yo = ownership_bounds(xs, T, w), ownership_bounds(ys, T, h)
    return [(x0, y0, xo[xi], yo[yi]) for yi, y0 in enumerate(ys) for xi, x0 in enumerate(xs)], xo, yo


def _owned_box(x0, y0, xow, yow, th, tw):
    oy0, oy1 = max(int(np.ceil(yow[0])) - y0, 0), min(int(np.ceil(yow[1])) - y0, th)
    ox0, ox1 = max(int(np.ceil(xow[0])) - x0, 0), min(int(np.ceil(xow[1])) - x0, tw)
    return oy0, oy1, ox0, ox1


def _owns(gx, gy, xow, yow):
    return xow[0] <= gx < xow[1] and yow[0] <= gy < yow[1]


def _batch(norm, chunk, T, device):
    return torch.from_numpy(np.stack([cut_tile(norm, x0, y0, T) for x0, y0, _, _ in chunk]).astype(np.float32)).to(device)


# ---------------------------------------------------------------------------------------------------------------- seam candidates
def _owner_index(v, bounds):
    for i, (lo, hi) in enumerate(bounds):
        if lo <= v < hi:
            return i
    return len(bounds) - 1


def seam_candidates(net, device, norm, S) -> Dict[int, List[Tuple[float, float]]]:
    """tile index -> [(local x, local y)] heatmap peaks on an ownership boundary that no tile kept"""
    h, w = norm.shape[-2:]
    T, K = S["tile_size"], S["proposal_max_per_tile"]
    tiles, xo, yo = plane_tiles(h, w, T, S["overlap"])
    heat = np.zeros((h, w), np.float32)
    kept, floor = [], {}
    for i in range(0, len(tiles), S["batch_tiles"]):
        chunk = tiles[i:i + S["batch_tiles"]]
        out = net(_batch(norm, chunk, T, device))
        prob = torch.sigmoid(out["proposal_logits"]).detach().cpu().numpy()
        cand = detect_proposal_candidates(out["proposal_logits"], max_peaks=K, min_score=S["proposal_min_heatmap_score"])
        for bi, (x0, y0, xow, yow) in enumerate(chunk):
            ph = prob[bi, 0]
            oy0, oy1, ox0, ox1 = _owned_box(x0, y0, xow, yow, *ph.shape)
            heat[y0 + oy0:y0 + oy1, x0 + ox0:x0 + ox1] = ph[oy0:oy1, ox0:ox1]
            c = cand[bi].detach().cpu().numpy()
            floor[i + bi] = float(ph[c[:, 1].astype(int), c[:, 0].astype(int)].min()) if len(c) >= K else 0.0
            for cx, cy in c:
                gx, gy = x0 + int(round(cx)), y0 + int(round(cy))
                if _owns(gx, gy, xow, yow):
                    kept.append((gx, gy))
    kept = np.array(kept, float).reshape(-1, 2)
    band, radius = S["seam_band_px"], S["seam_radius_px"]
    bx, by = np.array([b[1] for b in xo[:-1]], float), np.array([b[1] for b in yo[:-1]], float)
    pooled = maximum_filter(heat, size=S["seam_nms_kernel"], mode="constant", cval=-np.inf)
    ys, xs = np.nonzero(heat >= pooled - 1e-7)
    pk = np.stack([xs, ys], 1)
    out: Dict[int, List[Tuple[float, float]]] = {}
    if not len(pk):
        return out
    dx = np.abs(pk[:, :1] - bx[None]).min(1) if len(bx) else np.full(len(pk), np.inf)
    dy = np.abs(pk[:, 1:] - by[None]).min(1) if len(by) else np.full(len(pk), np.inf)
    box = {(_owner_index(xow[0], xo), _owner_index(yow[0], yo)): k for k, (_, _, xow, yow) in enumerate(tiles)}
    for x, y in pk[np.minimum(dx, dy) <= band]:
        v = float(heat[y, x])
        if v < S["proposal_min_heatmap_score"]:
            continue
        if len(kept) and (np.abs(kept - [x, y]).max(1) <= radius).any():
            continue
        k = box[(_owner_index(float(x), xo), _owner_index(float(y), yo))]
        if v < floor.get(k, 0.0):
            continue
        out.setdefault(k, []).append((float(x - tiles[k][0]), float(y - tiles[k][1])))
    return out


# ---------------------------------------------------------------------------------------------------------------- masks
def component_containing_center(mask: np.ndarray, cx: int, cy: int, search_radius: int = 5):
    """the connected component (4-connectivity) at (cx, cy), or the nearest one within search_radius px"""
    labels, n = cc_label(mask.astype(np.uint8))
    if n == 0:
        return None
    h, w = mask.shape
    cx, cy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
    lab = int(labels[cy, cx])
    if lab == 0:
        best, best_d = None, None
        y0, y1 = max(0, cy - search_radius), min(h, cy + search_radius + 1)
        x0, x1 = max(0, cx - search_radius), min(w, cx + search_radius + 1)
        ys, xs = np.nonzero(labels[y0:y1, x0:x1] > 0)
        for yy, xx in zip(ys, xs):
            gy, gx = yy + y0, xx + x0
            d = (gx - cx) ** 2 + (gy - cy) ** 2
            if best_d is None or d < best_d:
                best_d, best = d, int(labels[gy, gx])
        lab = int(best or 0)
    return None if lab == 0 else labels == lab


def window_to_mask(prob_win, ci_local, ref_local, x0, y0, th, tw, score, z, S):
    """decoder window -> tile-size probability -> threshold, centre component, minimum area -> Instance"""
    full = np.zeros((th, tw), np.float32)
    wx0, wy0 = int(ci_local[0]) - HALF, int(ci_local[1]) - HALF
    sx0, sy0 = max(wx0, 0), max(wy0, 0)
    sx1, sy1 = min(wx0 + WIN, tw), min(wy0 + WIN, th)
    if sx0 >= sx1 or sy0 >= sy1:
        return None
    full[sy0:sy1, sx0:sx1] = prob_win[sy0 - wy0:sy1 - wy0, sx0 - wx0:sx1 - wx0]
    comp = component_containing_center(full >= S["mask_threshold"], int(round(ref_local[0])), int(round(ref_local[1])))
    if comp is None or int(comp.sum()) < S["min_mask_area"]:
        return None
    return Instance.from_mask(comp, z=z, x0=x0, y0=y0, score=float(score))


def _centroid(i):
    yy, xx = i.mask.nonzero()
    return float(i.x0) + float(xx.mean()), float(i.y0) + float(yy.mean())


def duplicate_nms(preds: List[Instance], S) -> List[Instance]:
    """greedy duplicate removal by (objectness, area); returns the kept masks in their input order"""
    if len(preds) <= 1:
        return list(preds)
    order = sorted(range(len(preds)), key=lambda i: (float(preds[i].score), preds[i].area), reverse=True)
    kept = []
    for idx in order:
        a = preds[idx]
        ax, ay = _centroid(a)
        drop = False
        for k in kept:
            b = preds[k]
            inter = intersection(a, b)
            aa, ab = a.area, b.area
            union = aa + ab - inter
            iou = inter / union if union > 0 else 0.0
            iom = inter / min(aa, ab) if min(aa, ab) > 0 else 0.0
            bx, by = _centroid(b)
            dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
            if (iou >= S["dup_iou"] and dist <= S["dup_center_px"]) or (iom >= S["dup_iom"] and dist <= S["dup_contain_center_px"]):
                drop = True
                break
        if not drop:
            kept.append(idx)
    return [preds[i] for i in sorted(kept)]


def end_of_rod_rule(preds: List[Instance], c: float) -> List[Instance]:
    """drop a mask with >= c of its area inside a higher-scoring kept mask (input order kept)"""
    order = sorted(range(len(preds)), key=lambda i: -float(preds[i].score))
    kept = []
    for i in order:
        p = preds[i]
        drop = False
        for k in kept:
            q = preds[k]
            if p.x1 <= q.x0 or q.x1 <= p.x0 or p.y1 <= q.y0 or q.y1 <= p.y0:
                continue
            if intersection(p, q) / max(p.area, 1) >= c:
                drop = True
                break
        if not drop:
            kept.append(i)
    ks = set(kept)
    return [preds[i] for i in range(len(preds)) if i in ks]


# ---------------------------------------------------------------------------------------------------------------- one plane
@torch.no_grad()
def infer_plane(net, decoder, device, norm: np.ndarray, z: int, S: dict):
    """norm: 5-plane input (5, H, W). Returns (final instances, maps {heat, foreground, boundary, overlap} float32)."""
    h, w = norm.shape[-2:]
    T = S["tile_size"]
    seam = seam_candidates(net, device, norm, S)
    tiles, _, _ = plane_tiles(h, w, T, S["overlap"])
    maps = {k: np.zeros((h, w), np.float32) for k in MAP_KEYS}
    pre: List[Instance] = []
    for i in range(0, len(tiles), S["batch_tiles"]):
        chunk = tiles[i:i + S["batch_tiles"]]
        x = _batch(norm, chunk, T, device)
        out = net(x)
        th, tw = int(x.shape[-2]), int(x.shape[-1])
        cand = detect_proposal_candidates(out["proposal_logits"], max_peaks=S["proposal_max_per_tile"],
                                          min_score=S["proposal_min_heatmap_score"])
        cand = [torch.cat([c, torch.tensor(seam[i + bi], dtype=c.dtype, device=c.device).reshape(-1, 2)], 0)
                if seam.get(i + bi) else c for bi, c in enumerate(cand)]
        obj_logits, offsets = net.proposal_logits_offsets(out["proposal_features"], cand)
        refined = net.refine_candidates(cand, offsets, h=th, w=tw)
        sig = {k: torch.sigmoid(out[v]) for k, v in MAP_KEYS.items()}
        for bi, (x0, y0, xow, yow) in enumerate(chunk):
            oy0, oy1, ox0, ox1 = _owned_box(x0, y0, xow, yow, th, tw)
            for k, v in sig.items():
                maps[k][y0 + oy0:y0 + oy1, x0 + ox0:x0 + ox1] = v[bi, 0, oy0:oy1, ox0:ox1].cpu().numpy()
            if cand[bi].numel() == 0:
                continue
            op = torch.sigmoid(obj_logits[bi])
            idx = torch.nonzero(op >= S["objectness_threshold"], as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            C = refined[bi][idx].float()
            _, p2 = decode_two_pass(decoder, out["mask_features"][bi], x[bi], sig["boundary"][bi], sig["overlap"][bi], C)
            probs, ci, rn = p2.cpu().numpy(), torch.round(C).long().cpu().numpy(), C.cpu().numpy()
            cn, opn = cand[bi][idx].cpu().numpy(), op[idx].cpu().numpy()
            for k in range(len(idx)):
                if not _owns(x0 + int(round(float(cn[k, 0]))), y0 + int(round(float(cn[k, 1]))), xow, yow):
                    continue
                inst = window_to_mask(probs[k], ci[k], rn[k], x0, y0, th, tw, float(opn[k]), z, S)
                if inst is not None:
                    pre.append(inst)
    final = end_of_rod_rule(duplicate_nms(pre, S), S["end_of_rod_c"])
    return final, maps


def infer_stack(image_paths: dict, planes: Sequence[int], net, decoder, device, cfg: dict, out_dir, log=print) -> None:
    """AIS 2.5 on the given planes of one stack -> out_dir/instances_Z####.npz + maps_Z####.npz (foreground probability, uint8).
    Planes already saved are skipped (a plane's instance file is written last)."""
    import time
    from pathlib import Path
    from .preprocess import PlaneInputs
    from .utils import plane_file, save_instances, save_maps
    out_dir = Path(out_dir)
    inputs = PlaneInputs(image_paths, cfg["preprocessing"])
    S = cfg["inference"]
    for z in planes:
        if plane_file(out_dir, "instances", z).exists():
            continue
        t0 = time.time()
        final, maps = infer_plane(net, decoder, device, inputs.five(z), z, S)
        save_maps(out_dir, z, {"foreground": maps["foreground"]})
        save_instances(out_dir, z, final)
        log(f"  Z{z:04d}: {len(final)} instances ({time.time() - t0:.1f} s)")
