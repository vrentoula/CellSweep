"""Stage 2: the mask decoder, on the frozen stage-1 network.

Data: half real crops of the training planes (planes with z % 7 == 0 are held out of stages 2 and 3), half crops of the
stage-1 synthetic cache (also without every 10th sample), with end-to-end pairs weighted x3 and side-by-side pairs and
dense / multi-overlap crops x2. Real crops: 20 % centred on a cell of a real end-to-end pair (+-60 px), else 60 % on an
interacting cell, else on any cell (+-100 px); crops touching an ignore region are skipped. Targets: the cells lying
completely inside the crop (2 px margin).
Per target cell: its centre (representative centre +-2 px), plus fake background centres (binomial, p 0.1 per cell,
empty target); each other centre is dropped from the OTHERS channel with p 0.2; with p 0.5 the OTHERS-MASKS channel
holds degraded GT masks of the other cells (dropped 0.15 / dilated 1-3 px / eroded 1-2 px, blurred), else it is empty.
Loss: BCE + Dice on the own amodal mask; pixels of other cells outside the own mask weigh x5.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..model import MaskDecoder, build_decoder_input, crop_windows, others_from_canvas, window_index
from .common import (CROP, H_IMG, W_IMG, PlaneMaps, TrainPlane, decode, e2e_indices, flip_rot, inst_in_crop,
                     interacting_flags, principal_axis, representative_center, unpack_masks)

E2E_SHARE = 0.20
E2E_JITTER_PX = 60


class RealPlanes:
    """training planes of stages 2 and 3 with their interacting / end-to-end cells"""

    def __init__(self, planes: List[TrainPlane], maps: PlaneMaps, ignore):
        self.maps, self.ignore = maps, ignore
        self.planes = [p for p in planes if p.z % 7 != 0]
        self.flags = [interacting_flags(p.insts) for p in self.planes]
        self.e2e = [e2e_indices(p.insts) for p in self.planes]

    def crop(self, rng, k, interact_p=0.6):
        """(5-plane image, masks of all cells reaching the crop, target flags, ignore mask) or None"""
        p = self.planes[k]
        inst = p.insts
        if not inst:
            return None
        cand = [i for i, f in enumerate(self.flags[k]) if f]
        e2e, jit = self.e2e[k], 100
        if e2e and rng.random() < E2E_SHARE:
            a, jit = inst[int(rng.choice(e2e))], E2E_JITTER_PX
        else:
            a = inst[int(rng.choice(cand))] if cand and rng.random() < interact_p else inst[int(rng.integers(len(inst)))]
        cx = (a.x0 + a.x1) / 2 + rng.uniform(-jit, jit)
        cy = (a.y0 + a.y1) / 2 + rng.uniform(-jit, jit)
        x0, y0 = int(np.clip(cx - CROP / 2, 0, W_IMG - CROP)), int(np.clip(cy - CROP / 2, 0, H_IMG - CROP))
        if self.ignore.crop_overlaps(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP):
            return None
        masks, targets = [], []
        for I in inst:
            m = inst_in_crop(I, x0, y0)
            if m is None:
                continue
            masks.append(m)
            targets.append(I.x0 >= x0 + 2 and I.y0 >= y0 + 2 and I.x1 <= x0 + CROP - 2 and I.y1 <= y0 + CROP - 2)
        return self.maps.five(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP), masks, targets, np.zeros((CROP, CROP), bool)


def pair_cache_item(cache_dir: Path, row):
    """(single-plane image, all masks, target flags = the centre-owned cells, empty ignore mask)"""
    with np.load(cache_dir / row.file) as d:
        image = decode(d["image_u16"])
        owned = unpack_masks(d["owned_packed"], int(d["owned_count"][0]), CROP, CROP)
        dense = unpack_masks(d["dense_packed"], int(d["dense_count"][0]), CROP, CROP)
    return image, dense, [any(np.array_equal(m, o) for o in owned) for m in dense], np.zeros((CROP, CROP), bool)


def pair_type(owned, relation):
    """end_to_end / side_by_side / dense / ... of a stage-1 synthetic crop (for the stage-2 sampling weights)"""
    if relation == "multi_overlap" or len(owned) >= 4:
        return "dense"
    if relation != "touching" or len(owned) < 2:
        return relation
    a, b = owned[0], owned[1]
    contact = np.argwhere(cv2.dilate(a.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & b)
    if not len(contact):
        return "touching_other"
    pt = contact.mean(0)[::-1]
    ends = 0
    for m in (a, b):
        c, ax, L = principal_axis(m)
        ys, xs = np.nonzero(m)
        t_all = (np.stack([xs, ys], 1) - c) @ ax
        t = (pt - c) @ ax
        if t <= t_all.min() + 0.2 * L or t >= t_all.max() - 0.2 * L:
            ends += 1
    return "end_to_end" if ends == 2 else "side_by_side"


def chw(image):
    image = np.asarray(image, np.float32)
    return image[None] if image.ndim == 2 else image


def degrade(rng, m):
    if rng.random() < 0.15:
        return np.zeros_like(m, np.float32)
    u = rng.random()
    mm = m.astype(np.uint8)
    if u < 0.3:
        r = int(rng.integers(1, 4))
        mm = cv2.dilate(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    elif u < 0.6:
        r = int(rng.integers(1, 3))
        mm = cv2.erode(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return cv2.GaussianBlur(mm.astype(np.float32), (5, 5), 1.0)


def item_loss(head, net, item, rng, device):
    image, masks, targets, ignore = item
    cents = [representative_center(m) if t and m.any() else None for m, t in zip(masks, targets)]
    tidx = [i for i, c in enumerate(cents) if c is not None]
    if not tidx:
        return None
    img = torch.from_numpy(chw(image)).to(device)
    with torch.no_grad():
        out = net(img[None])
    feat = out["mask_features"][0]
    C = np.array([cents[i] for i in tidx], float) + rng.uniform(-2, 2, (len(tidx), 2))
    owner = list(tidx)
    n_fake = int(rng.binomial(len(tidx), 0.1))
    if n_fake:
        occ = np.zeros(image.shape[-2:], np.uint8)
        for m in masks:
            occ |= m.astype(np.uint8)
        free = cv2.distanceTransform((1 - occ).astype(np.uint8), cv2.DIST_L2, 3) > 6
        free[:4] = free[-4:] = False
        free[:, :4] = free[:, -4:] = False
        pts = np.argwhere(free)
        if len(pts):
            sel = pts[rng.integers(0, len(pts), n_fake)][:, ::-1].astype(float)
            C = np.vstack([C, sel])
            owner += [-1] * len(sel)
    Ct = torch.tensor(C, dtype=torch.float32, device=device)
    own_t = torch.tensor(owner, device=device)
    _, Y, X = window_index(Ct, device)
    M = torch.from_numpy(np.stack(masks).astype(np.float32)).to(device)
    others_valid = torch.from_numpy(rng.random(len(owner)) >= 0.2).to(device)
    om = None
    if rng.random() < 0.5:
        om = others_from_canvas(torch.from_numpy(np.stack([degrade(rng, m) for m in masks])).to(device), own_t, Y, X)
    x, _, _, _ = build_decoder_input(feat, img, torch.sigmoid(out["boundary_logits"][0]),
                                     torch.sigmoid(out["overlap_logits"][0]), Ct, om, others_valid)
    logits = head(x)[:, 0]
    own = torch.zeros_like(logits)
    real = own_t >= 0
    if real.any():
        own[real] = crop_windows(M, Y[real], X[real])[torch.arange(int(real.sum())), own_t[real]]
    neigh = others_from_canvas(M, own_t, Y, X)[:, 0]
    ign = crop_windows(torch.from_numpy(ignore.astype(np.float32))[None].to(device), Y, X)[:, 0]
    valid = crop_windows(torch.ones((1,) + tuple(image.shape[-2:]), device=device), Y, X)[:, 0] * (1 - ign)
    w = valid * (1 + 4 * ((neigh > 0.5) & (own < 0.5)).float())
    bce = (F.binary_cross_entropy_with_logits(logits, own, reduction="none") * w).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits)
    dice = (1 - (2 * (p * own * valid).sum((1, 2)) + 1) / (((p + own) * valid).sum((1, 2)) + 1))
    return bce + (dice[real].mean() if real.any() else bce * 0)


def run(net, real: RealPlanes, pair_cache: Path, *, cfg: dict, device, out_dir: Path, max_iters=None, log=print) -> MaskDecoder:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = net.to(device).eval()
    for q in net.parameters():
        q.requires_grad_(False)
    syn = pd.read_csv(pair_cache / "manifest.csv")
    types = []
    for r in syn.itertuples():
        with np.load(pair_cache / r.file) as d:
            types.append(pair_type(unpack_masks(d["owned_packed"], int(d["owned_count"][0]), CROP, CROP), r.relation))
    syn["type"] = types
    syn = syn[syn.sample_id % 10 != 0].reset_index(drop=True)
    w = syn.type.map(lambda t: {"end_to_end": 3.0, "side_by_side": 2.0, "dense": 2.0}.get(t, 1.0)).to_numpy()
    pw = w / w.sum()
    head = MaskDecoder().to(device).train()
    iters = int(cfg["iters"])
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)))
    hist, run_l, t0 = [], [], time.time()
    for it in range(1, (iters if max_iters is None else min(iters, max_iters)) + 1):
        losses = []
        for _ in range(int(cfg["batch"])):
            if rng.random() < 0.5:
                item = real.crop(rng, int(rng.integers(len(real.planes))))
            else:
                item = pair_cache_item(pair_cache, syn.iloc[int(rng.choice(len(syn), p=pw))])
            if item is None:
                continue
            image, masks, targets, ignore = item
            image, masks, ignore = flip_rot(rng, image, masks, ignore)
            r_ = item_loss(head, net, (image, masks, targets, ignore), rng, device)
            if r_ is not None:
                losses.append(r_)
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
        sched.step()
        run_l.append(float(loss.detach()))
        if it % 50 == 0 or it == iters or (max_iters is not None and it == max_iters):
            hist.append({"iter": it, "loss": float(np.mean(run_l)), "lr": sched.get_last_lr()[0], "minutes": (time.time() - t0) / 60})
            run_l = []
            pd.DataFrame(hist).to_csv(out_dir / "stage2_history.csv", index=False)
            if it % 500 == 0 or it == iters:
                log(f"stage2 iter {it}/{iters} loss {hist[-1]['loss']:.4f}")
    torch.save({"decoder": head.state_dict()}, out_dir / "stage2_decoder.pt")
    return head.eval()
