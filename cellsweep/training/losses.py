"""Losses of the AIS 2.5 network (stage 1, pretraining; the proposal terms also in stage 3)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ..model import detect_proposal_candidates


def centre_focal_loss(logits, target, valid=None):
    """CenterNet focal loss on the centre heatmap (float32, log-sigmoid via softplus); valid: optional (B,1,H,W) mask"""
    x, y = logits.float(), target.float()
    p = torch.sigmoid(x)
    pos = (y >= 0.999).float()
    neg = (y < 0.999).float()
    if valid is not None:
        pos, neg = pos * valid.float(), neg * valid.float()
    pos_loss = F.softplus(-x) * (1.0 - p) ** 2 * pos
    neg_loss = F.softplus(x) * p ** 2 * (1.0 - y) ** 4 * neg
    n = pos.sum()
    if valid is not None:
        return (pos_loss.sum() + neg_loss.sum()) / n.clamp(min=1)
    return (pos_loss.sum() + neg_loss.sum()) / n if n > 0 else neg_loss.sum()


def objectness_focal_loss(logits, target, *, alpha=0.75, gamma=2.0):
    if logits.numel() == 0:
        return logits.sum() * 0.0
    logits, target = logits.float(), target.float()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, p, 1.0 - p)
    alpha_t = torch.where(target > 0.5, torch.full_like(target, alpha), torch.full_like(target, 1.0 - alpha))
    return (alpha_t * (1.0 - pt) ** gamma * ce).mean()


def dice_loss(logits, target):
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    dice = (2.0 * (prob * target).sum(dim=dims) + 1.0) / (prob.sum(dim=dims) + target.sum(dim=dims) + 1.0)
    return (1.0 - dice).mean()


def bce_dice(logits, target, positive_weight: float):
    if logits.numel() == 0:
        return logits.sum() * 0.0
    pw = torch.tensor(float(positive_weight), device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw) + dice_loss(logits, target)


def boundary_targets(dense_masks_per_batch, *, height, width, device, width_px: int):
    """visible inner boundaries of all GT cells; overlap pixels and a width_px border are excluded from the loss"""
    k = 2 * width_px + 1
    targets, valids = [], []
    for gt_list in dense_masks_per_batch:
        target = torch.zeros((1, height, width), device=device)
        valid = torch.ones_like(target)
        if len(gt_list):
            masks = (torch.stack([m.to(device=device, dtype=torch.float32) for m in gt_list]) > 0.5).float()
            eroded = 1.0 - F.max_pool2d(1.0 - masks[:, None], kernel_size=k, stride=1, padding=width_px)
            target[0] = ((masks[:, None] > 0.5) & (eroded < 0.5)).any(dim=0)[0].float()
            ov = masks.sum(dim=0) >= 2.0
            valid[0, ov] = 0.0
            target[0, ov] = 0.0
            e = min(width_px, height // 2, width // 2)
            if e > 0:
                valid[:, :e, :] = valid[:, -e:, :] = 0.0
                valid[:, :, :e] = valid[:, :, -e:] = 0.0
        targets.append(target)
        valids.append(valid)
    return torch.stack(targets), torch.stack(valids)


def boundary_loss(logits, target, valid, *, positive_weight: float, eps=1e-6):
    logits, target = logits.float(), target.float()
    valid = valid.to(logits.dtype)
    nv = valid.sum()
    if float(nv.detach()) <= 0.0:
        return logits.sum() * 0.0
    pw = torch.tensor(float(positive_weight), device=logits.device)
    bce = (F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none") * valid).sum() / nv
    p, t = torch.sigmoid(logits) * valid, target * valid
    inter = (p * t).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    return bce + 1.0 - ((2.0 * inter + eps) / (den + eps)).mean()


def overlap_targets(dense_masks_per_batch, *, height, width, device):
    """1 where >= 2 GT masks overlap"""
    out = []
    for gt_list in dense_masks_per_batch:
        if len(gt_list) == 0:
            out.append(torch.zeros((1, height, width), device=device))
        else:
            out.append((torch.stack([m.to(device=device, dtype=torch.float32) for m in gt_list]).sum(0) >= 2.0).float()[None])
    return torch.stack(out)


def identity_loss(model, query_features, gt_centers, pos_refined, pos_gt_idx, overlap_pairs, *, margin=0.2):
    """keeps physically overlapping cells distinct in query space: the query at a refined candidate aligns with the
    query at its GT centre, and GT-centre queries of two overlapping cells stay below a cosine margin"""
    zero = query_features.sum() * 0.0
    gt_q = model.query_vectors_from_centers(query_features, gt_centers)
    cand_q = model.query_vectors_from_centers(query_features, [x.detach() for x in pos_refined])
    align, separate = [], []
    for bi in range(len(gt_q)):
        pairs = overlap_pairs[bi]
        if pairs.numel() == 0:
            continue
        pairs = pairs.to(device=query_features.device, dtype=torch.long)
        qg = F.normalize(gt_q[bi].float(), dim=1, eps=1e-6)
        if qg.shape[0] == 0:
            continue
        cos = (qg[pairs[:, 0]] * qg[pairs[:, 1]]).sum(1)
        separate.append(F.relu(cos - margin).pow(2).mean())
        gi, qc = pos_gt_idx[bi], cand_q[bi]
        if gi.numel() == 0 or qc.shape[0] == 0:
            continue
        part = (gi[:, None] == torch.unique(pairs.reshape(-1))[None, :]).any(dim=1)
        if not part.any():
            continue
        same = (F.normalize(qc[part].float(), dim=1, eps=1e-6) * qg[gi[part]]).sum(1)
        align.append((1.0 - same).mean())
    a = torch.stack(align).mean() if align else zero
    s = torch.stack(separate).mean() if separate else zero
    return a + s


@torch.no_grad()
def training_candidates(proposal_logits, gt_centers, *, max_candidates=64, match_radius=8.0, fallback_jitter=4.0):
    """top-K heatmap peaks matched one-to-one (Hungarian, <= match_radius) to GT centres; unmatched peaks are negatives;
    GT centres without a peak are added as jittered positives (training only)"""
    preds = detect_proposal_candidates(proposal_logits, max_peaks=max_candidates, min_score=0.0)
    h, w = proposal_logits.shape[-2:]
    cands, labels, gidx = [], [], []
    for bi, pred in enumerate(preds):
        gt = gt_centers[bi].to(device=proposal_logits.device, dtype=proposal_logits.dtype)
        pred = pred.to(device=proposal_logits.device, dtype=proposal_logits.dtype)
        lab = torch.zeros(len(pred), device=pred.device, dtype=pred.dtype)
        gi = torch.full((len(pred),), -1, device=pred.device, dtype=torch.long)
        matched = set()
        if len(pred) and len(gt):
            d = np.sqrt((((pred.cpu().numpy()[:, None, :] - gt.cpu().numpy()[None]) ** 2).sum(2, dtype=np.float32)))
            for c, g in zip(*linear_sum_assignment(d)):
                if d[c, g] <= match_radius:
                    lab[c], gi[c] = 1.0, int(g)
                    matched.add(int(g))
        miss = [g for g in range(len(gt)) if g not in matched]
        if miss:
            fb = gt[torch.tensor(miss, device=gt.device)].clone()
            if fallback_jitter > 0:
                fb = fb + torch.empty_like(fb).uniform_(-fallback_jitter, fallback_jitter)
            fb[:, 0].clamp_(0, w - 1)
            fb[:, 1].clamp_(0, h - 1)
            pred = torch.cat([pred, fb])
            lab = torch.cat([lab, torch.ones(len(miss), device=lab.device, dtype=lab.dtype)])
            gi = torch.cat([gi, torch.tensor(miss, device=gi.device, dtype=torch.long)])
        cands.append(pred)
        labels.append(lab)
        gidx.append(gi)
    return cands, labels, gidx


def proposal_terms(model, out, cands, labels, gidx, gt_centers):
    """objectness focal loss over all candidates and smooth-L1 offsets on positives; also the refined positive centres"""
    obj, offs = model.proposal_logits_offsets(out["proposal_features"], cands)
    refined = model.refine_candidates(cands, offs, h=int(out["proposal_logits"].shape[-2]),
                                      w=int(out["proposal_logits"].shape[-1]))
    lo, lf, pos_ref, pos_gi = [], [], [], []
    for bi in range(len(cands)):
        lo.append(objectness_focal_loss(obj[bi], labels[bi]))
        pos = labels[bi] > 0.5
        if pos.any():
            gi = gidx[bi][pos]
            lf.append(F.smooth_l1_loss(offs[bi][pos], gt_centers[bi][gi] - cands[bi][pos], beta=1.0))
            pos_ref.append(refined[bi][pos])
            pos_gi.append(gi)
        else:
            lf.append(offs[bi].sum() * 0.0)
            pos_ref.append(refined[bi].new_zeros((0, 2)))
            pos_gi.append(torch.zeros((0,), device=refined[bi].device, dtype=torch.long))
    zero = out["proposal_logits"].sum() * 0.0
    return (torch.stack(lo).mean() if lo else zero), (torch.stack(lf).mean() if lf else zero), pos_ref, pos_gi


def network_loss(model, out, batch, device, w: Dict[str, float]) -> torch.Tensor:
    """total stage-1 / pretraining loss (weights w: heatmap, objectness, offset, foreground, boundary, overlap,
    instance, identity, foreground_pos, boundary_pos, boundary_width, overlap_pos, mask_pos, identity_margin)"""
    gt_c = [c.to(device=device, dtype=torch.float32) for c in batch["centers"]]
    H, W = out["proposal_logits"].shape[-2:]
    heat = centre_focal_loss(out["proposal_logits"], batch["center_heatmap"].to(device))
    fg = batch["foreground"].to(device)
    fgl = out["foreground_logits"].float()
    fg_loss = F.binary_cross_entropy_with_logits(fgl, fg, pos_weight=torch.tensor(w["foreground_pos"], device=device)) \
        + dice_loss(fgl, fg)
    bt, bv = boundary_targets(batch["dense_masks"], height=H, width=W, device=device, width_px=int(w["boundary_width"]))
    b_loss = boundary_loss(out["boundary_logits"], bt, bv, positive_weight=w["boundary_pos"])
    ot = overlap_targets(batch["dense_masks"], height=H, width=W, device=device)
    o_loss = bce_dice(out["overlap_logits"].float(), ot, w["overlap_pos"])
    cands, labels, gidx = training_candidates(out["proposal_logits"], gt_c)
    obj, off, pos_ref, pos_gi = proposal_terms(model, out, cands, labels, gidx, gt_c)
    id_loss = identity_loss(model, out["query_features"], gt_c, pos_ref, pos_gi, batch["overlap_pairs"],
                            margin=w["identity_margin"])
    inst = []
    for bi, pred in enumerate(model.instance_logits_from_centers(out["mask_features"], out["query_features"], pos_ref)):
        gi = pos_gi[bi]
        if gi.numel():
            tgt = torch.stack([batch["masks"][bi][int(j)] for j in gi.tolist()]).to(device=device, dtype=torch.float32)
            inst.append(bce_dice(pred, tgt, w["mask_pos"]))
    i_loss = torch.stack(inst).mean() if inst else out["proposal_logits"].sum() * 0.0
    return (w["heatmap"] * heat + w["objectness"] * obj + w["offset"] * off + w["foreground"] * fg_loss
            + w["boundary"] * b_loss + w["overlap"] * o_loss + w["instance"] * i_loss + w["identity"] * id_loss)
