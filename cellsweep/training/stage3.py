"""Stage 3: fine-tune the proposal branch of the stage-1 network (centre heatmap, objectness, refinement offsets).

Trained: proposal_dec3 / dec2 / dec1, proposal_heatmap_head, proposal_feature_head, proposal_validator. Frozen: the
encoder and the whole mask branch, so the stage-2 decoder's inputs are unchanged.
Data: real crops 85 % (as stage 2, without the interacting-cell preference), stage-1 synthetic crops 5 %, interaction
crops 10 % (synth_clusters.py); every 10th cached sample is held out. Flip / rot90 augmentation.
Losses (stage-1 weights): CenterNet focal heatmap loss (1.0; ignore pixels dilated 3 px excluded), objectness focal
loss (1.0; candidates on ignore pixels dropped), offset smooth-L1 on positives (0.25).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import CROP, centre_sigma, decode, draw_gaussian_max, flip_rot, representative_center
from .losses import centre_focal_loss, objectness_focal_loss, training_candidates
from .stage2 import RealPlanes, chw, pair_cache_item

TRAIN_MODULES = ["proposal_dec3", "proposal_dec2", "proposal_dec1", "proposal_heatmap_head", "proposal_feature_head",
                 "proposal_validator"]
K7 = np.ones((7, 7), np.uint8)


def cluster_cache_item(cache_dir: Path, row):
    with np.load(cache_dir / row.file) as d:
        image = decode(d["image_u16"])
        n = int(d["n"][0])
        masks = [np.unpackbits(d["masks_packed"][i])[:CROP * CROP].reshape(CROP, CROP).astype(bool) for i in range(n)]
        owned = list(d["owned"])
    return image, masks, owned, np.zeros((CROP, CROP), bool)


def batch_loss(model, items, device):
    imgs = torch.from_numpy(np.stack([np.broadcast_to(chw(it[0]), (5, CROP, CROP)) for it in items])).to(device)
    out = model(imgs)
    H, W = imgs.shape[-2:]
    tgts, valids, cents = [], [], []
    for _image, masks, targets, ignore in items:
        hm = np.zeros((H, W), np.float32)
        c = []
        for m, t in zip(masks, targets):
            if t and m.any():
                cx, cy = representative_center(m)
                draw_gaussian_max(hm, cx, cy, centre_sigma(int(m.sum())))
                c.append((cx, cy))
        tgts.append(hm)
        valids.append(~cv2.dilate(ignore.astype(np.uint8), K7).astype(bool))
        cents.append(torch.tensor(c, dtype=torch.float32, device=device).reshape(-1, 2))
    val = torch.from_numpy(np.stack(valids)[:, None]).to(device)
    l_heat = centre_focal_loss(out["proposal_logits"], torch.from_numpy(np.stack(tgts)[:, None]).to(device), val)
    cands, labels, gidx = training_candidates(out["proposal_logits"], cents)
    kc, kl, kg = [], [], []
    for bi in range(len(cands)):
        c = cands[bi]
        if c.numel():
            ci = c.round().long()
            ok = val[bi, 0, ci[:, 1].clamp(0, H - 1), ci[:, 0].clamp(0, W - 1)]
            kc.append(c[ok]), kl.append(labels[bi][ok]), kg.append(gidx[bi][ok])
        else:
            kc.append(c), kl.append(labels[bi]), kg.append(gidx[bi])
    obj, offs = model.proposal_logits_offsets(out["proposal_features"], kc)
    lo, lf = [], []
    for bi in range(len(kc)):
        lo.append(objectness_focal_loss(obj[bi], kl[bi]))
        pos = kl[bi] > 0.5
        if pos.any():
            lf.append(F.smooth_l1_loss(offs[bi][pos], cents[bi][kg[bi][pos]] - kc[bi][pos], beta=1.0))
    l_obj = torch.stack(lo).mean()
    l_off = torch.stack(lf).mean() if lf else l_obj * 0
    return l_heat + l_obj + 0.25 * l_off


def run(net, real: RealPlanes, pair_cache: Path, cluster_cache: Path, *, cfg: dict, device, out_dir: Path,
        max_iters=None, log=print):
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = pd.read_csv(pair_cache / "manifest.csv")
    clusters = pd.read_csv(cluster_cache / "manifest.csv")
    pair_ids = [i for i in range(len(pairs)) if pairs.sample_id.iloc[i] % 10 != 0]
    cluster_ids = [i for i in range(len(clusters)) if clusters.sample_id.iloc[i] % 10 != 0]
    p_real, p_pairs = cfg["p_real"], cfg["p_pairs"]

    def sample():
        u = rng.random()
        if u < p_real:
            it = None
            while it is None:
                it = real.crop(rng, int(rng.integers(len(real.planes))), interact_p=cfg["interact_p"])
            return it
        if u < p_real + p_pairs:
            return pair_cache_item(pair_cache, pairs.iloc[pair_ids[int(rng.integers(len(pair_ids)))]])
        return cluster_cache_item(cluster_cache, clusters.iloc[cluster_ids[int(rng.integers(len(cluster_ids)))]])

    net = net.to(device)
    for n_, q in net.named_parameters():
        q.requires_grad_(n_.split(".")[0] in TRAIN_MODULES)
    trainable = [q for q in net.parameters() if q.requires_grad]
    net.train()
    for n_, m_ in net.named_children():
        if n_ not in TRAIN_MODULES:
            m_.eval()
    iters = int(cfg["iters"])
    opt = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)))
    hist, run_l, t0 = [], [], time.time()
    for it in range(1, (iters if max_iters is None else min(iters, max_iters)) + 1):
        items = []
        for _ in range(int(cfg["batch"])):
            image, masks, targets, ignore = sample()
            image, masks, ignore = flip_rot(rng, image, masks, ignore)
            items.append((image, masks, targets, ignore))
        loss = batch_loss(net, items, device)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        opt.step()
        sched.step()
        run_l.append(float(loss.detach()))
        if it % 50 == 0 or it == iters or (max_iters is not None and it == max_iters):
            hist.append({"iter": it, "loss": float(np.mean(run_l)), "lr": sched.get_last_lr()[0], "minutes": (time.time() - t0) / 60})
            run_l = []
            pd.DataFrame(hist).to_csv(out_dir / "stage3_history.csv", index=False)
            if it % 500 == 0 or it == iters:
                log(f"stage3 iter {it}/{iters} loss {hist[-1]['loss']:.4f}")
    for q in net.parameters():
        q.requires_grad_(True)
    return net.eval()
