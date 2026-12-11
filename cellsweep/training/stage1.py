"""Stage 1: the AIS 2.5 network (5-plane input) on the dev stacks.

Initialisation: the single-plane pretrained network; its stem is widened to the 5 input planes (centre plane = the
pretrained kernel, neighbour planes = 0, so the widened network starts as the single-plane one).
Data per epoch (fixed budget): half real crops, half cached synthetic crops (synth_pairs.py).
Real crops (384 px, planes z-2..z+2): 90 % centred on a random cell (+-18 % jitter), 20 % of all crops centred on a real
end-to-end junction (+-60 px); crops touching an ignore region are redrawn. Targets: every cell whose centre lies in the
crop (at most 32, largest first) gets a centre Gaussian and an amodal mask; foreground / boundary / overlap use all
cells reaching the crop. Augmentation: flips, rot90, gamma / contrast / brightness / noise.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..model import N_PLANES, AIS25Net
from ..preprocess import CENTRE
from .common import (CROP, PlaneMaps, TrainPlane, centre_sigma, decode, draw_gaussian_max, geometric, photometric,
                     rasterize_in_crop, unpack_masks)
from .losses import network_loss
from .synth_pairs import overlap_pairs

E2E_SHARE = 0.20
E2E_JITTER_PX = 60


def sample_dict(image, owned, dense, centers, source):
    heat = np.zeros((CROP, CROP), np.float32)
    fg = np.zeros_like(heat)
    for m in dense:
        fg = np.maximum(fg, np.asarray(m, np.float32))
    for m, (cx, cy) in zip(owned, centers):
        draw_gaussian_max(heat, int(cx), int(cy), centre_sigma(int(np.count_nonzero(m))))
    return {"image": torch.from_numpy(np.ascontiguousarray(image, np.float32)),
            "center_heatmap": torch.from_numpy(heat[None]), "foreground": torch.from_numpy(fg[None]),
            "masks": [torch.from_numpy(np.asarray(m, np.float32)) for m in owned],
            "dense_masks": [torch.from_numpy(np.asarray(m, np.float32)) for m in dense],
            "centers": torch.tensor(centers, dtype=torch.float32).reshape(-1, 2),
            "overlap_pairs": torch.tensor(overlap_pairs(owned), dtype=torch.long).reshape(-1, 2), "source": source}


def cap_owned(owned, centers, max_instances):
    """keep the max_instances largest centre-owned cells (ties: nearest to the crop centre)"""
    if len(owned) <= max_instances:
        return owned, centers
    c = np.array([CROP / 2, CROP / 2], np.float32)
    order = sorted(range(len(owned)), key=lambda i: (-int(owned[i].sum()), np.linalg.norm(np.asarray(centers[i], np.float32) - c)))
    order = order[:max_instances]
    return [owned[i] for i in order], [centers[i] for i in order]


class RealCrops(Dataset):
    def __init__(self, planes: List[TrainPlane], maps: PlaneMaps, ignore, junctions, *, samples, seed,
                 positive_fraction=0.9, max_instances=32):
        self.planes, self.maps, self.ignore = planes, maps, ignore
        self.samples, self.seed, self.pos, self.max_instances = samples, seed, positive_fraction, max_instances
        idx = {(p.stack, p.z): i for i, p in enumerate(planes)}
        self.junctions = [(idx[(s, z)], x, y) for s, z, x, y, _ in junctions if (s, z) in idx]
        self.epoch = 0

    def __len__(self):
        return self.samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _origin(self, rng):
        p = self.planes[int(rng.integers(0, len(self.planes)))]
        H, W = self.maps.raw(p.stack, p.z).shape
        if p.cells and rng.random() < self.pos:
            cx, cy = p.cells[int(rng.integers(0, len(p.cells)))].center
            j = 0.18 * CROP
            x0 = max(0, min(int(round(cx - CROP / 2 + rng.uniform(-j, j))), W - CROP))
            y0 = max(0, min(int(round(cy - CROP / 2 + rng.uniform(-j, j))), H - CROP))
        else:
            x0, y0 = int(rng.integers(0, W - CROP + 1)), int(rng.integers(0, H - CROP + 1))
        return p, x0, y0

    def _select(self, rng):
        if rng.random() < E2E_SHARE:
            for _ in range(20):
                if not self.junctions:
                    break
                pi, x, y = self.junctions[int(rng.integers(len(self.junctions)))]
                p = self.planes[pi]
                H, W = self.maps.raw(p.stack, p.z).shape
                x0 = int(np.clip(x - CROP / 2 + rng.uniform(-E2E_JITTER_PX, E2E_JITTER_PX), 0, W - CROP))
                y0 = int(np.clip(y - CROP / 2 + rng.uniform(-E2E_JITTER_PX, E2E_JITTER_PX), 0, H - CROP))
                if not self.ignore.crop_overlaps(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP):
                    return p, x0, y0
        for _ in range(500):
            p, x0, y0 = self._origin(rng)
            if not self.ignore.crop_overlaps(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP):
                return p, x0, y0
        raise RuntimeError("no crop outside the ignore regions after 500 draws")

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + int(index) * 7919)
        p, x0, y0 = self._select(rng)
        image = self.maps.five(p.stack, p.z, x0, y0, x0 + CROP, y0 + CROP)
        owned, centers, dense = [], [], []
        for c in p.cells:
            m = rasterize_in_crop(c.points, x0, y0, CROP)
            if not m.any():
                continue
            dense.append(m)
            gx, gy = c.center
            if x0 <= gx < x0 + CROP and y0 <= gy < y0 + CROP:
                owned.append(m)
                centers.append((gx - x0, gy - y0))
        owned, centers = cap_owned(owned, centers, self.max_instances)
        image, comb, centers = geometric(image, owned + dense, centers, rng)
        owned, dense = comb[:len(owned)], comb[len(owned):]
        return sample_dict(photometric(image, rng), owned, dense, centers, "real")


class PairCacheCrops(Dataset):
    """cached synthetic crops (single plane, repeated over the 5 input planes in the collate function)"""

    def __init__(self, cache_dir, seed):
        self.dir = Path(cache_dir)
        self.table = pd.read_csv(self.dir / "manifest.csv")
        self.seed, self.epoch = int(seed), 0

    def __len__(self):
        return len(self.table)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        r = self.table.iloc[int(index) % len(self.table)]
        with np.load(self.dir / r["file"]) as d:
            image = decode(d["image_u16"])[None]
            no, nd = int(d["owned_count"][0]), int(d["dense_count"][0])
            owned = unpack_masks(d["owned_packed"], no, CROP, CROP)
            dense = unpack_masks(d["dense_packed"], nd, CROP, CROP)
            centers = [(int(x), int(y)) for x, y in d["centers"].tolist()]
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + int(index) * 15485863)
        image, comb, centers = geometric(image, owned + dense, centers, rng)
        return sample_dict(photometric(image, rng), comb[:no], comb[no:], centers, "synthetic")


class Mixed(Dataset):
    """a fixed number of samples per epoch; each is synthetic with probability `synthetic_fraction`"""

    def __init__(self, real, synthetic, samples, synthetic_fraction, seed):
        self.real, self.syn, self.samples, self.frac, self.seed, self.epoch = real, synthetic, samples, synthetic_fraction, seed, 0

    def __len__(self):
        return self.samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.real.set_epoch(epoch)
        self.syn.set_epoch(epoch)

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * 32452843 + int(index) * 49999)
        if rng.random() < self.frac:
            return self.syn[int(rng.integers(0, len(self.syn)))]
        return self.real[index]


def collate(batch: Sequence[dict], planes: int = N_PLANES) -> dict:
    imgs = [b["image"] if b["image"].shape[0] == planes else b["image"].expand(planes, -1, -1) for b in batch]
    out = {k: torch.stack([b[k] for b in batch]) for k in ("center_heatmap", "foreground")}
    out["image"] = torch.stack(imgs)
    for k in ("masks", "dense_masks", "centers", "overlap_pairs", "source"):
        out[k] = [b[k] for b in batch]
    return out


# ---------------------------------------------------------------------------------------------------------------- model
def widen_stem(state: Dict[str, torch.Tensor], planes: int = N_PLANES) -> Dict[str, torch.Tensor]:
    """single-plane state -> 5-plane state: the stem kernels sit on the centre plane, neighbour kernels are 0"""
    out = dict(state)
    for k in ("stem.conv1.weight", "stem.skip.weight"):
        w = state[k]
        assert w.shape[1] == 1, (k, tuple(w.shape))
        new = torch.zeros((w.shape[0], planes) + tuple(w.shape[2:]), dtype=w.dtype)
        new[:, CENTRE:CENTRE + 1] = w
        out[k] = new
    return out


def init_random(net: AIS25Net) -> AIS25Net:
    """random initialisation (pretraining): Kaiming convolutions, Xavier linear layers, a low-prior centre heatmap and
    a 'no cell' objectness prior"""
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    nn.init.normal_(net.proposal_heatmap_head[-1].weight, mean=0.0, std=1e-5)
    nn.init.constant_(net.proposal_heatmap_head[-1].bias, -2.2)
    with torch.no_grad():
        nn.init.zeros_(net.proposal_validator[-1].weight)
        net.proposal_validator[-1].bias.zero_()
        net.proposal_validator[-1].bias[0] = -2.0
    return net


def network_from_init(path) -> AIS25Net:
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    cfg = dict(ck["network_config"])
    state = ck["network"]
    if cfg["in_planes"] == 1:
        state, cfg["in_planes"] = widen_stem(state), N_PLANES
    net = AIS25Net(**cfg)
    net.load_state_dict(state, strict=True)
    return net


# ---------------------------------------------------------------------------------------------------------------- loop
def fit(net: AIS25Net, dataset, *, cfg: dict, device, out_dir: Path, tag: str, collate_fn, num_workers=2,
        max_iters=None, log=print) -> AIS25Net:
    """AdamW + cosine schedule per epoch, gradient accumulation, gradient clipping 5.0, fp32"""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"] % 2 ** 32)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", drop_last=True, collate_fn=collate_fn,
                        **({"prefetch_factor": 2} if num_workers > 0 else {}))
    net = net.to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["epochs"], 1), eta_min=cfg["lr"] * 0.05)
    acc, hist, it, t0 = int(cfg["grad_accum"]), [], 0, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        dataset.set_epoch(epoch)
        opt.zero_grad(set_to_none=True)
        losses = []
        for bi, batch in enumerate(loader):
            out = net(batch["image"].to(device, dtype=torch.float32))
            loss = network_loss(net, out, batch, device, cfg["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {bi}")
            (loss / acc).backward()
            losses.append(float(loss.detach()))
            it += 1
            last = max_iters is not None and it >= max_iters
            if (bi + 1) % acc == 0 or bi + 1 == len(loader) or last:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if last:
                break
        sched.step()
        hist.append({"epoch": epoch, "loss": float(np.mean(losses)), "lr": opt.param_groups[0]["lr"],
                     "minutes": (time.time() - t0) / 60})
        pd.DataFrame(hist).to_csv(out_dir / f"{tag}_history.csv", index=False)
        log(f"{tag} epoch {epoch}/{cfg['epochs']} loss {hist[-1]['loss']:.4f}")
        if max_iters is not None and it >= max_iters:
            break
    return net.eval()


def save_network(path, net: AIS25Net, description: str) -> None:
    cfg = dict(in_planes=net.in_planes, c1=net.c1, c2=net.c2, c3=net.c3, c4=net.c4, mask_dim=net.mask_dim,
               proposal_refine_max_px=net.proposal_refine_max_px)
    torch.save({"network_config": cfg, "network": net.state_dict(), "description": description}, str(path))


def run(planes, maps, ignore, junctions, depths, *, cfg: dict, init, device, out_dir: Path, num_workers=2,
        max_iters=None, log=print) -> AIS25Net:
    from .synth_pairs import PairCacheBuilder
    s = cfg["synthetic"]
    cache = PairCacheBuilder(planes, maps, ignore, depths, out_dir / "cache", samples=s["samples"], seed=s["seed"],
                             max_instances=cfg["max_instances"], halo=s["halo"], overlap_range=s["overlap_range"],
                             attempts=s["attempts"], donor_patch_max=s["donor_patch_max"]).ensure(log)
    seed = cfg["seed"]
    real = RealCrops(planes, maps, ignore, junctions, samples=cfg["samples_per_epoch"], seed=seed,
                     positive_fraction=cfg["positive_fraction"], max_instances=cfg["max_instances"])
    data = Mixed(real, PairCacheCrops(cache, seed + 700001), cfg["samples_per_epoch"], s["fraction"], seed + 900001)
    net = network_from_init(init)
    net = fit(net, data, cfg=cfg, device=device, out_dir=out_dir, tag="stage1", collate_fn=collate,
              num_workers=num_workers, max_iters=max_iters, log=log)
    save_network(out_dir / "stage1_network.pt", net, "AIS 2.5 network after training stage 1")
    json.dump({"cache": str(cache), "init": str(init), "config": cfg}, open(out_dir / "stage1_run.json", "w"), indent=1)
    return net
