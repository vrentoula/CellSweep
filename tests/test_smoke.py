"""Smoke tests on a tiny synthetic stack (CPU, < 1 min): weights, AIS 2.5 -> PT -> TR, metrics, one training step.
No dataset is needed."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import torch

from cellsweep import tr
from cellsweep.infer import infer_plane
from cellsweep.metrics import match_masks
from cellsweep.model import AIS25Net, load_ais25
from cellsweep.preprocess import DZ, log_map, standardise
from cellsweep.utils import REPO, load_config

SIZE, Z = 192, list(range(7))
RODS = [(60, 60, 20), (120, 80, 70), (90, 140, 150), (150, 150, 100)]       # (cx, cy, angle)


def synthetic_plane(z: int) -> np.ndarray:
    """phase-contrast-like plane: dark rods with a bright halo, darkest at z = 3"""
    img = np.full((SIZE, SIZE), 150.0, np.float32)
    depth = 80.0 * np.exp(-((z - 3) / 2.0) ** 2)
    for cx, cy, ang in RODS:
        halo = np.zeros_like(img)
        cv2.ellipse(halo, (cx, cy), (15, 7), ang, 0, 360, 1.0, -1)
        rod = np.zeros_like(img)
        cv2.ellipse(rod, (cx, cy), (12, 4), ang, 0, 360, 1.0, -1)
        img += 25.0 * cv2.GaussianBlur(halo - rod, (0, 0), 1.5) - depth * cv2.GaussianBlur(rod, (0, 0), 1.0)
    img += np.random.default_rng(z).normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO / "configs/cellsweep.yaml")


def test_weight_checksums():
    for line in (REPO / "weights/SHA256SUMS").read_text().split("\n"):
        if line.strip():
            digest, name = line.split()
            assert hashlib.sha256((REPO / "weights" / name.lstrip("*")).read_bytes()).hexdigest() == digest, name


def test_pipeline_on_tiny_stack(cfg, tmp_path):
    torch.set_num_threads(4)
    paths = {}
    for z in Z:
        paths[z] = tmp_path / f"Synthetic_Z{z:04d}.tif"
        tifffile.imwrite(paths[z], synthetic_plane(z))
    u = {z: standardise(log_map(tifffile.imread(paths[z])), cfg["preprocessing"]) for z in Z}
    net, dec = load_ais25(REPO / "weights/cellsweep_ais25.pt", "cpu")
    S = dict(cfg["inference"], tile_size=SIZE)
    preds, fg = {}, {}
    with torch.no_grad():
        for z in Z:
            five = np.stack([u[min(max(z + d, Z[0]), Z[-1])] for d in DZ])
            preds[z], maps = infer_plane(net, dec, torch.device("cpu"), five, z, S)
            fg[z] = maps["foreground"]
            assert maps["foreground"].shape == (SIZE, SIZE)
    assert sum(len(v) for v in preds.values()) > 0, "no instance found on the synthetic stack"
    kept, final, passes = tr.run(preds, Z, tr.Hills(paths), lambda z: fg[z], cfg)
    assert 1 <= passes <= cfg["refinement"]["max_passes"]
    for trk in kept.values():
        assert set(trk) <= set(Z)
    z = max(Z, key=lambda k: len(final[k]))
    assert len(match_masks(final[z], final[z], 0.5)) == len(final[z])


def test_one_training_step(cfg):
    from cellsweep.training.losses import network_loss
    torch.manual_seed(0)
    net = AIS25Net()
    S = 96
    m1 = torch.zeros(S, S)
    m1[30:40, 20:60] = 1
    m2 = torch.zeros(S, S)
    m2[35:45, 50:80] = 1
    heat = torch.zeros(1, 1, S, S)
    heat[0, 0, 35, 40] = heat[0, 0, 40, 65] = 1.0
    batch = {"image": torch.rand(1, 5, S, S), "center_heatmap": heat, "foreground": torch.clamp(m1 + m2, 0, 1)[None, None],
             "masks": [[m1, m2]], "dense_masks": [[m1, m2]], "centers": [torch.tensor([[40.0, 35.0], [65.0, 40.0]])],
             "overlap_pairs": [torch.tensor([[0, 1]])]}
    out = net(batch["image"])
    loss = network_loss(net, out, batch, torch.device("cpu"), cfg["training"]["network"]["loss"])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
