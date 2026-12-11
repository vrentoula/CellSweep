"""AIS 2.5 network: a 2.5D proposal + amodal-mask network (5 input planes) and its neighbour-aware mask decoder.

AIS25Net      encoder on planes z-2..z+2 (5 channels), a proposal decoder (centre heatmap, objectness / sub-pixel offset
              of each heatmap peak) and a dense decoder (foreground, boundary, overlap maps; mask features).
MaskDecoder   per accepted centre, a 64 x 64 window of [mask features, centre-plane input, boundary, overlap, a Gaussian
              at this centre, Gaussians at the other centres, the other instances' masks] -> one amodal mask; two
              passes (pass 1 without, pass 2 with the other instances' pass-1 masks).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PLANES = 5


# ---------------------------------------------------------------------------------------------------------------- blocks
def group_count(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(group_count(cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(group_count(cout), cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual, inplace=True)


class DownBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.down = nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False)
        self.norm = nn.GroupNorm(group_count(cout), cout)
        self.block = ResidualBlock(cout, cout)

    def forward(self, x):
        return self.block(F.silu(self.norm(self.down(x)), inplace=True))


def _head(c):
    return nn.Sequential(ResidualBlock(c, c), nn.Conv2d(c, 1, 1))


def _up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def _sample(features, pts):
    """bilinear feature vectors (n, C) of one image's features (1, C, h, w) at points (n, 2) = (x, y)"""
    h, w = features.shape[-2:]
    cx, cy = pts[:, 0].clamp(0, w - 1), pts[:, 1].clamp(0, h - 1)
    grid = torch.stack([2.0 * cx / max(w - 1, 1) - 1.0, 2.0 * cy / max(h - 1, 1) - 1.0], -1).view(1, -1, 1, 2)
    return F.grid_sample(features, grid, mode="bilinear", align_corners=True)[0, :, :, 0].transpose(0, 1)


# ---------------------------------------------------------------------------------------------------------------- AIS 2.5
class AIS25Net(nn.Module):
    def __init__(self, *, in_planes: int = N_PLANES, c1: int = 24, c2: int = 40, c3: int = 64, c4: int = 96,
                 mask_dim: int = 24, proposal_refine_max_px: float = 8.0):
        super().__init__()
        self.in_planes, self.c1, self.c2, self.c3, self.c4, self.mask_dim = in_planes, c1, c2, c3, c4, mask_dim
        self.proposal_refine_max_px = float(proposal_refine_max_px)
        self.stem = ResidualBlock(in_planes, c1)
        self.down2 = DownBlock(c1, c2)
        self.down3 = DownBlock(c2, c3)
        self.down4 = DownBlock(c3, c4)
        # dense / amodal decoder
        self.dec3 = ResidualBlock(c4 + c3, c3)
        self.dec2 = ResidualBlock(c3 + c2, c2)
        self.dec1 = ResidualBlock(c2 + c1, c1)
        self.foreground_head = _head(c1)
        self.boundary_head = _head(c1)
        self.overlap_head = _head(c1)
        self.mask_features = nn.Sequential(nn.Conv2d(c1, mask_dim, 3, padding=1, bias=False),
                                           nn.GroupNorm(group_count(mask_dim), mask_dim), nn.SiLU(inplace=True))
        self.query_features = nn.Sequential(nn.Conv2d(c1, c1, 3, padding=1, bias=False),
                                            nn.GroupNorm(group_count(c1), c1), nn.SiLU(inplace=True))
        self.kernel_mlp = nn.Sequential(nn.Linear(c1, 64), nn.SiLU(inplace=True), nn.Linear(64, mask_dim + 3))
        # proposal decoder
        self.proposal_dec3 = ResidualBlock(c4 + c3, c3)
        self.proposal_dec2 = ResidualBlock(c3 + c2, c2)
        self.proposal_dec1 = ResidualBlock(c2 + c1, c1)
        self.proposal_heatmap_head = _head(c1)
        self.proposal_feature_head = nn.Sequential(nn.Conv2d(c1, c1, 3, padding=1, bias=False),
                                                   nn.GroupNorm(group_count(c1), c1), nn.SiLU(inplace=True))
        self.proposal_validator = nn.Sequential(nn.Linear(c1, 64), nn.SiLU(inplace=True), nn.Linear(64, 3))

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """image (B, in_planes, H, W); a single-plane image (B, 1, H, W) is repeated over the planes"""
        if image.shape[1] == 1 and self.in_planes > 1:
            image = image.expand(-1, self.in_planes, -1, -1)
        e1 = self.stem(image)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        e4 = self.down4(e3)
        p3 = self.proposal_dec3(torch.cat([_up(e4, e3), e3], 1))
        p2 = self.proposal_dec2(torch.cat([_up(p3, e2), e2], 1))
        p1 = self.proposal_dec1(torch.cat([_up(p2, e1), e1], 1))
        d3 = self.dec3(torch.cat([_up(e4, e3), e3], 1))
        d2 = self.dec2(torch.cat([_up(d3, e2), e2], 1))
        d1 = self.dec1(torch.cat([_up(d2, e1), e1], 1))
        return {"proposal_logits": self.proposal_heatmap_head(p1), "proposal_features": self.proposal_feature_head(p1),
                "foreground_logits": self.foreground_head(d1), "boundary_logits": self.boundary_head(d1),
                "overlap_logits": self.overlap_head(d1), "mask_features": self.mask_features(d1),
                "query_features": self.query_features(d1)}

    def proposal_logits_offsets(self, proposal_features, candidates_per_batch) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """objectness logit and bounded sub-pixel offset of every candidate"""
        objectness, offsets = [], []
        for bi, pts in enumerate(candidates_per_batch):
            if pts.numel() == 0:
                objectness.append(proposal_features.new_zeros((0,)))
                offsets.append(proposal_features.new_zeros((0, 2)))
                continue
            raw = self.proposal_validator(_sample(proposal_features[bi:bi + 1], pts.to(proposal_features)))
            objectness.append(raw[:, 0])
            offsets.append(torch.tanh(raw[:, 1:3]) * self.proposal_refine_max_px)
        return objectness, offsets

    @staticmethod
    def refine_candidates(candidates_per_batch, offsets_per_batch, *, h: int, w: int) -> List[torch.Tensor]:
        out = []
        for c, o in zip(candidates_per_batch, offsets_per_batch):
            if c.numel() == 0:
                out.append(c)
                continue
            r = c + o
            out.append(torch.stack([r[:, 0].clamp(0, w - 1), r[:, 1].clamp(0, h - 1)], 1))
        return out

    def query_vectors_from_centers(self, query_features, centers_per_batch) -> List[torch.Tensor]:
        """query feature vectors at given centres (used by the training loss)"""
        return [query_features.new_zeros((0, query_features.shape[1])) if c.numel() == 0
                else _sample(query_features[bi:bi + 1], c.to(query_features)) for bi, c in enumerate(centers_per_batch)]

    def instance_logits_from_centers(self, mask_features, query_features, centers_per_batch, *,
                                     coordinate_scale: float = 64.0) -> List[torch.Tensor]:
        """dynamic-kernel mask logits (n, H, W) per image (first training stage; inference uses MaskDecoder)"""
        b, c, h, w = mask_features.shape
        yy, xx = torch.meshgrid(torch.arange(h, device=mask_features.device, dtype=mask_features.dtype),
                                torch.arange(w, device=mask_features.device, dtype=mask_features.dtype), indexing="ij")
        outputs = []
        for bi in range(b):
            centers = centers_per_batch[bi]
            if centers.numel() == 0:
                outputs.append(mask_features.new_zeros((0, h, w)))
                continue
            centers = centers.to(mask_features)
            cx, cy = centers[:, 0].clamp(0, w - 1), centers[:, 1].clamp(0, h - 1)
            params = self.kernel_mlp(_sample(query_features[bi:bi + 1], centers))
            weights, bias = params[:, :self.mask_dim + 2], params[:, self.mask_dim + 2]
            rel_x = (xx[None] - cx[:, None, None]) / float(coordinate_scale)
            rel_y = (yy[None] - cy[:, None, None]) / float(coordinate_scale)
            logits = (torch.einsum("nc,chw->nhw", weights[:, :self.mask_dim], mask_features[bi])
                      + weights[:, self.mask_dim:self.mask_dim + 1, None] * rel_x
                      + weights[:, self.mask_dim + 1:self.mask_dim + 2, None] * rel_y + bias[:, None, None])
            outputs.append(logits)
        return outputs


def detect_proposal_candidates(proposal_logits, *, max_peaks: int, min_score: float = 0.0, nms_kernel: int = 5):
    """top-K local maxima (value >= its 5 x 5 max-pool) of the centre heatmap, per image, as (x, y) float"""
    prob = torch.sigmoid(proposal_logits)
    pooled = F.max_pool2d(prob, kernel_size=nms_kernel, stride=1, padding=nms_kernel // 2)
    keep = prob >= pooled - 1e-7
    results = []
    for bi in range(prob.shape[0]):
        ys, xs = torch.nonzero(keep[bi, 0], as_tuple=True)
        scores = prob[bi, 0, ys, xs]
        if min_score > 0:
            valid = scores >= float(min_score)
            xs, ys, scores = xs[valid], ys[valid], scores[valid]
        if len(xs) == 0:
            results.append(prob.new_zeros((0, 2)))
            continue
        order = torch.argsort(scores, descending=True)[:int(max_peaks)]
        results.append(torch.stack([xs[order], ys[order]], 1).float())
    return results


# ---------------------------------------------------------------------------------------------------------------- mask decoder
WIN = 64
HALF = WIN // 2
SIGMA = 3.0
DEC_IN_CH = 24 + 1 + 1 + 1 + 3      # mask features, centre-plane input, boundary, overlap, self, others, others' masks


class _DecRes(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.n1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.silu(x + y)


class MaskDecoder(nn.Module):
    """small residual U-Net on a 64 x 64 window per centre"""

    def __init__(self, in_ch: int = DEC_IN_CH, w=(32, 48, 64)):
        super().__init__()
        a, b, c = w
        self.stem = nn.Sequential(nn.Conv2d(in_ch, a, 3, padding=1), nn.GroupNorm(8, a), nn.SiLU())
        self.e1 = _DecRes(a)
        self.d1 = nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.SiLU())
        self.e2 = _DecRes(b)
        self.d2 = nn.Sequential(nn.Conv2d(b, c, 3, stride=2, padding=1), nn.GroupNorm(8, c), nn.SiLU())
        self.mid = nn.Sequential(_DecRes(c), _DecRes(c))
        self.u2 = nn.Sequential(nn.Conv2d(c + b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), _DecRes(b))
        self.u1 = nn.Sequential(nn.Conv2d(b + a, a, 3, padding=1), nn.GroupNorm(8, a), nn.SiLU(), _DecRes(a))
        self.out = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        s1 = self.e1(self.stem(x))
        s2 = self.e2(self.d1(s1))
        m = self.mid(self.d2(s2))
        y = self.u2(torch.cat([_up(m, s2), s2], 1))
        y = self.u1(torch.cat([_up(y, s1), s1], 1))
        return self.out(y)


def window_index(centres, device):
    """centres (n, 2) float (x, y) -> integer centres and padded-coordinate grids Y, X (n, WIN, WIN)"""
    ci = torch.round(centres).long()
    d = torch.arange(-HALF, HALF, device=device)
    Y = ci[:, 1, None, None] + d[None, :, None] + HALF
    X = ci[:, 0, None, None] + d[None, None, :] + HALF
    return ci, Y.expand(-1, WIN, WIN), X.expand(-1, WIN, WIN)


def crop_windows(t, Y, X):
    """t (C, H, W) -> (n, C, WIN, WIN) zero-padded windows"""
    tp = F.pad(t, (HALF, HALF, HALF, HALF))
    return tp[:, Y, X].permute(1, 0, 2, 3)


def gaussians(centres, ci, others_valid=None):
    """SELF and OTHERS Gaussian channels, each (n, 1, WIN, WIN)"""
    dev = centres.device
    d = torch.arange(-HALF, HALF, device=dev, dtype=centres.dtype)
    off = centres - ci.to(centres.dtype)
    gs = torch.exp(-((d[None, None, :] - off[:, 0, None, None]) ** 2 + (d[None, :, None] - off[:, 1, None, None]) ** 2)
                   / (2 * SIGMA ** 2))
    n = centres.shape[0]
    if n < 2:
        return gs[:, None], torch.zeros_like(gs)[:, None]
    rel = centres[None, :, :] - ci[:, None, :].to(centres.dtype)
    near = (rel.abs().amax(-1) < HALF + 3 * SIGMA) & ~torch.eye(n, dtype=torch.bool, device=dev)
    if others_valid is not None:
        near &= others_valid[None, :]
    go = torch.zeros_like(gs)
    ii, jj = torch.nonzero(near, as_tuple=True)
    if len(ii):
        r = rel[ii, jj]
        g = torch.exp(-((d[None, None, :] - r[:, 0, None, None]) ** 2 + (d[None, :, None] - r[:, 1, None, None]) ** 2)
                      / (2 * SIGMA ** 2))
        go = go.index_reduce_(0, ii, g, "amax", include_self=True)
    return gs[:, None], go[:, None]


def others_from_canvas(stack_masks, owner_index, Y, X):
    """max over the OTHER instances' full-size soft masks (m, H, W) in each centre's window, (n, 1, WIN, WIN)"""
    m = stack_masks.shape[0]
    if m == 0:
        return torch.zeros((Y.shape[0], 1, WIN, WIN), device=Y.device)
    if m == 1:
        v1, i1 = stack_masks[0:1], torch.zeros_like(stack_masks[0:1], dtype=torch.long)
        v2 = torch.zeros_like(v1)
    else:
        top = stack_masks.topk(2, dim=0)
        v1, i1, v2 = top.values[0:1], top.indices[0:1], top.values[1:2]
    w1 = crop_windows(v1, Y, X)[:, 0]
    wi = crop_windows(i1.to(stack_masks.dtype) + 1, Y, X)[:, 0] - 1
    w2 = crop_windows(v2, Y, X)[:, 0]
    return torch.where(wi == owner_index[:, None, None].to(wi.dtype), w2, w1)[:, None]


def paste_windows(prob_windows, Y, X, H, W):
    """(n, WIN, WIN) window probabilities -> (n, H, W) full canvases"""
    n = prob_windows.shape[0]
    canvas = torch.zeros((n, H + 2 * HALF, W + 2 * HALF), device=prob_windows.device, dtype=prob_windows.dtype)
    idx = torch.arange(n, device=prob_windows.device)[:, None, None].expand(-1, WIN, WIN)
    canvas[idx, Y, X] = prob_windows
    return canvas[:, HALF:HALF + H, HALF:HALF + W]


def build_decoder_input(feat, image, boundary, overlap, centres, others_masks_win, others_valid=None):
    """feat (24, H, W), image / boundary / overlap (1, H, W) -> (n, DEC_IN_CH, WIN, WIN) and the window grids"""
    if image.shape[0] != 1:                      # the decoder sees the centre plane only
        image = image[N_PLANES // 2:N_PLANES // 2 + 1]
    ci, Y, X = window_index(centres, feat.device)
    base = crop_windows(torch.cat([feat, image, boundary, overlap], 0), Y, X)
    gs, go = gaussians(centres, ci, others_valid)
    if others_masks_win is None:
        others_masks_win = torch.zeros_like(gs)
    return torch.cat([base, gs, go, others_masks_win], 1), ci, Y, X


@torch.no_grad()
def decode_two_pass(head, feat, image, boundary, overlap, centres, chunk: int = 256):
    """inference: pass-1 and pass-2 window probabilities (n, WIN, WIN)"""
    H, W = feat.shape[-2:]
    if centres.shape[0] == 0:
        z = torch.zeros((0, WIN, WIN), device=feat.device)
        return z, z
    x1, ci, Y, X = build_decoder_input(feat, image, boundary, overlap, centres, None)
    p1 = torch.cat([torch.sigmoid(head(x1[i:i + chunk]))[:, 0] for i in range(0, len(x1), chunk)], 0)
    om = others_from_canvas(paste_windows(p1, Y, X, H, W), torch.arange(centres.shape[0], device=feat.device), Y, X)
    x2 = torch.cat([x1[:, :-1], om], 1)
    p2 = torch.cat([torch.sigmoid(head(x2[i:i + chunk]))[:, 0] for i in range(0, len(x2), chunk)], 0)
    return p1, p2


# ---------------------------------------------------------------------------------------------------------------- weights
def load_ais25(path, device="cpu"):
    """-> (AIS25Net, MaskDecoder) in eval mode, from a released weight file"""
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    net = AIS25Net(**ck["network_config"])
    net.load_state_dict(ck["network"], strict=True)
    dec = MaskDecoder(**ck.get("decoder_config", {}))
    dec.load_state_dict(ck["decoder"], strict=True)
    return net.to(device).eval(), dec.to(device).eval()


def save_ais25(path, net: AIS25Net, dec: MaskDecoder, extra: dict | None = None) -> None:
    cfg = dict(in_planes=net.in_planes, c1=net.c1, c2=net.c2, c3=net.c3, c4=net.c4, mask_dim=net.mask_dim,
               proposal_refine_max_px=net.proposal_refine_max_px)
    torch.save({"network_config": cfg, "network": net.state_dict(), "decoder": dec.state_dict(), **(extra or {})}, str(path))
