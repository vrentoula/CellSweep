#!/usr/bin/env python3
"""Train AIS 2.5, the per-plane network of CellSweep, on the dev stacks (never on a test stack).

  --stage pretrain   single-plane network on the public Omnipose bact_phase TRAINING set (--omnipose_dir); optional,
                     weights/cellsweep_pretrain_init.pt is this result
  --stage 1          AIS 2.5 network (5 planes) from the pretrained initialisation (--init)
  --stage 2          mask decoder on the frozen stage-1 network
  --stage 3          proposal-branch fine-tune; writes OUT/cellsweep_ais25.pt (network + decoder), used by
                     infer.py / run_cellsweep.py --weights
  --stage all        1, 2, 3 (default)

The released model is seed 1 trained on Stack_01-04. Synthetic crop caches and plane maps are
built once in OUT/cache and reused. --max_iters N stops every stage after N iterations (quick check of the pipeline).
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet OpenCV before it is imported

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from cellsweep.data import load_split
from cellsweep.model import save_ais25
from cellsweep.utils import REPO, add_common_args, get_device, load_config, resolve_stacks


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                         weights=False)
    ap.set_defaults(stack="dev")
    ap.add_argument("--stage", default="all", choices=["pretrain", "1", "2", "3", "all"])
    ap.add_argument("--init", default=str(REPO / "weights/cellsweep_pretrain_init.pt"),
                    help="single-plane initialisation of stage 1 (default: the released pretrained network)")
    ap.add_argument("--omnipose_dir", help="Omnipose bact_phase TRAIN folder (stage pretrain)")
    ap.add_argument("--ignore_regions", default=str(REPO / "configs/ignore_regions_dev.json"))
    ap.add_argument("--seed", type=int, default=1, help="seed S (the released model: 1)")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--max_iters", type=int, default=None, help="stop each stage after this many iterations")
    a = ap.parse_args()

    cfg = load_config(a.config)
    tc = cfg["training"]
    device = get_device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    stages = ["1", "2", "3"] if a.stage == "all" else [a.stage]
    if stages == ["pretrain"]:
        if not a.omnipose_dir:
            raise SystemExit("--stage pretrain needs --omnipose_dir")
        from cellsweep.training import pretrain
        pc = dict(tc["network"], seed=20260913 + a.seed)
        path = pretrain.run(a.omnipose_dir, cfg=pc, device=device, out_dir=out, num_workers=a.num_workers,
                            max_iters=a.max_iters, log=log)
        log(f"pretrained network: {path} (use it with --init)")
        return

    stacks = resolve_stacks(a.data_root, a.stack)
    test = set(load_split(a.data_root)["test"])
    if test & set(stacks):
        raise SystemExit(f"refusing to train on test stacks: {sorted(test & set(stacks))}")

    from cellsweep.training import stage1, stage2, stage3
    from cellsweep.training.common import JunctionDepths, PlaneMaps, load_training_set, real_e2e_junctions
    from cellsweep.training.synth_pairs import PairCacheBuilder
    from cellsweep.training.synth_clusters import ClusterCacheBuilder

    st, planes, ignore = load_training_set(a.data_root, stacks, a.ignore_regions)
    log(f"training stacks {stacks}: {len(planes)} planes, {sum(len(p.cells) for p in planes)} annotated cell-planes")
    maps = PlaneMaps(st, cfg["preprocessing"], out / "cache" / "maps")
    maps.prepare(planes, log=lambda m: None)
    junctions = real_e2e_junctions(planes)
    depths = JunctionDepths(junctions)
    net_cfg = dict(tc["network"], seed=20260913 + a.seed)
    sc = net_cfg["synthetic"]
    pair_builder = PairCacheBuilder(planes, maps, ignore, depths, out / "cache", samples=sc["samples"], seed=sc["seed"],
                                    max_instances=net_cfg["max_instances"], halo=sc["halo"],
                                    overlap_range=sc["overlap_range"], attempts=sc["attempts"],
                                    donor_patch_max=sc["donor_patch_max"])

    if "1" in stages:
        log("stage 1: AIS 2.5 network")
        stage1.run(planes, maps, ignore, junctions, depths, cfg=net_cfg, init=a.init, device=device, out_dir=out,
                   num_workers=a.num_workers, max_iters=a.max_iters, log=log)
    if "2" in stages or "3" in stages:
        net = stage1.network_from_init(out / "stage1_network.pt")
        real = stage2.RealPlanes(planes, maps, ignore)
        pair_cache = pair_builder.ensure(log)
    if "2" in stages:
        log("stage 2: mask decoder")
        stage2.run(net, real, pair_cache, cfg=dict(tc["decoder"], seed=a.seed - 1), device=device, out_dir=out,
                   max_iters=a.max_iters, log=log)
    if "3" in stages:
        log("stage 3: proposal branch")
        pc = tc["proposal"]
        clusters = ClusterCacheBuilder(planes, maps, ignore, depths, out / "cache", samples=pc["cluster_samples"],
                                       seed=pc["cluster_seed"]).ensure(log)
        net3 = stage3.run(copy.deepcopy(net), real, pair_cache, clusters, cfg=dict(pc, seed=a.seed - 1), device=device,
                          out_dir=out, max_iters=a.max_iters, log=log)
        from cellsweep.model import MaskDecoder
        dec = MaskDecoder()
        dec.load_state_dict(torch.load(out / "stage2_decoder.pt", map_location="cpu", weights_only=True)["decoder"])
        save_ais25(out / "cellsweep_ais25.pt", net3.cpu(), dec,
                   {"description": f"AIS 2.5 trained by train.py on {','.join(stacks)}, seed {a.seed}"})
        json.dump({"stacks": stacks, "seed": a.seed, "init": a.init, "max_iters": a.max_iters},
                  open(out / "train_run.json", "w"), indent=1)
        log(f"weights: {out / 'cellsweep_ais25.pt'}")


if __name__ == "__main__":
    main()
