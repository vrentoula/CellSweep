#!/usr/bin/env python3
"""AIS 2.5 only: per-plane amodal instances (and the foreground probability) of every evaluated plane of each stack.

  python infer.py --data_root DATA --stack test --out runs/cellsweep [--device cuda]
writes OUT/Stack_XX/ais/instances_Z####.npz and maps_Z####.npz (resumable). run_cellsweep.py calls the same step.
--planes all: every plane in images/ instead of the evaluated range.
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet OpenCV before it is imported

import argparse
import time
from pathlib import Path

import torch

from cellsweep.data import load_stack
from cellsweep.infer import infer_stack
from cellsweep.model import load_ais25
from cellsweep.utils import add_common_args, get_device, load_config, resolve_stacks


def planes_of(st, which):
    return sorted(st.images) if which == "all" else st.evaluated


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--planes", choices=["evaluated", "all"], default="evaluated")
    a = ap.parse_args()
    cfg, device = load_config(a.config), get_device(a.device)
    net, dec = load_ais25(a.weights, device)
    for name in resolve_stacks(a.data_root, a.stack):
        st = load_stack(a.data_root, name)
        t0 = time.time()
        print(f"{name}: AIS 2.5 on {len(planes_of(st, a.planes))} planes", flush=True)
        with torch.no_grad():
            infer_stack(st.images, planes_of(st, a.planes), net, dec, device, cfg, Path(a.out) / name / "ais")
        print(f"{name}: done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
