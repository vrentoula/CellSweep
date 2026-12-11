#!/usr/bin/env python3
"""CellSweep on one or more stacks: AIS 2.5 -> PT (+ filter) -> TR -> count.

  python run_cellsweep.py --data_root DATA --stack test --out runs/cellsweep [--device cuda]

Per stack, OUT/Stack_XX/ holds
  ais/            AIS 2.5 instances and foreground maps per plane (reused if present)
  final/          the final instances per plane (instances in no kept track first, then the kept tracks' instances by track)
                  and track_map.csv (which saved instance belongs to which kept track)
  tracks.csv      one row per kept track and plane (track, z, bbox, area)
  count.json      N = number of kept tracks, refinement passes used, run times
The darkness-hill fit of TR reads the stack's full_stack/ folder (the complete focal series) when it exists, else images/.
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet OpenCV before it is imported

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from cellsweep import tr
from cellsweep.data import load_stack
from cellsweep.infer import infer_stack
from cellsweep.model import load_ais25
from cellsweep.utils import add_common_args, get_device, ikey, load_config, load_foreground, load_instances, resolve_stacks, save_tracks


def post_process(st, planes, ais_dir, cfg):
    """PT + TR on the saved AIS 2.5 instances -> (kept tracks, all instances, passes used)"""
    preds = {z: load_instances(ais_dir, z) for z in planes}
    cache = {}

    def foreground(z):
        if z not in cache:
            cache[z] = load_foreground(ais_dir, z)
        return cache[z]
    return tr.run(preds, planes, tr.Hills(st.focus_planes), foreground, cfg)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--planes", choices=["evaluated", "all"], default="evaluated",
                    help="evaluated: the annotated range of the stack; all: every plane in images/")
    a = ap.parse_args()
    cfg, device = load_config(a.config), get_device(a.device)
    net = dec = None
    for name in resolve_stacks(a.data_root, a.stack):
        st = load_stack(a.data_root, name)
        planes = sorted(st.images) if a.planes == "all" else st.evaluated
        out = Path(a.out) / name
        t0 = time.time()
        if net is None:
            net, dec = load_ais25(a.weights, device)
        with torch.no_grad():
            infer_stack(st.images, planes, net, dec, device, cfg, out / "ais", log=lambda *_: None)
        t1 = time.time()
        kept, preds, passes = post_process(st, planes, out / "ais", cfg)
        ids = {ikey(i) for t in kept.values() for i in t.values()}
        save_tracks(out / "final", planes, {z: [i for i in preds[z] if ikey(i) not in ids] for z in planes}, kept)
        pd.DataFrame([{"track": t, "z": z, "x0": i.x0, "y0": i.y0, "x1": i.x1, "y1": i.y1, "area": i.area}
                      for t, trk in sorted(kept.items()) for z, i in sorted(trk.items())]).to_csv(out / "tracks.csv", index=False)
        t2 = time.time()
        rec = {"stack": name, "N": len(kept), "planes": [planes[0], planes[-1]], "refinement_passes": passes,
               "seconds_ais25": round(t1 - t0, 1), "seconds_pt_tr": round(t2 - t1, 1), "device": str(device)}
        json.dump(rec, open(out / "count.json", "w"), indent=1)
        print(f"{name}: N = {len(kept)} ({passes} TR passes, {t2 - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
