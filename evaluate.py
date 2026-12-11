#!/usr/bin/env python3
"""Score a CellSweep run against the annotations.

  python evaluate.py --data_root DATA --stack test --out runs/cellsweep
      final tracks of every stack (run_cellsweep.py output) -> OUT/evaluation/{metrics.csv, per_stack.csv, cells.csv}
      and a summary: HOTA, CT (TP / FP / FN), precision, recall, TRA, DET, F1@0.5 / 0.75, SEG, dN = N - GT cells
  python evaluate.py ... --ais_middle_plane
      AIS 2.5 alone (no PT / TR) on the middle plane of each stack's evaluated range (segmentation only)
The dev stacks' ignore regions (configs/ignore_regions_dev.json) are applied; the test stacks have none.
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet OpenCV before it is imported

import argparse
from pathlib import Path

import pandas as pd

from cellsweep import metrics as M
from cellsweep.categories import cell_category, classify_stack
from cellsweep.data import IgnoreRegions, gt_instances, gt_polygons, load_stack
from cellsweep.utils import REPO, add_common_args, load_instances, load_tracks, resolve_stacks

SHOW = ["GT cells", "HOTA", "CT", "CT TP", "CT FP", "CT FN", "Precision", "Recall", "TRA", "DET", "F1@0.50", "F1@0.75", "SEG",
        "mostly tracked", "partially tracked", "mostly lost", "kept tracks", "count error"]


def evaluate_stack(data_root, name, run_dir, ignore, ais_middle_plane=False):
    st = load_stack(data_root, name)
    polys = gt_polygons(st)
    cat = classify_stack(polys)
    gt = gt_instances(st, cat)
    per_cell = {}
    for g in gt:
        per_cell.setdefault(int(g.track_id), []).append(g.category)
    cell_cat = {c: cell_category(v) for c, v in per_cell.items()}
    if ais_middle_plane:
        z = (st.evaluated[0] + st.evaluated[-1]) // 2
        preds = {z: load_instances(run_dir / "ais", z)}
        g_, f_ = M.seg_stack(name, [z], preds, gt, cell_cat, ignore)
        return {"stack": name, "z": z, "seg_gt": g_, "seg_fp": f_}
    planes = st.evaluated
    preds, kept = load_tracks(run_dir / "final", planes)
    g_, f_ = M.seg_stack(name, planes, preds, gt, cell_cat, ignore)
    gt_tracks = {}
    for g in gt:
        if not ignore.ignored(name, g):
            gt_tracks.setdefault(int(g.track_id), {})[g.z] = g
    out = M.track_stack(name, planes, preds, kept, gt_tracks, cell_cat, ignore)
    out.update(stack=name, seg_gt=g_, seg_fp=f_)
    return out


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), weights=False)
    ap.add_argument("--ignore_regions", default=str(REPO / "configs/ignore_regions_dev.json"))
    ap.add_argument("--ais_middle_plane", action="store_true")
    a = ap.parse_args()
    ignore = IgnoreRegions(a.ignore_regions)
    names = resolve_stacks(a.data_root, a.stack)
    res = [evaluate_stack(a.data_root, n, Path(a.out) / n, ignore, a.ais_middle_plane) for n in names]
    ev = Path(a.out) / "evaluation"
    ev.mkdir(parents=True, exist_ok=True)
    if a.ais_middle_plane:
        g = pd.DataFrame([r for x in res for r in x["seg_gt"]])
        f = pd.DataFrame([r for x in res for r in x["seg_fp"]])
        rows = [{"stacks": "ALL", **M.seg_metrics(g, f)}] + [{"stacks": f"{x['stack']} Z{x['z']}", **M.seg_metrics(
            g[g["stack"] == x["stack"]], f[f["stack"] == x["stack"]] if len(f) else f)} for x in res]
        tab = pd.DataFrame(rows)
        tab.to_csv(ev / "ais_middle_plane.csv", index=False)
        r = tab.iloc[0]
        print(f"AIS 2.5, middle planes ({len(res)} stacks): TP / FP / FN @0.5 = {r['TP@0.50']} / {r['FP@0.50']} / {r['FN@0.50']}, "
              f"F1@0.5 = {r['F1@0.50']:.3f}, SEG = {r['SEG']:.3f}")
        return
    tab = M.summarise(res)
    tab.to_csv(ev / "metrics.csv", index=False)
    pd.DataFrame([r for x in res for r in x["cells"]]).drop(columns=["hota_tp", "hota_fn", "hota_ass"]).to_csv(ev / "cells.csv", index=False)
    show = tab[[c for c in ["stacks", "category"] + SHOW if c in tab.columns]]
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
