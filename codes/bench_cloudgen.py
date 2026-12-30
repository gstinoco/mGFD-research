"""
codes.bench_cloudgen - Controlled 12-Case CloudGenerator Benchmark

Overview:
    Runs the 12 controlled lake point-cloud generation benchmarks across
    ``Zirahuen``, ``Patzcuaro``, ``Ness``, ``Huron``, and ``Titicaca`` using the
    active Numba-accelerated ``mGFD.cloud_generator`` pipeline, verifying zero
    main-basin exterior/hole leakage and writing ``study_cloudgen_benchmark.csv``.
    The pre-Numba baseline snapshot lives in ``codes/legacy_cloudgen/``.
"""

import csv
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
_DATA_DIR = os.path.join(_RESEARCH_DIR, "data")
_METRICS_DIR = os.path.join(_RESEARCH_DIR, "results", "metrics")

from mGFD import Cloud  # noqa: E402
from mGFD.cloud_generator import generate_cloud_natural, generate_cloud_regular  # noqa: E402
from mGFD.cloud_generator.geometry import create_closed_contour, make_valid_polygon  # noqa: E402
from mGFD.cloud_generator.io import load_regions  # noqa: E402

CASES: List[Dict[str, Any]] = [
    {"id": "Zirahuen_regular_med", "lake": "Zirahuen", "mode": "regular", "h": 0.006, "inside": False, "preserve": False, "save": False},
    {"id": "Zirahuen_natural_med", "lake": "Zirahuen", "mode": "natural", "h": 0.006, "inside": False, "preserve": False, "save": False},
    {"id": "Patzcuaro_regular_med", "lake": "Patzcuaro", "mode": "regular", "h": 0.005, "inside": False, "preserve": False, "save": False},
    {"id": "Patzcuaro_natural_med", "lake": "Patzcuaro", "mode": "natural", "h": 0.005, "inside": False, "preserve": False, "save": False},
    {"id": "Patzcuaro_natural_fine", "lake": "Patzcuaro", "mode": "natural", "h": 0.003, "inside": False, "preserve": False, "save": False},
    {"id": "Patzcuaro_regular_xlarge", "lake": "Patzcuaro", "mode": "regular", "h": 0.0018, "inside": False, "preserve": False, "save": False},
    {"id": "Patzcuaro_natural_inside", "lake": "Patzcuaro", "mode": "natural", "h": 0.006, "inside": True, "preserve": False, "save": False},
    {"id": "Ness_regular_med", "lake": "Ness", "mode": "regular", "h": 0.004, "inside": False, "preserve": False, "save": False},
    {"id": "Ness_natural_med", "lake": "Ness", "mode": "natural", "h": 0.004, "inside": False, "preserve": False, "save": False},
    {"id": "Huron_natural_med", "lake": "Huron", "mode": "natural", "h": 0.006, "inside": False, "preserve": False, "save": False},
    {"id": "Titicaca_natural_preserve", "lake": "Titicaca", "mode": "natural", "h": 0.005, "inside": False, "preserve": True, "save": False},
    {"id": "Patzcuaro_regular_saveFig", "lake": "Patzcuaro", "mode": "regular", "h": 0.003, "inside": False, "preserve": False, "save": True},
]


def _load_generated_csv(path: str):
    xs, ys, regs, clss = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            regs.append(int(float(row["region"])))
            clss.append(row["classification"])
    pts = np.column_stack([xs, ys]) if xs else np.empty((0, 2), dtype=np.float64)
    return pts, np.asarray(regs, dtype=np.int32), np.asarray(clss)


def run_benchmark() -> pd.DataFrame:
    """Run all 12 optimized CloudGenerator cases and record leak/flag diagnostics."""
    os.makedirs(_METRICS_DIR, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        # Warm up Numba JIT before timing
        warm_in = os.path.join(_DATA_DIR, "Zirahuen", "Zirahuen_contours.csv")
        generate_cloud_natural(warm_in, os.path.join(tmp, "warm.csv"), cloud_size=0.02, save=False)

        for case in CASES:
            csv_in = os.path.join(_DATA_DIR, case["lake"], f"{case['lake']}_contours.csv")
            csv_out = os.path.join(tmp, f"{case['id']}.csv")
            gen = generate_cloud_regular if case["mode"] == "regular" else generate_cloud_natural

            t0 = time.perf_counter()
            res = gen(
                csv_in,
                csv_out,
                cloud_size=float(case["h"]),
                inside_regions=bool(case["inside"]),
                preserve_boundary=bool(case["preserve"]),
                save=bool(case["save"]),
                show=False,
            )
            dt = time.perf_counter() - t0
            assert res["success"], f"Case {case['id']} failed: {res.get('error')}"

            pts, regs, clss = _load_generated_csv(csv_out)
            is_bnd = np.isin(clss, ["boundary", "hole"])
            is_hole_bnd = clss == "hole"
            regions = load_regions(csv_in)
            main_poly = make_valid_polygon(create_closed_contour(regions[0]))
            hole_polys = [make_valid_polygon(create_closed_contour(hr)) for hr in regions[1:]]

            r1_int = pts[(~is_bnd) & (regs == 1)]
            out_main = (
                int(np.sum(~shapely.contains_xy(main_poly, r1_int[:, 0], r1_int[:, 1])))
                if len(r1_int) > 0
                else 0
            )
            in_holes = 0
            if len(r1_int) > 0 and hole_polys:
                for hp in hole_polys:
                    in_holes += int(np.sum(shapely.contains_xy(hp, r1_int[:, 0], r1_int[:, 1])))

            cloud_reloaded = Cloud.from_file(csv_out)
            n_flag1 = int(np.sum(cloud_reloaded.p[:, 2] == 1.0))
            n_flag2 = int(np.sum(cloud_reloaded.p[:, 2] == 2.0))
            nn_med = float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1]))

            rows.append(
                {
                    "case_id": case["id"],
                    "lake": case["lake"],
                    "mode": case["mode"],
                    "h": case["h"],
                    "inside_regions": case["inside"],
                    "preserve_boundary": case["preserve"],
                    "save_fig": case["save"],
                    "total_nodes": int(len(pts)),
                    "n_outer_flag1": n_flag1,
                    "n_hole_flag2": n_flag2,
                    "n_hole_labels": int(np.sum(is_hole_bnd)),
                    "n_r1_interior": int(len(r1_int)),
                    "opt_time_s": round(dt, 4),
                    "leak_outside_main": out_main,
                    "leak_inside_holes": in_holes,
                    "median_nn_h": round(nn_med, 6),
                }
            )
            print(
                f"  {case['id']:<26} N={len(pts):6d} f1={n_flag1:4d} f2={n_flag2:4d} "
                f"t={dt:.4f}s leak_main={out_main} leak_hole={in_holes}"
            )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(_METRICS_DIR, "study_cloudgen_benchmark.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows -> {out_csv}")
    return df


if __name__ == "__main__":
    run_benchmark()
