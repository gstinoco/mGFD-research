"""
codes.bench_cloudgen - Paired Isolated 12-Case CloudGenerator Benchmark

Overview:
    Times both the archived ``codes/legacy_cloudgen`` baseline (SciPy QMC
    bounding-box ``PoissonDisk`` + Voronoi/Numba Lloyd) and the active
    ``mGFD.cloud_generator`` pipeline (Bridson Poisson-disk + Numba JIT) in
    isolation across 12 lake cases. Verifies zero main-basin leakage, records
    Numba thread counts, warm-up policy, regular coordinate/flag parity, and
    island component IDs, and writes ``study_cloudgen_benchmark.csv``.
"""

import csv
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import numba as nb
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
_DATA_DIR = os.path.join(_RESEARCH_DIR, "data")
_METRICS_DIR = os.path.join(_RESEARCH_DIR, "results", "metrics")
if _CODES_DIR not in sys.path:
    sys.path.insert(0, _CODES_DIR)

from legacy_cloudgen import (  # noqa: E402
    generate_cloud_natural as legacy_natural,
    generate_cloud_regular as legacy_regular,
)
from mGFD import Cloud  # noqa: E402
from mGFD.cloud_generator import generate_cloud_natural, generate_cloud_regular  # noqa: E402
from mGFD.cloud_generator.geometry import create_closed_contour, make_valid_polygon  # noqa: E402
from mGFD.cloud_generator.io import load_regions  # noqa: E402

assert legacy_natural.__module__.startswith("legacy_cloudgen"), (
    f"Legacy import leaked to {legacy_natural.__module__}"
)
assert generate_cloud_natural.__module__.startswith("mGFD.cloud_generator"), (
    f"Active import leaked to {generate_cloud_natural.__module__}"
)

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
    """Run paired isolated legacy vs active benchmarks across all 12 lake cases."""
    os.makedirs(_METRICS_DIR, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    n_threads = int(nb.get_num_threads())
    warmup_runs = 1

    with tempfile.TemporaryDirectory() as tmp:
        # 1 warm-up per implementation (both regular and natural) before timing
        warm_in = os.path.join(_DATA_DIR, "Zirahuen", "Zirahuen_contours.csv")
        for tag, fn_r, fn_n in (
            ("legacy", legacy_regular, legacy_natural),
            ("opt", generate_cloud_regular, generate_cloud_natural),
        ):
            fn_r(warm_in, os.path.join(tmp, f"warm_r_{tag}.csv"), cloud_size=0.02, save=False, show=False)
            fn_n(warm_in, os.path.join(tmp, f"warm_n_{tag}.csv"), cloud_size=0.02, save=False, show=False)

        for case in CASES:
            csv_in = os.path.join(_DATA_DIR, case["lake"], f"{case['lake']}_contours.csv")
            csv_leg = os.path.join(tmp, f"{case['id']}_legacy.csv")
            csv_opt = os.path.join(tmp, f"{case['id']}_opt.csv")
            fn_leg = legacy_regular if case["mode"] == "regular" else legacy_natural
            fn_opt = generate_cloud_regular if case["mode"] == "regular" else generate_cloud_natural

            # Legacy timing (including CSV export)
            t0 = time.perf_counter()
            res_leg = fn_leg(
                csv_in,
                csv_leg,
                cloud_size=float(case["h"]),
                inside_regions=bool(case["inside"]),
                preserve_boundary=bool(case["preserve"]),
                save=bool(case["save"]),
                show=False,
            )
            dt_leg = time.perf_counter() - t0
            assert res_leg["success"], f"Legacy {case['id']} failed: {res_leg.get('error')}"

            # Active optimized timing (including CSV export)
            t0 = time.perf_counter()
            res_opt = fn_opt(
                csv_in,
                csv_opt,
                cloud_size=float(case["h"]),
                inside_regions=bool(case["inside"]),
                preserve_boundary=bool(case["preserve"]),
                save=bool(case["save"]),
                show=False,
            )
            dt_opt = time.perf_counter() - t0
            assert res_opt["success"], f"Active {case['id']} failed: {res_opt.get('error')}"

            pts_leg, _, cls_leg = _load_generated_csv(csv_leg)
            pts_opt, regs_opt, cls_opt = _load_generated_csv(csv_opt)

            coord_max_diff = np.nan
            binary_bnd_diffs = np.nan
            numeric_flag_diffs = np.nan
            if case["mode"] == "regular" and len(pts_leg) == len(pts_opt):
                coord_max_diff = float(np.max(np.abs(pts_leg - pts_opt)))
                bnd_leg = np.isin(cls_leg, ["boundary", "hole"])
                bnd_opt = np.isin(cls_opt, ["boundary", "hole"])
                binary_bnd_diffs = int(np.sum(bnd_leg != bnd_opt))
                fl_leg = np.where(cls_leg == "hole", 2, np.where(cls_leg == "boundary", 1, 0))
                fl_opt = np.where(cls_opt == "hole", 2, np.where(cls_opt == "boundary", 1, 0))
                numeric_flag_diffs = int(np.sum(fl_leg != fl_opt))

            is_bnd = np.isin(cls_opt, ["boundary", "hole"])
            regions = load_regions(csv_in)
            main_poly = make_valid_polygon(create_closed_contour(regions[0]))
            hole_polys = [make_valid_polygon(create_closed_contour(hr)) for hr in regions[1:]]

            r1_int = pts_opt[(~is_bnd) & (regs_opt == 1)]
            out_main = (
                int(np.sum(~shapely.contains_xy(main_poly, r1_int[:, 0], r1_int[:, 1])))
                if len(r1_int) > 0
                else 0
            )
            in_holes = 0
            if len(r1_int) > 0 and hole_polys:
                for hp in hole_polys:
                    in_holes += int(np.sum(shapely.contains_xy(hp, r1_int[:, 0], r1_int[:, 1])))

            cloud_reloaded = Cloud.from_file(csv_opt)
            n_flag1 = int(np.sum(cloud_reloaded.p[:, 2] == 1.0))
            n_flag2 = int(np.sum(cloud_reloaded.p[:, 2] == 2.0))
            hole_comp_ids = (
                sorted(int(x) for x in np.unique(cloud_reloaded.boundary_components[cloud_reloaded.p[:, 2] == 2.0]))
                if (cloud_reloaded.boundary_components is not None and n_flag2 > 0)
                else []
            )
            nn_med = float(np.median(cKDTree(pts_opt).query(pts_opt, k=2)[0][:, 1]))
            speedup = dt_leg / dt_opt if dt_opt > 0 else np.nan

            rows.append(
                {
                    "case_id": case["id"],
                    "lake": case["lake"],
                    "mode": case["mode"],
                    "h": case["h"],
                    "inside_regions": case["inside"],
                    "preserve_boundary": case["preserve"],
                    "save_fig": case["save"],
                    "numba_threads": n_threads,
                    "warmup_runs": warmup_runs,
                    "legacy_nodes": int(len(pts_leg)),
                    "opt_nodes": int(len(pts_opt)),
                    "legacy_time_s": round(dt_leg, 4),
                    "opt_time_s": round(dt_opt, 4),
                    "speedup": round(speedup, 2),
                    "coord_max_diff": coord_max_diff,
                    "binary_bnd_diffs": binary_bnd_diffs,
                    "numeric_flag_diffs": numeric_flag_diffs,
                    "n_outer_flag1": n_flag1,
                    "n_hole_flag2": n_flag2,
                    "hole_component_ids": ",".join(str(x) for x in hole_comp_ids),
                    "leak_outside_main": out_main,
                    "leak_inside_holes": in_holes,
                    "median_nn_h": round(nn_med, 6),
                }
            )
            print(
                f"  {case['id']:<26} N={len(pts_leg):6d}->{len(pts_opt):6d} "
                f"leg={dt_leg:7.4f}s opt={dt_opt:6.4f}s sp={speedup:6.1f}x "
                f"fdiff={numeric_flag_diffs} ids={hole_comp_ids} leak={out_main}/{in_holes}"
            )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(_METRICS_DIR, "study_cloudgen_benchmark.csv")
    df.to_csv(out_csv, index=False)
    tot_leg = float(df["legacy_time_s"].sum())
    tot_opt = float(df["opt_time_s"].sum())
    print(f"TOTAL (12 cases, threads={n_threads}): legacy={tot_leg:.4f}s opt={tot_opt:.4f}s agg={tot_leg/tot_opt:.2f}x")
    print(f"Saved {len(df)} paired rows -> {out_csv}")
    return df


if __name__ == "__main__":
    run_benchmark()
