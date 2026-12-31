"""
codes.reconcile_metrics - Single-Command Metric Reconciliation and Dataset Checksums

Overview:
    Merges the corrected ``-2D`` singular-perturbation benchmark CSVs
    (``perturbation_corrected_o2.csv``, ``perturbation_corrected_o4.csv``, and
    ``perturbation_scaling_corrected.csv``) into ``benchmark_results.csv`` and
    ``study_amg_scaling.csv``, rebuilds ``benchmark_summary_by_problem.csv`` and
    ``convergence_orders.csv``, and writes ``dataset_checksums_and_settings.json``
    with SHA-256 digests of all 100 cloud files and ``manifest.json``.
"""

import hashlib
import json
import os
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
for _p in (_CODES_DIR,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_benchmark import _compile_summaries  # noqa: E402


def _sha256_file(path: str) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reconcile() -> Dict[str, Any]:
    """Reconcile benchmark tables, rebuild summaries, and emit checksums JSON."""
    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")
    master_csv = os.path.join(metrics_dir, "benchmark_results.csv")
    scaling_csv = os.path.join(metrics_dir, "study_amg_scaling.csv")
    p_o2_csv = os.path.join(metrics_dir, "perturbation_corrected_o2.csv")
    p_o4_csv = os.path.join(metrics_dir, "perturbation_corrected_o4.csv")
    p_sc_csv = os.path.join(metrics_dir, "perturbation_scaling_corrected.csv")

    # 1. Reconcile benchmark_results.csv (4,590 rows total)
    df_master = pd.read_csv(master_csv)
    df_other = df_master[df_master["problem"] != "Perturbation"].copy()
    df_o2 = pd.read_csv(p_o2_csv)
    df_o4 = pd.read_csv(p_o4_csv)

    for df_p in (df_o2, df_o4):
        if "preconditioner" in df_p.columns:
            df_p.drop(columns=["preconditioner"], inplace=True)
        df_p["order_time"] = 0
        df_p["dt"] = np.nan
        df_p["t_steps"] = 1

    df_merged = pd.concat([df_other, df_o2, df_o4], ignore_index=True, sort=False)
    df_merged = df_merged[df_master.columns]
    df_merged.sort_values(
        ["problem", "lake", "scale", "config_id", "device"], inplace=True, kind="mergesort"
    )
    assert len(df_other) == 4080, f"Expected 4080 non-Perturbation rows, got {len(df_other)}"
    assert len(df_o2) == 255 and len(df_o4) == 255
    assert len(df_merged) == 4590, f"Expected 4590 master rows, got {len(df_merged)}"
    df_merged.to_csv(master_csv, index=False)

    # 2. Rebuild benchmark_summary_by_problem.csv and convergence_orders.csv
    _compile_summaries(df_merged, metrics_dir)

    # 3. Reconcile study_amg_scaling.csv (1,000 rows total)
    df_sc = pd.read_csv(scaling_csv)
    df_sc_other = df_sc[df_sc["problem"] != "Perturbation"].copy()
    df_sc_p = pd.read_csv(p_sc_csv)
    extra_cols = [c for c in df_sc_p.columns if c not in df_sc.columns]
    for col in extra_cols:
        df_sc_other[col] = np.nan
    sc_cols = list(df_sc.columns) + extra_cols
    df_sc_p["t_steps"] = 1
    df_sc_merged = pd.concat(
        [df_sc_other[sc_cols], df_sc_p[sc_cols]], ignore_index=True, sort=False
    )
    df_sc_merged.sort_values(
        ["lake", "scale", "problem", "spatial_order", "linear_solver", "device"],
        inplace=True,
        kind="mergesort",
    )
    assert len(df_sc_other) == 800, f"Expected 800 non-Perturbation scaling rows, got {len(df_sc_other)}"
    assert len(df_sc_p) == 200, f"Expected 200 Perturbation scaling rows, got {len(df_sc_p)}"
    assert len(df_sc_merged) == 1000, f"Expected 1000 scaling rows, got {len(df_sc_merged)}"
    df_sc_merged.to_csv(scaling_csv, index=False)

    # 4. Write dataset checksums and numerical settings record
    manifest_path = os.path.join(_RESEARCH_DIR, "data", "manifest.json")
    cfg_path = os.path.join(_CODES_DIR, "config.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cloud_checksums: Dict[str, str] = {}
    for lake in sorted(manifest["lakes"].keys()):
        for sc in sorted(manifest["lakes"][lake]["scales"].keys(), key=int):
            rel = manifest["lakes"][lake]["scales"][sc]["cloud_csv"]
            full = os.path.join(_RESEARCH_DIR, rel)
            cloud_checksums[rel] = _sha256_file(full)

    # Verify Perturbation summary statistics
    conv_df = pd.read_csv(os.path.join(metrics_dir, "convergence_orders.csv"))
    p_s5_o2 = df_merged[
        (df_merged["problem"] == "Perturbation")
        & (df_merged["scale"] == 5)
        & (df_merged["spatial_order"] == 2)
        & (df_merged["linear_solver"] == "spsolve")
    ]["rmse"].median()
    p_s5_o4 = df_merged[
        (df_merged["problem"] == "Perturbation")
        & (df_merged["scale"] == 5)
        & (df_merged["spatial_order"] == 4)
        & (df_merged["linear_solver"] == "spsolve")
    ]["rmse"].median()
    p_slope_o2 = conv_df[
        (conv_df["problem"] == "Perturbation")
        & (conv_df["spatial_order"] == 2)
        & (conv_df["linear_solver"] == "spsolve")
    ]["order_rmse"].median()
    p_slope_o4 = conv_df[
        (conv_df["problem"] == "Perturbation")
        & (conv_df["spatial_order"] == 4)
        & (conv_df["linear_solver"] == "spsolve")
    ]["order_rmse"].median()
    p_o4_amg = df_merged[
        (df_merged["problem"] == "Perturbation")
        & (df_merged["spatial_order"] == 4)
        & (df_merged["linear_solver"] == "amg")
    ]
    misses_cpu = int(((p_o4_amg["device"] == "cpu") & (p_o4_amg["converged"] == False)).sum())
    misses_cuda = int(((p_o4_amg["device"] == "cuda") & (p_o4_amg["converged"] == False)).sum())

    # Conditional matched-lake Perturbation S5 O4 statistics (converged lakes only)
    p_s5_o4_all = df_merged[(df_merged["problem"] == "Perturbation") & (df_merged["scale"] == 5) & (df_merged["spatial_order"] == 4)]
    s_lu = p_s5_o4_all[(p_s5_o4_all["linear_solver"] == "spsolve") & (p_s5_o4_all["converged"] == True)].set_index("lake")
    pert_matched: Dict[str, Any] = {}
    for dev in ("cpu", "cuda"):
        sub_a = p_s5_o4_all[(p_s5_o4_all["linear_solver"] == "amg") & (p_s5_o4_all["device"] == dev)]
        ok_a = sub_a[sub_a["converged"] == True].set_index("lake")
        fail_a = sub_a[sub_a["converged"] == False].set_index("lake")
        common = s_lu.index.intersection(ok_a.index)
        lu_med_t = float(s_lu.loc[common, "compute_time_s"].median())
        amg_med_t = float(ok_a.loc[common, "compute_time_s"].median())
        paired = s_lu.loc[common, "compute_time_s"] / ok_a.loc[common, "compute_time_s"]
        pert_matched[dev] = {
            "converged": int(len(ok_a)),
            "total": int(len(sub_a)),
            "matched_lu_median_s": lu_med_t,
            "matched_amg_median_s": amg_med_t,
            "ratio_of_medians": lu_med_t / amg_med_t,
            "paired_speedup_median": float(paired.median()),
            "matched_lu_rmse_median": float(s_lu.loc[common, "rmse"].median()),
            "matched_amg_rmse_median": float(ok_a.loc[common, "rmse"].median()),
            "failed_lakes": sorted(str(x) for x in fail_a.index.tolist()),
            "failed_times_s": [float(x) for x in fail_a.sort_index()["compute_time_s"].tolist()],
        }

    summary = {
        "benchmark_rows": int(len(df_merged)),
        "scaling_rows": int(len(df_sc_merged)),
        "perturbation_s5_o2_lu_rmse_median": float(p_s5_o2),
        "perturbation_s5_o4_lu_rmse_median": float(p_s5_o4),
        "perturbation_o2_lu_slope_median": float(p_slope_o2),
        "perturbation_o4_lu_slope_median": float(p_slope_o4),
        "perturbation_o4_amg_attempts": int(len(p_o4_amg)),
        "perturbation_o4_amg_misses_cpu": misses_cpu,
        "perturbation_o4_amg_misses_cuda": misses_cuda,
        "perturbation_s5_o4_matched": pert_matched,
        "area_rmse_normalization": {
            "primary_reported_metric": (
                "rmse (unweighted nodal RMSE; basis of Table 5 and the RMSE plots; "
                "Figure 5(a) direct Biharmonic operator reports relative L2 error)"
            ),
            "archived_csv_area_rmse_status": "historical",
            "archived_csv_area_rmse_formula": (
                "sqrt((1 / N) * sum_i A_i * e_i^2) (time-averaged over slices for transient "
                "runs; scales by sqrt(sum(A_i) / N) relative to normalized RMS, adding roughly "
                "+1 to order_area_rmse)"
            ),
            "current_code_area_rmse_formula": (
                "sqrt(sum_i (A_i * e_i^2) / sum_i A_i) in codes/metrics.py "
                "(heuristic overlapping neighbor-ring weights)"
            ),
            "affected_archived_columns": [
                "area_rmse",
                "median_area_rmse",
                "finest_area_rmse",
                "order_area_rmse",
            ],
        },
        "config": cfg,
        "manifest_sha256": _sha256_file(manifest_path),
        "n_clouds_hashed": len(cloud_checksums),
        "cloud_sha256": cloud_checksums,
        "metrics_sha256": {
            name: _sha256_file(os.path.join(metrics_dir, name))
            for name in sorted(os.listdir(metrics_dir))
            if name.endswith(".csv")
        },
    }
    out_json = os.path.join(metrics_dir, "dataset_checksums_and_settings.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Reconciled benchmark_results.csv ({len(df_merged)} rows), "
        f"study_amg_scaling.csv ({len(df_sc_merged)} rows), and summaries."
    )
    print(
        f"Perturbation O2 S5 LU median={p_s5_o2:.4e} (slope={p_slope_o2:.3f}); "
        f"O4 S5 LU median={p_s5_o4:.4e} (slope={p_slope_o4:.3f}); "
        f"O4 NativeAMG misses={misses_cpu + misses_cuda}/{len(p_o4_amg)} "
        f"(CPU={misses_cpu}, CUDA={misses_cuda})."
    )
    return summary


if __name__ == "__main__":
    reconcile()
