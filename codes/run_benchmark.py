"""
codes.run_benchmark - Unified 20-Lake x 5-Scale x 9-PDE Benchmark Runner

Overview:
    Executes the core mGFD v0.13.3 comparative benchmark across all 20 real-world lakes,
    5 refinement scales, and 9 canonical PDE families, evaluating O(h^2) and O(h^4)
    stencils with both direct spsolve and NativeAMG on CPU and CUDA GPUs. Supports
    spawn-safe multi-worker CPU parallelization alongside a dedicated CUDA execution lane,
    incremental CSV checkpointing, and representative visual media rendering for the 5
    selected lakes.

Public API:
    run_benchmark       Execute the configured benchmark matrix and compile summary CSVs.
    main                Parse CLI arguments and launch the benchmark suite.

Credits:
    All the codes presented below were developed by:
        Dr. Gerardo Tinoco-Guerrero
        Dr. Francisco Javier Domínguez-Mota
        Dr. José Alberto Guzmán-Torres
        Universidad Michoacana de San Nicolás de Hidalgo
        gerardo.tinoco@umich.mx

    With the funding of:
        Secretary of Science, Humanities, Technology and Innovation, SECIHTI. México.
        Coordination of Scientific Research, CIC-UMSNH. México.
        Aula CIMNE-Morelia. México.
        SIIIA MATH: Soluciones de Ingeniería. México.

    Based on the theoretical concepts presented in:
        "mGFD: A meshless generalized finite difference method",
        Gerardo Tinoco-Guerrero, Francisco Javier Domínguez-Mota, José Alberto Guzmán-Torres,
        Gabriela Pedraza-Jiménez, José Gerardo Tinoco-Ruiz,
        Computers & Mathematics with Applications, Volume 195 (2025) 396-418.
        https://doi.org/10.1016/j.camwa.2025.07.034

Date:
    December, 2026.
Last Modification:
    December, 2026.
"""

import argparse
import concurrent.futures
import gc
import hashlib
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
_REPO_ROOT = os.path.dirname(_RESEARCH_DIR)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
for _p in (_SRC_DIR, _CODES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metrics import compute_convergence_order, compute_error_metrics  # noqa: E402
import mGFD  # noqa: E402
from mGFD import Cloud, Solver  # noqa: E402
from mGFD.io import load_cloud  # noqa: E402
from mGFD.viz import plot_stationary, plot_transient  # noqa: E402
from problems import build_problem  # noqa: E402

logger = logging.getLogger(__name__)


def _sha256_file(path: str) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _problem_fingerprint(
    prob: Any,
    cfl_target: float,
    tol_val: float,
    cloud_sha256: str = "",
    bcfg: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Compute a short SHA-256 fingerprint over PDE operator, cloud, config, and package version.
    """
    op_vals = np.asarray(prob.pde.operator, dtype=np.float64).ravel().tolist()
    payload_dict: Dict[str, Any] = {
        "problem": prob.name if hasattr(prob, "name") else "",
        "order": int(prob.order),
        "operator": op_vals,
        "upwind": bool(prob.upwind),
        "t_span": list(prob.t_span) if prob.t_span is not None else None,
        "cfl": float(cfl_target),
        "tol": float(tol_val),
        "cloud_sha256": str(cloud_sha256),
        "amg_backend": "native",
        "mgfd_version": str(getattr(mGFD, "__version__", "unknown")),
    }
    if bcfg is not None:
        payload_dict["spatial_order"] = int(bcfg.get("spatial_order", 0))
        payload_dict["nvec"] = int(bcfg.get("nvec", 0))
        payload_dict["linear_solver"] = str(bcfg.get("linear_solver", ""))
    payload = json.dumps(payload_dict, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _has_cuda() -> bool:
    """
    Return True if CuPy is installed and a CUDA GPU device is accessible.

    Returns
    -------
    available : bool
        ``True`` when CuPy detects an available CUDA device, ``False`` otherwise.
    """
    try:
        import cupy as cp

        return bool(cp.cuda.is_available())
    except Exception:
        return False


def _compile_summaries(results_df: pd.DataFrame, metrics_dir: str) -> None:
    """
    Write aggregated problem summaries and empirical convergence orders to CSV.

    Parameters
    ----------
    results_df : pandas.DataFrame
        Master benchmark results table containing per-run metrics and status.
    metrics_dir : str
        Directory where ``benchmark_summary_by_problem.csv`` and
        ``convergence_orders.csv`` are written.
    """
    # 1. Filter successful and converged runs and aggregate problem summaries
    if results_df.empty:
        return

    status_ok = results_df["status"] == "ok"
    if "converged" in results_df.columns:
        conv_ok = results_df["converged"].astype(str).str.lower() == "true"
    else:
        conv_ok = pd.Series(True, index=results_df.index)

    n_total_df = (
        results_df[status_ok]
        .groupby(["problem", "config_id", "spatial_order", "linear_solver", "device", "scale"])
        .agg(n_total=("lake", "nunique"))
        .reset_index()
    )
    ok_df = results_df[status_ok & conv_ok].copy()
    if ok_df.empty:
        return

    grouped = (
        ok_df.groupby(["problem", "config_id", "spatial_order", "linear_solver", "device", "scale"])
        .agg(
            n_lakes=("lake", "nunique"),
            median_nodes=("num_nodes", "median"),
            median_rmse=("rmse", "median"),
            median_area_rmse=("area_rmse", "median"),
            median_max_abs=("max_abs_error", "median"),
            median_time_s=("compute_time_s", "median"),
            mean_iters=("iterations", "mean"),
        )
        .reset_index()
    )
    grouped = grouped.merge(
        n_total_df,
        on=["problem", "config_id", "spatial_order", "linear_solver", "device", "scale"],
        how="left",
    )
    grouped["n_converged"] = grouped["n_lakes"]
    grouped.to_csv(os.path.join(metrics_dir, "benchmark_summary_by_problem.csv"), index=False)

    # 2. Compute per-lake empirical convergence orders
    conv_rows: List[Dict[str, Any]] = []
    for (problem, lake, cfg_id, dev), sub in ok_df.groupby(
        ["problem", "lake", "config_id", "device"]
    ):
        sub_s = sub.sort_values("empirical_h", ascending=False)
        if len(sub_s) >= 2:
            p_rmse = compute_convergence_order(
                sub_s["empirical_h"].tolist(), sub_s["rmse"].tolist()
            )
            p_area = compute_convergence_order(
                sub_s["empirical_h"].tolist(), sub_s["area_rmse"].tolist()
            )
            p_max = compute_convergence_order(
                sub_s["empirical_h"].tolist(), sub_s["max_abs_error"].tolist()
            )
            conv_rows.append(
                {
                    "problem": problem,
                    "lake": lake,
                    "config_id": cfg_id,
                    "spatial_order": int(sub_s["spatial_order"].iloc[0]),
                    "linear_solver": str(sub_s["linear_solver"].iloc[0]),
                    "device": dev,
                    "order_rmse": round(p_rmse, 4) if np.isfinite(p_rmse) else np.nan,
                    "order_area_rmse": round(p_area, 4) if np.isfinite(p_area) else np.nan,
                    "order_max_abs": round(p_max, 4) if np.isfinite(p_max) else np.nan,
                    "finest_rmse": float(sub_s["rmse"].iloc[-1]),
                    "finest_area_rmse": float(sub_s["area_rmse"].iloc[-1]),
                    "finest_time_s": float(sub_s["compute_time_s"].iloc[-1]),
                }
            )

    # 3. Export convergence order table
    if conv_rows:
        pd.DataFrame(conv_rows).to_csv(
            os.path.join(metrics_dir, "convergence_orders.csv"), index=False
        )


def _render_showcase_asset(
    lake: str,
    slug: str,
    problem_name: str,
    prob_order: int,
    p: np.ndarray,
    u_ap: np.ndarray,
    u_ex: np.ndarray,
    t_span: Optional[Tuple[float, float]],
    result: Any,
    showcase_root: str,
) -> None:
    """
    Save representative PNG, MP4 (transient), and VTK assets for a selected lake.

    Parameters
    ----------
    lake : str
        Human-readable lake display name.
    slug : str
        Filesystem-safe lake identifier used for folder and file names.
    problem_name : str
        Canonical benchmark problem name.
    prob_order : int
        Temporal derivative order (``0`` stationary, ``1`` or ``2`` transient).
    p : ndarray of float, shape (m, 3)
        Point cloud coordinates ``[x, y, flag]``.
    u_ap : ndarray of float, shape (m,) or (m, t)
        Computed numerical solution array.
    u_ex : ndarray of float, shape (m,) or (m, t)
        Reference analytical solution array.
    t_span : tuple of (float, float), optional
        Physical time interval ``(t_start, t_end)`` for transient renders.
    result : SolverResult
        Solver result object exposing ``export_vtk`` for stationary problems.
    showcase_root : str
        Root output directory for rendered visual assets.
    """
    # 1. Prepare output directory
    out_dir = os.path.join(showcase_root, slug, problem_name)
    os.makedirs(out_dir, exist_ok=True)

    # 2. Render stationary or transient plots and VTK output
    if prob_order == 0:
        plot_stationary(
            p,
            u_ap,
            save=True,
            show=False,
            nom=os.path.join(out_dir, f"{slug}_{problem_name}_O4"),
            title=f"{lake} - {problem_name} (O(h^4) mGFD)",
            verbose=False,
        )
        plot_stationary(
            p,
            u_ex,
            save=True,
            show=False,
            nom=os.path.join(out_dir, f"{slug}_{problem_name}_Exact"),
            title=f"{lake} - {problem_name} (Exact Solution)",
            verbose=False,
        )
        result.export_vtk(os.path.join(out_dir, f"{slug}_{problem_name}_O4.vtp"))
    else:
        span = t_span or (0.0, 1.0)
        plot_transient(
            p,
            u_ap,
            save=True,
            show=False,
            nom=os.path.join(out_dir, f"{slug}_{problem_name}_O4"),
            title=f"{lake} - {problem_name} (O(h^4) mGFD)",
            verbose=False,
            t_span=span,
        )
        plot_stationary(
            p,
            u_ap[:, -1],
            save=True,
            show=False,
            nom=os.path.join(out_dir, f"{slug}_{problem_name}_O4_final"),
            title=f"{lake} - {problem_name} Final State (t={span[1]})",
            verbose=False,
        )


def _run_lake_problem_batch(task: Dict[str, Any]) -> Tuple[str, str, str, List[Dict[str, Any]]]:
    """
    Execute all configured scales and solver configs for one ``(problem, lake, device)``.

    Parameters
    ----------
    task : dict
        Batch payload containing ``problem``, ``lake``, ``slug``, ``showcase``,
        ``device``, ``scales_info``, ``configs``, ``done_keys``, ``cfl``, ``tol``,
        ``render_showcase``, ``showcase_scale``, and ``showcase_root``.

    Returns
    -------
    prob_name : str
        Canonical benchmark problem name processed by this batch.
    lake : str
        Lake name processed by this batch.
    device : str
        Execution device identifier (``'cpu'`` or ``'cuda'``).
    out_rows : list of dict
        Collected per-run metric and error dictionaries.
    """
    # 1. Unpack batch configuration and output accumulator
    prob_name = task["problem"]
    lake = task["lake"]
    slug = task["slug"]
    is_showcase = task["showcase"]
    device = task["device"]
    scales_info = task["scales_info"]
    configs = task["configs"]
    done_keys = task["done_keys"]
    cfl_target = task["cfl"]
    tol_val = task["tol"]
    render_show = task["render_showcase"]
    showcase_scale = task["showcase_scale"]
    showcase_root = task["showcase_root"]
    out_rows: List[Dict[str, Any]] = []

    # 2. Evaluate all pending scales and solver configurations
    for scale, sc_info in scales_info:
        cloud_path = os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"])
        cloud_sha = _sha256_file(cloud_path)
        p = load_cloud(cloud_path)
        h_emp = float(sc_info["empirical_h"])

        for bcfg in configs:
            cfg_id = bcfg["id"]
            cloud = Cloud.from_array(p)
            prob = build_problem(prob_name, cloud)
            fp = _problem_fingerprint(prob, cfl_target, tol_val, cloud_sha256=cloud_sha, bcfg=bcfg)
            full_key = (prob_name, lake, str(scale), cfg_id, device, fp)
            if full_key in done_keys:
                continue

            try:
                solver = Solver(
                    prob.domain,
                    prob.pde,
                    device=device,
                    nvec=int(bcfg["nvec"]),
                    upwind=prob.upwind,
                    cfl=cfl_target,
                    implicit=True,
                    verbose=False,
                    spatial_order=int(bcfg["spatial_order"]),
                    linear_solver=str(bcfg["linear_solver"]),
                    amg_backend="native",
                    tol=tol_val,
                )
                result = solver.solve(t_span=prob.t_span) if prob.order > 0 else solver.solve()
                T_arr = (
                    np.linspace(prob.t_span[0], prob.t_span[1], result.solution.shape[1])
                    if (prob.order > 0 and prob.t_span is not None)
                    else None
                )
                u_ex = prob.exact_fn(p, T_arr)
                errs = compute_error_metrics(p, result.neighbors, result.solution, u_ex)

                out_rows.append(
                    {
                        "problem": prob_name,
                        "order_time": prob.order,
                        "lake": lake,
                        "showcase": is_showcase,
                        "scale": int(scale),
                        "num_nodes": int(p.shape[0]),
                        "empirical_h": h_emp,
                        "config_id": cfg_id,
                        "spatial_order": int(bcfg["spatial_order"]),
                        "nvec": int(bcfg["nvec"]),
                        "linear_solver": str(bcfg["linear_solver"]),
                        "effective_linear_solver": getattr(
                            result, "effective_linear_solver", None
                        ),
                        "effective_preconditioner": getattr(
                            result, "effective_preconditioner", None
                        ),
                        "device": device,
                        "upwind": prob.upwind,
                        "converged": bool(result.converged),
                        "compute_time_s": round(float(result.compute_time), 6),
                        "iterations": (
                            int(result.iterations) if result.iterations is not None else 0
                        ),
                        "residual": (
                            float(result.residual) if result.residual is not None else np.nan
                        ),
                        "reduced_residual": (
                            float(result.reduced_residual)
                            if getattr(result, "reduced_residual", None) is not None
                            else np.nan
                        ),
                        "problem_fingerprint": fp,
                        "dt": float(result.dt) if result.dt is not None else np.nan,
                        "t_steps": int(result.t_steps) if result.t_steps is not None else 1,
                        "rmse": errs["rmse"],
                        "area_rmse": errs["area_rmse"],
                        "final_rmse": errs["final_rmse"],
                        "max_abs_error": errs["max_abs_error"],
                        "rel_l2_error": errs["rel_l2_error"],
                        "status": "ok",
                    }
                )

                if (
                    render_show
                    and is_showcase
                    and scale == showcase_scale
                    and cfg_id == "o4_amg"
                    and device == "cpu"
                ):
                    try:
                        _render_showcase_asset(
                            lake,
                            slug,
                            prob_name,
                            prob.order,
                            p,
                            result.solution,
                            u_ex,
                            prob.t_span,
                            result,
                            showcase_root,
                        )
                    except Exception as plot_exc:
                        logger.warning(f"  Showcase plot warning ({lake}/{prob_name}): {plot_exc}")

                del result, u_ex, solver
                if device == "cuda":
                    import cupy as cp

                    cp.get_default_memory_pool().free_all_blocks()
                gc.collect()

            except Exception as exc:
                out_rows.append(
                    {
                        "problem": prob_name,
                        "order_time": prob.order,
                        "lake": lake,
                        "showcase": is_showcase,
                        "scale": int(scale),
                        "num_nodes": int(p.shape[0]),
                        "empirical_h": h_emp,
                        "config_id": cfg_id,
                        "spatial_order": int(bcfg["spatial_order"]),
                        "nvec": int(bcfg["nvec"]),
                        "linear_solver": str(bcfg["linear_solver"]),
                        "effective_linear_solver": None,
                        "effective_preconditioner": None,
                        "device": device,
                        "upwind": prob.upwind,
                        "converged": False,
                        "compute_time_s": np.nan,
                        "iterations": 0,
                        "residual": np.nan,
                        "problem_fingerprint": fp,
                        "dt": np.nan,
                        "t_steps": 0,
                        "rmse": np.nan,
                        "area_rmse": np.nan,
                        "final_rmse": np.nan,
                        "max_abs_error": np.nan,
                        "rel_l2_error": np.nan,
                        "status": f"error: {exc}",
                    }
                )

    return prob_name, lake, device, out_rows


def run_benchmark(
    config_path: Optional[str] = None,
    lakes_filter: Optional[List[str]] = None,
    problems_filter: Optional[List[str]] = None,
    scales_filter: Optional[List[str]] = None,
    configs_filter: Optional[List[str]] = None,
    workers: int = 4,
    resume: bool = False,
    render_showcase: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the multi-lake, multi-scale, multi-PDE mGFD benchmark matrix.

    Dispatches CPU batches across a spawn-safe worker pool alongside a
    sequential CUDA lane, writing incremental CSV checkpoints after every
    completed batch.

    Parameters
    ----------
    config_path : str, optional
        Path to benchmark JSON configuration (defaults to ``codes/config.json``).
    lakes_filter : list of str, optional
        Optional subset of lake names to run.
    problems_filter : list of str, optional
        Optional subset of canonical PDE problem names to run.
    scales_filter : list of str, optional
        Optional subset of refinement scale identifiers to run.
    configs_filter : list of str, optional
        Optional subset of solver configuration IDs to run.
    workers : int, default=4
        Number of parallel CPU worker processes.
    resume : bool, default=False
        Skip combinations already recorded with ``status == 'ok'`` in
        ``benchmark_results.csv``.
    render_showcase : bool, default=True
        Save PNG, MP4, and VTK assets for selected representative lakes.
    verbose : bool, default=True
        Log launch, progress, and completion summaries when ``True``.

    Returns
    -------
    results_df : pandas.DataFrame
        Compiled benchmark table combining existing and newly completed runs.
    """
    # 1. Load configuration, manifest, and optional resume state
    cfg_file = config_path or os.path.join(_CODES_DIR, "config.json")
    manifest_file = os.path.join(_RESEARCH_DIR, "data", "manifest.json")
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")
    showcase_root = os.path.join(_RESEARCH_DIR, "results", "showcase")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(showcase_root, exist_ok=True)

    master_csv = os.path.join(metrics_dir, "benchmark_results.csv")
    existing_rows: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, ...]] = set()
    if resume and os.path.exists(master_csv):
        prev_df = pd.read_csv(master_csv)
        existing_rows = prev_df.to_dict(orient="records")
        for r in existing_rows:
            fp_val = r.get("problem_fingerprint")
            if r.get("status") == "ok" and pd.notna(fp_val) and str(fp_val).strip() != "":
                full_key = (
                    str(r["problem"]),
                    str(r["lake"]),
                    str(r["scale"]),
                    str(r["config_id"]),
                    str(r["device"]),
                    str(fp_val).strip(),
                )
                done_keys.add(full_key)

    # 2. Resolve active filters and build CPU/CUDA task queues
    cuda_ok = _has_cuda()
    cfl_target = float(cfg.get("cfl", 0.5))
    tol_val = float(cfg.get("tol", 1e-9))
    showcase_lakes = set(cfg["showcase_lakes"])
    showcase_scale = str(cfg.get("showcase_plot_scale", "2"))
    cuda_all_sc = set(str(s) for s in cfg.get("cuda_all_lakes_scales", ["4"]))

    problems = [p for p in cfg["benchmark_problems"] if not problems_filter or p in problems_filter]
    lakes = [
        lk for lk in sorted(manifest["lakes"].keys()) if not lakes_filter or lk in lakes_filter
    ]
    scales = [
        str(s)
        for s in cfg["dataset_generation"]["scales_base_h"].keys()
        if not scales_filter or str(s) in scales_filter
    ]
    b_cfgs = [
        c for c in cfg["benchmark_configs"] if not configs_filter or c["id"] in configs_filter
    ]

    cpu_tasks: List[Dict[str, Any]] = []
    cuda_tasks: List[Dict[str, Any]] = []
    fp_cache: Dict[Tuple[str, str, str, str], str] = {}

    def _expected_fp(prob_name_k: str, lake_k: str, sc_k: str, sc_info_k: Dict[str, Any], bcfg_k: Dict[str, Any]) -> str:
        ck = (prob_name_k, lake_k, str(sc_k), bcfg_k["id"])
        if ck not in fp_cache:
            cpath = os.path.join(_RESEARCH_DIR, sc_info_k["cloud_csv"])
            csha = _sha256_file(cpath)
            p_tmp = load_cloud(cpath)
            prob_tmp = build_problem(prob_name_k, Cloud.from_array(p_tmp))
            fp_cache[ck] = _problem_fingerprint(prob_tmp, cfl_target, tol_val, cloud_sha256=csha, bcfg=bcfg_k)
        return fp_cache[ck]

    for prob_name in problems:
        for lake in lakes:
            lake_info = manifest["lakes"][lake]
            scales_info = [(s, lake_info["scales"][s]) for s in scales if s in lake_info["scales"]]
            cpu_cfgs = [c for c in b_cfgs if "cpu" in c["devices"]]
            cuda_cfgs = [c for c in b_cfgs if "cuda" in c["devices"]] if cuda_ok else []

            base_payload = {
                "problem": prob_name,
                "lake": lake,
                "slug": lake_info["slug"],
                "showcase": lake in showcase_lakes,
                "scales_info": scales_info,
                "done_keys": done_keys,
                "cfl": cfl_target,
                "tol": tol_val,
                "render_showcase": render_showcase,
                "showcase_scale": showcase_scale,
                "showcase_root": showcase_root,
            }
            if cpu_cfgs:
                needed = any(
                    (
                        prob_name,
                        lake,
                        str(s),
                        c["id"],
                        "cpu",
                        _expected_fp(prob_name, lake, s, s_info, c),
                    )
                    not in done_keys
                    for s, s_info in scales_info
                    for c in cpu_cfgs
                )
                if needed:
                    cpu_tasks.append({**base_payload, "device": "cpu", "configs": cpu_cfgs})
            if cuda_cfgs:
                cuda_scales = (
                    scales_info
                    if lake in showcase_lakes
                    else [(s, info) for s, info in scales_info if s in cuda_all_sc]
                )
                needed = any(
                    (
                        prob_name,
                        lake,
                        str(s),
                        c["id"],
                        "cuda",
                        _expected_fp(prob_name, lake, s, s_info, c),
                    )
                    not in done_keys
                    for s, s_info in cuda_scales
                    for c in cuda_cfgs
                )
                if needed and cuda_scales:
                    cuda_tasks.append(
                        {
                            **base_payload,
                            "scales_info": cuda_scales,
                            "device": "cuda",
                            "configs": cuda_cfgs,
                        }
                    )

    # 3. Execute CPU worker pool and sequential CUDA lane with deduplicated checkpointing
    rows: List[Dict[str, Any]] = list(existing_rows)
    row_index_by_key: Dict[Tuple[str, str, str, str, str], int] = {
        (
            str(r["problem"]),
            str(r["lake"]),
            str(r["scale"]),
            str(r["config_id"]),
            str(r["device"]),
        ): idx
        for idx, r in enumerate(rows)
    }
    t_all = time.perf_counter()
    total_tasks = len(cpu_tasks) + len(cuda_tasks)
    done_tasks = 0

    if verbose:
        logger.info(
            f"Launching benchmark: {len(cpu_tasks)} CPU batches (workers={workers}) + "
            f"{len(cuda_tasks)} CUDA batches (cuda={cuda_ok})"
        )

    def _collect(prob_name: str, lake: str, dev: str, new_rows: List[Dict[str, Any]]) -> None:
        """
        Insert or replace completed batch rows by 5-tuple identity and checkpoint CSV.
        """
        nonlocal done_tasks
        done_tasks += 1
        if new_rows:
            for nr in new_rows:
                bk = (
                    str(nr["problem"]),
                    str(nr["lake"]),
                    str(nr["scale"]),
                    str(nr["config_id"]),
                    str(nr["device"]),
                )
                if bk in row_index_by_key:
                    rows[row_index_by_key[bk]] = nr
                else:
                    row_index_by_key[bk] = len(rows)
                    rows.append(nr)
            tmp_csv = master_csv + ".tmp"
            pd.DataFrame(rows).to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, master_csv)
        if verbose and (done_tasks % 10 == 0 or done_tasks == total_tasks):
            elapsed = time.perf_counter() - t_all
            logger.info(
                f"  [{done_tasks:3d}/{total_tasks}] {prob_name:<28} {lake:<18} ({dev}) "
                f"| rows={len(rows)} | {elapsed:.0f}s"
            )

    if workers <= 1:
        for task in cpu_tasks + cuda_tasks:
            _collect(*_run_lake_problem_batch(task))
    else:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx
        ) as cpu_pool:
            pending_cpu = [cpu_pool.submit(_run_lake_problem_batch, t) for t in cpu_tasks]

            # Run CUDA batches sequentially while draining finished CPU futures after each batch
            for c_task in cuda_tasks:
                _collect(*_run_lake_problem_batch(c_task))
                still_running = []
                for fut in pending_cpu:
                    if fut.done():
                        _collect(*fut.result())
                    else:
                        still_running.append(fut)
                pending_cpu = still_running

            for fut in concurrent.futures.as_completed(pending_cpu):
                _collect(*fut.result())

    # 4. Persist final results and compile summary tables
    df = pd.DataFrame(rows)
    df.to_csv(master_csv, index=False)
    _compile_summaries(df, metrics_dir)

    if verbose:
        ok_cnt = int((df["status"] == "ok").sum()) if not df.empty else 0
        logger.info(
            f"\nBenchmark finished: {ok_cnt}/{len(df)} ok rows in "
            f"{time.perf_counter() - t_all:.1f}s -> {master_csv}"
        )
    return df


def main() -> None:
    """
    Parse CLI arguments and launch the structured mGFD benchmark suite.
    """
    # 1. Configure logging and parse CLI arguments
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Run the mGFD v0.13.3 multi-lake PDE benchmark suite."
    )
    parser.add_argument("--lakes", nargs="*", default=None, help="Optional subset of lakes.")
    parser.add_argument("--problems", nargs="*", default=None, help="Optional subset of PDE names.")
    parser.add_argument(
        "--scales", nargs="*", default=None, help="Optional subset of scales (1..5)."
    )
    parser.add_argument("--configs", nargs="*", default=None, help="Optional subset of config IDs.")
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel CPU worker processes (default: 4)."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip rows already present in benchmark_results.csv."
    )
    parser.add_argument(
        "--no-showcase",
        action="store_true",
        help="Skip rendering representative PNG/MP4/VTK assets.",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Archive finished metric CSVs + metadata.json into results/history/<tag>/.",
    )
    parser.add_argument(
        "--archive-tag",
        default=None,
        help="Optional archive folder tag used with --archive (default: v<mGFD.__version__>).",
    )
    args = parser.parse_args()

    # 2. Run benchmark matrix and archive optional snapshot
    run_benchmark(
        lakes_filter=args.lakes,
        problems_filter=args.problems,
        scales_filter=args.scales,
        configs_filter=args.configs,
        workers=args.workers,
        resume=args.resume,
        render_showcase=not args.no_showcase,
        verbose=True,
    )
    if args.archive:
        from versioning import archive_metrics

        archive_metrics(tag=args.archive_tag)


if __name__ == "__main__":
    main()
