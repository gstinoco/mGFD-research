"""
run_benchmark - Unified 20-Lake x 5-Scale x 9-PDE Benchmark Runner

Overview:
    Executes the core mGFD v0.13.0 comparative benchmark across all 20 real-world lakes,
    5 refinement scales, and 9 canonical PDE families, evaluating O(h^2) unweighted,
    O(h^2) Wendland C4, and O(h^4) Wendland C4 with both direct spsolve and NativeAMG on
    CPU and CUDA GPUs. Supports spawn-safe multi-worker CPU parallelization alongside a
    dedicated CUDA execution lane, incremental CSV checkpointing, and representative visual
    media rendering for the 5 selected lakes.

Public API:
    run_benchmark       Execute the configured benchmark matrix and compile summary CSVs.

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
        SIIIA-MATH: Soluciones de Ingeniería. México.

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

## Library importation.
import argparse                                                                                                                         # Command-line argument parsing.
import concurrent.futures                                                                                                               # Spawn-safe worker pool.
import gc                                                                                                                               # Explicit RAM/VRAM cleanup.
import json                                                                                                                             # Config and manifest loading.
import logging                                                                                                                          # Structured console logging.
import multiprocessing as mp                                                                                                            # Spawn context for Numba safety.
import os                                                                                                                               # Filesystem path utilities.
import sys                                                                                                                              # Local module import pathing.
import time                                                                                                                             # Wall-clock timing.
from typing import Any, Dict, List, Optional, Set, Tuple                                                                                # Type hinting.

import matplotlib                                                                                                                       # Non-interactive rendering backend.
matplotlib.use("Agg")                                                                                                                   # Headless plotting backend.
import numpy as np                                                                                                                      # Numerical operations.
import pandas as pd                                                                                                                     # Master CSV table aggregation.

_CODES_DIR    = os.path.dirname(os.path.abspath(__file__))                                                                              # research/codes directory.
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)                                                                                             # research/ directory.
_REPO_ROOT    = os.path.dirname(_RESEARCH_DIR)                                                                                          # Repository root directory.
_SRC_DIR      = os.path.join(_REPO_ROOT, "src")                                                                                         # Core mGFD library source.
for _p in (_SRC_DIR, _CODES_DIR):                                                                                                       # Ensure local imports resolve.
    if _p not in sys.path:                                                                                                              # Avoid duplicate sys.path entries.
        sys.path.insert(0, _p)                                                                                                          # Prepend path cleanly.

from mGFD import Cloud, Solver                                                                                                          # High-level OOP solver API.
from mGFD.io import load_cloud                                                                                                          # Point cloud loader.
from mGFD.viz import plot_stationary, plot_transient                                                                                    # Representative visual plotting.
from metrics import compute_convergence_order, compute_error_metrics                                                                    # Error and convergence metrics.
from problems import build_problem                                                                                                      # Canonical PDE factory.

logger = logging.getLogger(__name__)                                                                                                    # Module logger.

def _has_cuda() -> bool:                                                                                                                # Probe live CUDA availability.
    """Return True if CuPy is installed and a CUDA GPU device is accessible."""
    try:                                                                                                                                # Guard optional CuPy import.
        import cupy as cp                                                                                                               # Import CuPy.
        return bool(cp.cuda.is_available())                                                                                             # Check GPU device availability.
    except Exception:                                                                                                                   # CPU-only fallback.
        return False                                                                                                                    # CUDA unavailable.

def _compile_summaries(results_df: pd.DataFrame, metrics_dir: str) -> None:                                                             # Build summary & convergence tables.
    """Write aggregated summary by (problem, config, device, scale) and empirical convergence orders."""
    if results_df.empty:                                                                                                                # Guard empty DataFrame.
        return                                                                                                                          # Nothing to summarize.

    ok_df = results_df[results_df["status"] == "ok"].copy()                                                                             # Filter successful runs.
    if ok_df.empty:                                                                                                                     # Guard zero successful runs.
        return                                                                                                                          # Nothing to aggregate.

    grouped = ok_df.groupby(["problem", "config_id", "spatial_order", "weight_kernel", "linear_solver", "device", "scale"]).agg(        # Per-scale group summary.
        n_lakes=("lake", "nunique"),                                                                                                    # Completed lake count.
        median_nodes=("num_nodes", "median"),                                                                                           # Median node count.
        median_rmse=("rmse", "median"),                                                                                                 # Median unweighted RMSE.
        median_area_rmse=("area_rmse", "median"),                                                                                       # Median area-weighted RMSE.
        median_max_abs=("max_abs_error", "median"),                                                                                     # Median L_inf error.
        median_time_s=("compute_time_s", "median"),                                                                                     # Median runtime in seconds.
        mean_iters=("iterations", "mean"),                                                                                              # Mean Krylov/AMG iterations.
    ).reset_index()                                                                                                                     # Flatten MultiIndex columns.
    grouped.to_csv(os.path.join(metrics_dir, "benchmark_summary_by_problem.csv"), index=False)                                          # Save summary table.

    conv_rows: List[Dict[str, Any]] = []                                                                                                # Empirical convergence rows.
    for (problem, lake, cfg_id, dev), sub in ok_df.groupby(["problem", "lake", "config_id", "device"]):                                 # Fit slope per (PDE, lake, config).
        sub_s = sub.sort_values("empirical_h", ascending=False)                                                                         # Coarse to fine ordering.
        if len(sub_s) >= 2:                                                                                                             # Need at least 2 scales.
            p_rmse = compute_convergence_order(sub_s["empirical_h"].tolist(), sub_s["rmse"].tolist())                                   # Unweighted RMSE slope.
            p_area = compute_convergence_order(sub_s["empirical_h"].tolist(), sub_s["area_rmse"].tolist())                              # Area-weighted RMSE slope.
            p_max  = compute_convergence_order(sub_s["empirical_h"].tolist(), sub_s["max_abs_error"].tolist())                          # L_inf error slope.
            conv_rows.append({                                                                                                          # Record empirical rates.
                "problem": problem,                                                                                                     # PDE family.
                "lake": lake,                                                                                                           # Lake name.
                "config_id": cfg_id,                                                                                                    # Solver configuration tag.
                "spatial_order": int(sub_s["spatial_order"].iloc[0]),                                                                   # Discretization order (2 or 4).
                "weight_kernel": str(sub_s["weight_kernel"].iloc[0]),                                                                   # Radial weight kernel.
                "linear_solver": str(sub_s["linear_solver"].iloc[0]),                                                                   # Linear solver name.
                "device": dev,                                                                                                          # Hardware backend.
                "order_rmse": round(p_rmse, 4) if np.isfinite(p_rmse) else np.nan,                                                      # Fitted RMSE order p.
                "order_area_rmse": round(p_area, 4) if np.isfinite(p_area) else np.nan,                                                 # Fitted area RMSE order p.
                "order_max_abs": round(p_max, 4) if np.isfinite(p_max) else np.nan,                                                     # Fitted L_inf order p.
                "finest_rmse": float(sub_s["rmse"].iloc[-1]),                                                                           # Scale 4 RMSE.
                "finest_area_rmse": float(sub_s["area_rmse"].iloc[-1]),                                                                 # Scale 4 area RMSE.
                "finest_time_s": float(sub_s["compute_time_s"].iloc[-1]),                                                               # Scale 4 runtime.
            })                                                                                                                          # End convergence row.

    if conv_rows:                                                                                                                       # Persist convergence table.
        pd.DataFrame(conv_rows).to_csv(os.path.join(metrics_dir, "convergence_orders.csv"), index=False)                                # Save convergence CSV.

def _render_showcase_asset(lake: str, slug: str, problem_name: str, prob_order: int,                                                    # Render curated visual asset.
                           p: np.ndarray, u_ap: np.ndarray, u_ex: np.ndarray,                                                           # Solution & exact arrays.
                           t_span: Optional[Tuple[float, float]], result: Any, showcase_root: str) -> None:                             # Save PNG/MP4/VTK for selected lake.
    """Save representative PNG, MP4 (transient), and VTK assets for a single selected lake."""
    out_dir = os.path.join(showcase_root, slug, problem_name)                                                                           # Representative media directory.
    os.makedirs(out_dir, exist_ok=True)                                                                                                 # Create destination directory.

    if prob_order == 0:                                                                                                                 # Stationary PNG + VTP.
        plot_stationary(                                                                                                                # Save 3D + top-down approximation.
            p, u_ap, save=True, show=False, nom=os.path.join(out_dir, f"{slug}_{problem_name}_O4"),                                     # Output figure stem.
            title=f"{lake} - {problem_name} (O(h^4) Wendland C4)", verbose=False,                                                       # Descriptive figure title.
        )                                                                                                                               # End stationary plot.
        plot_stationary(                                                                                                                # Save exact reference surface.
            p, u_ex, save=True, show=False, nom=os.path.join(out_dir, f"{slug}_{problem_name}_Exact"),                                  # Exact reference figure stem.
            title=f"{lake} - {problem_name} (Exact Solution)", verbose=False,                                                           # Exact figure title.
        )                                                                                                                               # End exact plot.
        result.export_vtk(os.path.join(out_dir, f"{slug}_{problem_name}_O4.vtp"))                                                       # Export ParaView .vtp surface.
    else:                                                                                                                               # Transient MP4 + final snapshot.
        span = t_span or (0.0, 1.0)                                                                                                     # Active physical time horizon.
        plot_transient(                                                                                                                 # Save transient animation.
            p, u_ap, save=True, show=False, nom=os.path.join(out_dir, f"{slug}_{problem_name}_O4"),                                     # Output MP4 stem.
            title=f"{lake} - {problem_name} (O(h^4) Wendland C4)", verbose=False, t_span=span,                                          # Title and time span.
        )                                                                                                                               # End animation render.
        plot_stationary(                                                                                                                # Also save final-time PNG.
            p, u_ap[:, -1], save=True, show=False, nom=os.path.join(out_dir, f"{slug}_{problem_name}_O4_final"),                        # Final-step figure stem.
            title=f"{lake} - {problem_name} Final State (t={span[1]})", verbose=False,                                                  # Final-state title.
        )                                                                                                                               # End final snapshot plot.

def _run_lake_problem_batch(task: Dict[str, Any]) -> Tuple[str, str, str, List[Dict[str, Any]]]:                                        # Isolated worker for one (PDE, lake, dev).
    """Execute all configured scales and solver configs for one (problem, lake, device) tuple."""
    prob_name      = task["problem"]                                                                                                    # PDE identifier.
    lake           = task["lake"]                                                                                                       # Lake name.
    slug           = task["slug"]                                                                                                       # ASCII slug.
    is_showcase    = task["showcase"]                                                                                                   # Representative lake flag.
    device         = task["device"]                                                                                                     # Hardware device ('cpu' or 'cuda').
    scales_info    = task["scales_info"]                                                                                                # Per-scale metadata list.
    configs        = task["configs"]                                                                                                    # Solver configs to execute.
    done_keys      = task["done_keys"]                                                                                                  # Already-completed keys.
    cfl_target     = task["cfl"]                                                                                                        # Target CFL number.
    tol_val        = task["tol"]                                                                                                        # Krylov/AMG tolerance.
    render_show    = task["render_showcase"]                                                                                            # Visual asset render flag.
    showcase_scale = task["showcase_scale"]                                                                                             # Target visual asset scale.
    showcase_root  = task["showcase_root"]                                                                                              # Visual asset output folder.
    out_rows: List[Dict[str, Any]] = []                                                                                                 # Batch telemetry accumulator.

    for scale, sc_info in scales_info:                                                                                                  # Loop over scales 1..4.
        cloud_path = os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"])                                                                  # Cloud CSV path.
        p          = load_cloud(cloud_path)                                                                                             # Load (m, 3) point cloud.
        h_emp      = float(sc_info["empirical_h"])                                                                                      # Empirical node spacing.

        for bcfg in configs:                                                                                                            # Loop over solver configs.
            cfg_id = bcfg["id"]                                                                                                         # Configuration identifier.
            key    = (prob_name, lake, scale, cfg_id, device)                                                                           # Unique execution key.
            if key in done_keys:                                                                                                        # Skip completed key.
                continue                                                                                                                # Advance to next config.

            cloud = Cloud.from_array(p)                                                                                                 # Fresh Cloud instance.
            prob  = build_problem(prob_name, cloud)                                                                                     # Build domain, PDE, and exact fn.

            try:                                                                                                                        # Execute solver cleanly.
                solver = Solver(                                                                                                        # Configure OOP Solver.
                    prob.domain, prob.pde, device=device, nvec=int(bcfg["nvec"]),                                                       # Device and star size.
                    upwind=prob.upwind, cfl=cfl_target, implicit=True, verbose=False,                                                   # Upwind and implicit CFL.
                    weight_kernel=str(bcfg["weight_kernel"]), spatial_order=int(bcfg["spatial_order"]),                                 # Kernel and Taylor order.
                    linear_solver=str(bcfg["linear_solver"]), tol=tol_val,                                                              # Linear solver backend.
                )                                                                                                                       # End Solver init.
                result = solver.solve(t_span=prob.t_span) if prob.order > 0 else solver.solve()                                         # Solve PDE.
                T_arr  = (                                                                                                              # Discrete time grid.
                    np.linspace(prob.t_span[0], prob.t_span[1], result.solution.shape[1])                                               # Transient times.
                    if (prob.order > 0 and prob.t_span is not None) else None                                                           # None for stationary PDEs.
                )                                                                                                                       # End time grid.
                u_ex   = prob.exact_fn(p, T_arr)                                                                                        # Exact analytical solution.
                errs   = compute_error_metrics(p, result.neighbors, result.solution, u_ex)                                              # Compute error metrics.

                out_rows.append({                                                                                                       # Record telemetry row.
                    "problem": prob_name,                                                                                               # PDE name.
                    "order_time": prob.order,                                                                                           # Temporal order.
                    "lake": lake,                                                                                                       # Lake name.
                    "showcase": is_showcase,                                                                                            # Representative lake flag.
                    "scale": int(scale),                                                                                                # Refinement scale index.
                    "num_nodes": int(p.shape[0]),                                                                                       # Node count.
                    "empirical_h": h_emp,                                                                                               # Empirical node spacing.
                    "config_id": cfg_id,                                                                                                # Config tag.
                    "spatial_order": int(bcfg["spatial_order"]),                                                                        # Taylor order (2 or 4).
                    "nvec": int(bcfg["nvec"]),                                                                                          # Neighbor count.
                    "weight_kernel": str(bcfg["weight_kernel"]),                                                                        # Radial weight kernel.
                    "linear_solver": str(bcfg["linear_solver"]),                                                                        # Linear solver name.
                    "device": device,                                                                                                   # Hardware backend.
                    "upwind": prob.upwind,                                                                                              # Upwind active flag.
                    "converged": bool(result.converged),                                                                                # Convergence status.
                    "compute_time_s": round(float(result.compute_time), 6),                                                             # Solver wall seconds.
                    "iterations": int(result.iterations) if result.iterations is not None else 0,                                       # Total solver iterations.
                    "dt": float(result.dt) if result.dt is not None else np.nan,                                                        # Time step size.
                    "t_steps": int(result.t_steps) if result.t_steps is not None else 1,                                                # Total time steps.
                    "rmse": errs["rmse"],                                                                                               # Unweighted RMSE.
                    "area_rmse": errs["area_rmse"],                                                                                     # Area-weighted RMSE.
                    "final_rmse": errs["final_rmse"],                                                                                   # Final-step RMSE.
                    "max_abs_error": errs["max_abs_error"],                                                                             # L_inf error.
                    "rel_l2_error": errs["rel_l2_error"],                                                                               # Relative L_2 error.
                    "status": "ok",                                                                                                     # Status tag.
                })                                                                                                                      # End telemetry row.

                if (                                                                                                                    # Representative visual media render.
                    render_show and is_showcase and scale == showcase_scale                                                             # Selected lake & target scale.
                    and cfg_id == "o4_wendland_c4_amg" and device == "cpu"                                                              # O(h^4) Wendland C4 AMG reference.
                ):                                                                                                                      # Render PNG/MP4/VTK safely.
                    try:                                                                                                                # Isolate media rendering errors.
                        _render_showcase_asset(                                                                                         # Save curated visual assets.
                            lake, slug, prob_name, prob.order, p, result.solution, u_ex,                                                # Arrays.
                            prob.t_span, result, showcase_root,                                                                         # Span & destination.
                        )                                                                                                               # End media render.
                    except Exception as plot_exc:                                                                                       # Never poison metric rows.
                        logger.warning(f"  Showcase plot warning ({lake}/{prob_name}): {plot_exc}")                                     # Log plotting warning cleanly.

                del result, u_ex, solver                                                                                                # Release large transient arrays.
                if device == "cuda":                                                                                                    # Reclaim GPU VRAM pool cleanly.
                    import cupy as cp                                                                                                   # CuPy memory pool manager.
                    cp.get_default_memory_pool().free_all_blocks()                                                                      # Free cached device blocks.
                gc.collect()                                                                                                            # Keep worker RSS bounded.

            except Exception as exc:                                                                                                    # Capture unexpected error.
                out_rows.append({                                                                                                       # Record failure row cleanly.
                    "problem": prob_name, "order_time": prob.order, "lake": lake, "showcase": is_showcase,                              # Identity columns.
                    "scale": int(scale), "num_nodes": int(p.shape[0]), "empirical_h": h_emp, "config_id": cfg_id,                       # Scale & config.
                    "spatial_order": int(bcfg["spatial_order"]), "nvec": int(bcfg["nvec"]),                                             # Order & star size.
                    "weight_kernel": str(bcfg["weight_kernel"]), "linear_solver": str(bcfg["linear_solver"]),                           # Kernel & solver.
                    "device": device, "upwind": prob.upwind, "converged": False, "compute_time_s": np.nan,                              # Device & convergence.
                    "iterations": 0, "dt": np.nan, "t_steps": 0, "rmse": np.nan, "area_rmse": np.nan,                                   # Blank metrics.
                    "final_rmse": np.nan, "max_abs_error": np.nan, "rel_l2_error": np.nan, "status": f"error: {exc}",                   # Error tag.
                })                                                                                                                      # End failure row.

    return prob_name, lake, device, out_rows                                                                                            # Return completed batch payload.

def run_benchmark(config_path: Optional[str] = None, lakes_filter: Optional[List[str]] = None,                                          # Main benchmark orchestrator.
                  problems_filter: Optional[List[str]] = None, scales_filter: Optional[List[str]] = None,                               # Optional CLI subset filters.
                  configs_filter: Optional[List[str]] = None, workers: int = 4,                                                         # Config filter & CPU worker count.
                  resume: bool = False, render_showcase: bool = True, verbose: bool = True) -> pd.DataFrame:                            # Resume, media, and logging flags.
    """
    run_benchmark
    Run the structured 20-lake x 4-scale x 9-PDE benchmark matrix with parallel CPU
    workers and a dedicated sequential CUDA lane, checkpointing after every completed batch.
    """
    cfg_file      = config_path or os.path.join(_CODES_DIR, "config.json")                                                              # Config file path.
    manifest_file = os.path.join(_RESEARCH_DIR, "data", "manifest.json")                                                                # Dataset manifest path.
    with open(cfg_file, "r", encoding="utf-8") as f:                                                                                    # Read config JSON.
        cfg = json.load(f)                                                                                                              # Parse config dict.
    with open(manifest_file, "r", encoding="utf-8") as f:                                                                               # Read dataset manifest.
        manifest = json.load(f)                                                                                                         # Parse manifest dict.

    metrics_dir   = os.path.join(_RESEARCH_DIR, "results", "metrics")                                                                   # Metrics output directory.
    showcase_root = os.path.join(_RESEARCH_DIR, "results", "showcase")                                                                  # Representative media directory.
    os.makedirs(metrics_dir, exist_ok=True)                                                                                             # Ensure metrics directory exists.
    os.makedirs(showcase_root, exist_ok=True)                                                                                           # Ensure media directory exists.

    master_csv = os.path.join(metrics_dir, "benchmark_results.csv")                                                                     # Master results CSV path.
    existing_rows: List[Dict[str, Any]] = []                                                                                            # Prior rows when resuming.
    done_keys: Set[Tuple[str, str, str, str, str]] = set()                                                                              # Already-computed keys set.
    if resume and os.path.exists(master_csv):                                                                                           # Load existing progress cleanly.
        prev_df       = pd.read_csv(master_csv)                                                                                         # Read previous CSV.
        existing_rows = prev_df.to_dict(orient="records")                                                                               # Preserve previous rows.
        for r in existing_rows:                                                                                                         # Index completed keys.
            if r.get("status") == "ok":                                                                                                 # Only skip successful rows.
                done_keys.add((str(r["problem"]), str(r["lake"]), str(r["scale"]), str(r["config_id"]), str(r["device"])))              # Add composite key.

    cuda_ok        = _has_cuda()                                                                                                        # Detect CUDA GPU availability.
    cfl_target     = float(cfg.get("cfl", 0.5))                                                                                         # Target transient CFL number.
    tol_val        = float(cfg.get("tol", 1e-9))                                                                                        # Krylov/AMG relative tolerance.
    showcase_lakes = set(cfg["showcase_lakes"])                                                                                         # Selected 5-lake representative set.
    showcase_scale = str(cfg.get("showcase_plot_scale", "2"))                                                                           # Target visual asset scale.
    cuda_all_sc    = set(str(s) for s in cfg.get("cuda_all_lakes_scales", ["4"]))                                                       # Other-lake CUDA scale filter.

    problems = [p for p in cfg["benchmark_problems"] if not problems_filter or p in problems_filter]                                    # Active PDE list.
    lakes    = [lk for lk in sorted(manifest["lakes"].keys()) if not lakes_filter or lk in lakes_filter]                                # Active lake list.
    scales   = [str(s) for s in cfg["dataset_generation"]["scales_base_h"].keys() if not scales_filter or str(s) in scales_filter]      # Active scales 1..4.
    b_cfgs   = [c for c in cfg["benchmark_configs"] if not configs_filter or c["id"] in configs_filter]                                 # Active solver configs.

    cpu_tasks: List[Dict[str, Any]]  = []                                                                                               # Parallel CPU job queue.
    cuda_tasks: List[Dict[str, Any]] = []                                                                                               # Dedicated single-GPU job queue.

    for prob_name in problems:                                                                                                          # Assemble CPU & CUDA batches.
        for lake in lakes:                                                                                                              # Loop over 20 lakes.
            lake_info   = manifest["lakes"][lake]                                                                                       # Lake manifest entry.
            scales_info = [(s, lake_info["scales"][s]) for s in scales if s in lake_info["scales"]]                                     # Available scales list.
            cpu_cfgs    = [c for c in b_cfgs if "cpu" in c["devices"]]                                                                  # CPU-targeted configs.
            cuda_cfgs   = [c for c in b_cfgs if "cuda" in c["devices"]] if cuda_ok else []                                              # CUDA-targeted configs.

            base_payload = {                                                                                                            # Shared batch fields.
                "problem": prob_name, "lake": lake, "slug": lake_info["slug"], "showcase": lake in showcase_lakes,                      # Identity metadata.
                "scales_info": scales_info, "done_keys": done_keys, "cfl": cfl_target, "tol": tol_val,                                  # Scales & solver params.
                "render_showcase": render_showcase, "showcase_scale": showcase_scale, "showcase_root": showcase_root,                   # Visual rendering options.
            }                                                                                                                           # End shared payload.
            if cpu_cfgs:                                                                                                                # Enqueue CPU batch if incomplete.
                needed = any((prob_name, lake, s, c["id"], "cpu") not in done_keys for s, _ in scales_info for c in cpu_cfgs)           # Check pending CPU runs.
                if needed:                                                                                                              # Skip fully completed batches.
                    cpu_tasks.append({**base_payload, "device": "cpu", "configs": cpu_cfgs})                                            # Add CPU task.
            if cuda_cfgs:                                                                                                               # Enqueue CUDA batch if incomplete.
                cuda_scales = scales_info if lake in showcase_lakes else [(s, info) for s, info in scales_info if s in cuda_all_sc]     # All scales on selected, S4-5 rest.
                needed      = any((prob_name, lake, s, c["id"], "cuda") not in done_keys for s, _ in cuda_scales for c in cuda_cfgs)    # Check pending CUDA runs.
                if needed and cuda_scales:                                                                                              # Skip fully completed batches.
                    cuda_tasks.append({**base_payload, "scales_info": cuda_scales, "device": "cuda", "configs": cuda_cfgs})             # Add CUDA task.

    rows: List[Dict[str, Any]] = list(existing_rows)                                                                                    # Accumulator for all rows.
    t_all       = time.perf_counter()                                                                                                   # Global wall timer.
    total_tasks = len(cpu_tasks) + len(cuda_tasks)                                                                                      # Total batch count.
    done_tasks  = 0                                                                                                                     # Completed batch counter.

    if verbose:                                                                                                                         # Log launch banner.
        logger.info(                                                                                                                    # Summary of queued work.
            f"Launching benchmark: {len(cpu_tasks)} CPU batches (workers={workers}) + "                                                 # CPU batch count.
            f"{len(cuda_tasks)} CUDA batches (cuda={cuda_ok})"                                                                          # CUDA batch count.
        )                                                                                                                               # End banner log.

    def _collect(prob_name: str, lake: str, dev: str, new_rows: List[Dict[str, Any]]) -> None:                                          # Persist completed batch safely.
        nonlocal done_tasks                                                                                                             # Update outer batch counter.
        done_tasks += 1                                                                                                                 # Increment completed count.
        if new_rows:                                                                                                                    # Append non-empty results.
            rows.extend(new_rows)                                                                                                       # Merge batch rows.
            tmp_csv = master_csv + ".tmp"                                                                                               # Atomic checkpoint staging file.
            pd.DataFrame(rows).to_csv(tmp_csv, index=False)                                                                             # Write full checkpoint safely.
            os.replace(tmp_csv, master_csv)                                                                                             # Atomically swap master CSV.
        if verbose and (done_tasks % 10 == 0 or done_tasks == total_tasks):                                                             # Periodic progress update.
            elapsed = time.perf_counter() - t_all                                                                                       # Elapsed wall seconds.
            logger.info(                                                                                                                # Progress telemetry line.
                f"  [{done_tasks:3d}/{total_tasks}] {prob_name:<28} {lake:<18} ({dev}) | rows={len(rows)} | {elapsed:.0f}s"             # Batch status string.
            )                                                                                                                           # End progress log.

    if workers <= 1:                                                                                                                    # Clean in-process execution path.
        for task in cpu_tasks + cuda_tasks:                                                                                             # Run all batches sequentially.
            _collect(*_run_lake_problem_batch(task))                                                                                    # Execute and checkpoint batch.
    else:                                                                                                                               # Multi-worker parallel CPU path.
        ctx = mp.get_context("spawn")                                                                                                   # Fork-safe spawn context.
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as cpu_pool:                                   # Parallel CPU pool.
            pending_cpu = [cpu_pool.submit(_run_lake_problem_batch, t) for t in cpu_tasks]                                              # Submit all CPU jobs immediately.

            # Run CUDA batches sequentially while draining finished CPU futures after each GPU batch
            for c_task in cuda_tasks:                                                                                                   # Dedicated GPU execution lane.
                _collect(*_run_lake_problem_batch(c_task))                                                                              # Run GPU batch and checkpoint.
                still_running = []                                                                                                      # Track unfinished CPU futures.
                for fut in pending_cpu:                                                                                                 # Drain completed CPU batches now.
                    if fut.done():                                                                                                      # Collect finished CPU work.
                        _collect(*fut.result())                                                                                         # Checkpoint CPU rows immediately.
                    else:                                                                                                               # Keep active future in list.
                        still_running.append(fut)                                                                                       # Still executing.
                pending_cpu = still_running                                                                                             # Update pending CPU queue.

            for fut in concurrent.futures.as_completed(pending_cpu):                                                                    # Drain remaining CPU batches.
                _collect(*fut.result())                                                                                                 # Collect and checkpoint CPU batch.

    df = pd.DataFrame(rows)                                                                                                             # Compile master DataFrame.
    df.to_csv(master_csv, index=False)                                                                                                  # Persist final master CSV.
    _compile_summaries(df, metrics_dir)                                                                                                 # Build summary & convergence CSVs.

    if verbose:                                                                                                                         # Final completion summary.
        ok_cnt = int((df["status"] == "ok").sum()) if not df.empty else 0                                                               # Count successful rows.
        logger.info(f"\nBenchmark finished: {ok_cnt}/{len(df)} ok rows in {time.perf_counter() - t_all:.1f}s -> {master_csv}")          # Log final summary.
    return df                                                                                                                           # Return master results DataFrame.

def main() -> None:                                                                                                                     # CLI entrypoint.
    """Parse CLI arguments and launch the structured mGFD benchmark suite."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")                                                                       # Configure info logger.
    parser = argparse.ArgumentParser(description="Run the mGFD v0.13.0 multi-lake PDE benchmark suite.")                                # Argument parser.
    parser.add_argument("--lakes", nargs="*", default=None, help="Optional subset of lakes.")                                           # Lake filter.
    parser.add_argument("--problems", nargs="*", default=None, help="Optional subset of PDE names.")                                    # PDE filter.
    parser.add_argument("--scales", nargs="*", default=None, help="Optional subset of scales (1..5).")                                  # Scale filter.
    parser.add_argument("--configs", nargs="*", default=None, help="Optional subset of config IDs.")                                    # Config filter.
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU worker processes (default: 4).")                           # Worker count flag.
    parser.add_argument("--resume", action="store_true", help="Skip rows already present in benchmark_results.csv.")                    # Resume flag.
    parser.add_argument("--no-showcase", action="store_true", help="Skip rendering representative PNG/MP4/VTK assets.")                 # Visual asset toggle.
    args = parser.parse_args()                                                                                                          # Parse CLI arguments.
    run_benchmark(                                                                                                                      # Launch benchmark run.
        lakes_filter=args.lakes, problems_filter=args.problems, scales_filter=args.scales,                                              # Subset filters.
        configs_filter=args.configs, workers=args.workers, resume=args.resume,                                                          # Workers and resume mode.
        render_showcase=not args.no_showcase, verbose=True,                                                                             # Visual output and verbosity.
    )                                                                                                                                   # End run_benchmark call.

if __name__ == "__main__":                                                                                                              # Script execution guard.
    main()                                                                                                                              # Execute CLI.
