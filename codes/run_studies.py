"""
run_studies - Focused Scientific Studies for mGFD v0.13.0

Overview:
    Executes four targeted scientific studies on the 5 representative lakes to evaluate
    the four core v0.13.0 advances in depth:
      1. Radial weight kernel ablation (all 6 kernels at O(h^2) and O(h^4)).
      2. Fourth-order Biharmonic operator accuracy and coupled BVP convergence.
      3. Meshless h-adaptivity (Solver.solve_adaptive) vs uniform refinement.
      4. Linear solver and NativeAMG scaling across Scales 1..5 (CPU vs CUDA GPU).

Public API:
    run_kernel_ablation         Ablate all 6 radial weight kernels across 5 PDEs.
    run_biharmonic_study        Evaluate 14/15-term Biharmonic operator and coupled BVP.
    run_adaptivity_study        Compare solve_adaptive vs uniform refinement on steep peak.
    run_amg_scaling_study       Benchmark spsolve, ILU, Krylov, and AMG on Scales 1..5.
    run_all_studies             Execute selected or all four focused studies.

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
import argparse                                                                                                                         # CLI argument parsing.
import json                                                                                                                             # Config and manifest loading.
import logging                                                                                                                          # Structured logging.
import os                                                                                                                               # Filesystem path utilities.
import sys                                                                                                                              # Local import pathing.
import time                                                                                                                             # Wall-clock timers.
from typing import Any, Dict, List, Optional, Tuple                                                                                     # Type hinting.

import matplotlib                                                                                                                       # Non-interactive backend setup.
matplotlib.use("Agg")                                                                                                                   # Headless plotting.
import matplotlib.pyplot as plt                                                                                                         # Adaptive node progression plots.
import numpy as np                                                                                                                      # Numerical operations.
import pandas as pd                                                                                                                     # Study CSV output tables.

_CODES_DIR    = os.path.dirname(os.path.abspath(__file__))                                                                              # research/codes directory.
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)                                                                                             # research/ directory.
_REPO_ROOT    = os.path.dirname(_RESEARCH_DIR)                                                                                          # Repository root.
_SRC_DIR      = os.path.join(_REPO_ROOT, "src")                                                                                         # Core library directory.
for _p in (_SRC_DIR, _CODES_DIR):                                                                                                       # Register local search paths.
    if _p not in sys.path:                                                                                                              # Prevent duplicate entries.
        sys.path.insert(0, _p)                                                                                                          # Prepend search path.

from mGFD import Cloud, Dirichlet, PDE, Solver, compute_neighbors                                                                       # High-level OOP solver API.
from mGFD.io import load_cloud                                                                                                          # Cloud file loader.
from mGFD.spatial import SUPPORTED_WEIGHT_KERNELS, compute_sparse_matrix                                                                # Spatial kernels & operators.
from metrics import compute_error_metrics                                                                                               # Standardized error metrics.
from problems import build_problem                                                                                                      # Canonical PDE factory.

logger = logging.getLogger(__name__)                                                                                                    # Module logger.

def _has_cuda() -> bool:                                                                                                                # Probe live CUDA availability.
    """Return True if CuPy is installed and a CUDA GPU device is accessible."""
    try:                                                                                                                                # Guard optional CuPy import.
        import cupy as cp                                                                                                               # Import CuPy.
        return bool(cp.cuda.is_available())                                                                                             # Probe CUDA GPU.
    except Exception:                                                                                                                   # CPU-only fallback.
        return False                                                                                                                    # CUDA unavailable.

def _load_cfg_and_manifest() -> Tuple[Dict[str, Any], Dict[str, Any]]:                                                                  # Load config and dataset manifest.
    """Load research/codes/config.json and research/data/manifest.json."""
    with open(os.path.join(_CODES_DIR, "config.json"), "r", encoding="utf-8") as f:                                                     # Read config JSON.
        cfg = json.load(f)                                                                                                              # Parse config dict.
    with open(os.path.join(_RESEARCH_DIR, "data", "manifest.json"), "r", encoding="utf-8") as f:                                        # Read dataset manifest.
        manifest = json.load(f)                                                                                                         # Parse manifest dict.
    return cfg, manifest                                                                                                                # Return both dictionaries.

def run_kernel_ablation(verbose: bool = True) -> pd.DataFrame:                                                                          # Study 1: 6 radial weight kernels.
    """Evaluate all 6 radial weight kernels at O(h^2) and O(h^4) across the 5 representative lakes."""
    cfg, manifest = _load_cfg_and_manifest()                                                                                            # Load config & manifest.
    metrics_dir   = os.path.join(_RESEARCH_DIR, "results", "metrics")                                                                   # Metrics folder.
    os.makedirs(metrics_dir, exist_ok=True)                                                                                             # Ensure folder exists.

    lakes    = cfg["showcase_lakes"]                                                                                                    # 5 representative lakes.
    problems = ["Poisson", "Poisson_Neumann", "Heat", "Advection_Diffusion", "Wave"]                                                    # Representative 5 PDEs.
    scales   = ["2", "3"]                                                                                                               # Intermediate & fine scales.
    cfl_val  = float(cfg.get("cfl", 0.5))                                                                                               # Target CFL number.
    rows: List[Dict[str, Any]] = []                                                                                                     # Study result rows.

    if verbose:                                                                                                                         # Study header log.
        logger.info("\n=== Study 1: Weight Kernel Ablation (6 kernels x 2 orders x 5 lakes x 5 PDEs) ===")                              # Log study start.

    for lake in lakes:                                                                                                                  # Loop over representative lakes.
        for scale in scales:                                                                                                            # Loop over Scales 2 and 3.
            sc_info = manifest["lakes"][lake]["scales"][scale]                                                                          # Scale metadata.
            p       = load_cloud(os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"]))                                                     # Load cloud array.

            for prob_name in problems:                                                                                                  # Loop over 5 PDEs.
                for order, nvec in ((2, 16), (4, 25)):                                                                                  # Order 2 and order 4.
                    for kernel in SUPPORTED_WEIGHT_KERNELS:                                                                             # All 6 radial kernels.
                        cloud = Cloud.from_array(p)                                                                                     # Fresh Cloud instance.
                        prob  = build_problem(prob_name, cloud)                                                                         # Build PDE problem.
                        solver = Solver(                                                                                                # Configure solver.
                            prob.domain, prob.pde, device="cpu", nvec=nvec, upwind=prob.upwind,                                         # CPU direct reference.
                            cfl=cfl_val, implicit=True, verbose=False, weight_kernel=kernel,                                            # Active radial weight kernel.
                            spatial_order=order, linear_solver="spsolve",                                                               # Direct solve for pure spatial error.
                        )                                                                                                               # End Solver init.
                        result = solver.solve(t_span=prob.t_span) if prob.order > 0 else solver.solve()                                 # Solve PDE.
                        T_arr  = (                                                                                                      # Reconstruct exact time grid.
                            np.linspace(prob.t_span[0], prob.t_span[1], result.solution.shape[1])                                       # Transient times.
                            if (prob.order > 0 and prob.t_span is not None) else None                                                   # None if stationary.
                        )                                                                                                               # End time grid.
                        u_ex   = prob.exact_fn(p, T_arr)                                                                                # Exact analytical solution.
                        errs   = compute_error_metrics(p, result.neighbors, result.solution, u_ex)                                      # Compute error norms.

                        rows.append({                                                                                                   # Record kernel trial.
                            "lake": lake, "scale": int(scale), "num_nodes": int(p.shape[0]),                                            # Geometry columns.
                            "empirical_h": float(sc_info["empirical_h"]), "problem": prob_name,                                         # Spacing and PDE.
                            "spatial_order": order, "nvec": nvec, "weight_kernel": kernel,                                              # Discretization columns.
                            "rmse": errs["rmse"], "area_rmse": errs["area_rmse"],                                                       # Error norms.
                            "max_abs_error": errs["max_abs_error"], "rel_l2_error": errs["rel_l2_error"],                               # Peak & relative errors.
                            "compute_time_s": round(float(result.compute_time), 6),                                                     # Runtime in seconds.
                        })                                                                                                              # End row dict.
        if verbose:                                                                                                                     # Per-lake progress log.
            logger.info(f"  Kernel ablation completed for {lake} ({len(rows)} rows)")                                                   # Log progress.

    df  = pd.DataFrame(rows)                                                                                                            # Build DataFrame.
    out = os.path.join(metrics_dir, "study_weight_kernels.csv")                                                                         # Output CSV path.
    df.to_csv(out, index=False)                                                                                                         # Persist study CSV.
    if verbose:                                                                                                                         # Completion summary.
        logger.info(f"Saved Study 1 ({len(df)} rows) -> {out}")                                                                         # Log output path.
    return df                                                                                                                           # Return DataFrame.

def run_biharmonic_study(verbose: bool = True) -> pd.DataFrame:                                                                         # Study 2: 4th-order Biharmonic.
    """Evaluate direct 14/15-term Biharmonic operator accuracy and coupled BVP convergence."""
    cfg, manifest = _load_cfg_and_manifest()                                                                                            # Load config & manifest.
    metrics_dir   = os.path.join(_RESEARCH_DIR, "results", "metrics")                                                                   # Metrics folder.
    os.makedirs(metrics_dir, exist_ok=True)                                                                                             # Ensure folder exists.

    lakes  = cfg["showcase_lakes"]                                                                                                      # 5 representative lakes.
    scales = sorted(cfg["dataset_generation"]["scales_base_h"].keys(), key=int)                                                         # Full 5-scale sequence.
    rows: List[Dict[str, Any]] = []                                                                                                     # Study result rows.

    L14      = np.zeros(14, dtype=np.float64)                                                                                           # Pure Biharmonic nabla^4 u.
    L14[9]   = 24.0                                                                                                                     # 4! for u_xxxx.
    L14[11]  = 8.0                                                                                                                      # 2 * (2!2!) for 2 u_xxyy.
    L14[13]  = 24.0                                                                                                                     # 4! for u_yyyy.
    L15      = np.zeros(15, dtype=np.float64)                                                                                           # Biharmonic + 3u operator.
    L15[:14] = L14                                                                                                                      # Copy 4th-order weights.
    L15[14]  = 3.0                                                                                                                      # Reaction term +3u.

    if verbose:                                                                                                                         # Study header log.
        logger.info(f"\n=== Study 2: Fourth-Order Biharmonic Operator & Coupled BVP (5 lakes x {len(scales)} scales) ===")              # Log study start.

    for lake in lakes:                                                                                                                  # Loop over representative lakes.
        for scale in scales:                                                                                                            # Loop over Scales 1..4.
            sc_info = manifest["lakes"][lake]["scales"][scale]                                                                          # Scale metadata.
            p       = load_cloud(os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"]))                                                     # Load cloud array.
            x, y    = p[:, 0], p[:, 1]                                                                                                  # Coordinate vectors.
            inner   = p[:, 2] == 0                                                                                                      # Interior node mask.
            h_emp   = float(sc_info["empirical_h"])                                                                                     # Empirical node spacing.

            # 1. Direct 14-term & 15-term Biharmonic operator accuracy on smooth trigonometric field
            vec4      = compute_neighbors(p, nvec=25, min_neighbors=20)                                                                 # 4th-order stars.
            u_trig    = np.sin(np.pi * x) * np.sin(np.pi * y)                                                                           # Smooth test function.
            b_exact   = 4.0 * (np.pi**4) * u_trig                                                                                       # Exact nabla^4 u.
            t0        = time.perf_counter()                                                                                             # Timer start.
            K14       = compute_sparse_matrix(p, vec4, L14, weight_kernel="wendland_c4", spatial_order=4)                               # Direct 14-term operator.
            K15       = compute_sparse_matrix(p, vec4, L15, weight_kernel="wendland_c4", spatial_order=4)                               # Direct 15-term operator.
            t_op      = time.perf_counter() - t0                                                                                        # Assembly runtime.
            err14     = (K14 @ u_trig)[inner] - b_exact[inner]                                                                          # Interior residual 14-term.
            err15     = (K15 @ u_trig)[inner] - (b_exact[inner] + 3.0 * u_trig[inner])                                                  # Interior residual 15-term.
            b_norm    = float(np.linalg.norm(b_exact[inner]))                                                                           # Reference norm.

            rows.append({                                                                                                               # Direct 14-term record.
                "lake": lake, "scale": int(scale), "num_nodes": int(p.shape[0]), "empirical_h": h_emp,                                  # Geometry columns.
                "mode": "direct_operator_14", "spatial_order": 4, "rmse": float(np.sqrt(np.mean(err14**2))),                            # Operator RMSE.
                "rel_l2_error": float(np.linalg.norm(err14) / b_norm), "max_abs_error": float(np.max(np.abs(err14))),                   # Relative & peak errors.
                "compute_time_s": round(t_op, 6),                                                                                       # Runtime.
            })                                                                                                                          # End direct 14-term record.
            rows.append({                                                                                                               # Direct 15-term record.
                "lake": lake, "scale": int(scale), "num_nodes": int(p.shape[0]), "empirical_h": h_emp,                                  # Geometry columns.
                "mode": "direct_operator_15_reaction", "spatial_order": 4, "rmse": float(np.sqrt(np.mean(err15**2))),                   # Operator+reaction RMSE.
                "rel_l2_error": float(np.linalg.norm(err15) / float(np.linalg.norm(b_exact[inner] + 3.0 * u_trig[inner]))),             # Relative error.
                "max_abs_error": float(np.max(np.abs(err15))), "compute_time_s": round(t_op, 6),                                        # Peak error & runtime.
            })                                                                                                                          # End direct 15-term record.

            # 2. Coupled simply-supported Biharmonic BVP: nabla^2 w = f, nabla^2 u = w (O(h^2) vs O(h^4))
            w_bc  = lambda xx, yy: -2.0 * (np.pi**2) * np.sin(np.pi * xx) * np.sin(np.pi * yy)                                          # Exact w = nabla^2 u on boundary.
            f_bih = lambda xx, yy: 4.0 * (np.pi**4) * np.sin(np.pi * xx) * np.sin(np.pi * yy)                                           # Exact Biharmonic forcing.
            u_bc  = lambda xx, yy: np.sin(np.pi * xx) * np.sin(np.pi * yy)                                                              # Exact u on boundary.

            for order, nvec in ((2, 16), (4, 25)):                                                                                      # Compare O(h^2) vs O(h^4) BVP.
                t_bvp = time.perf_counter()                                                                                             # Timer start.
                c1    = Cloud.from_array(p)                                                                                             # Stage 1 cloud.
                r1    = Solver(                                                                                                         # Stage 1: solve nabla^2 w = f.
                    c1.set_boundary(Dirichlet(w_bc)), PDE(operator=[0, 0, 2, 0, 2, 0], source=f_bih, order=0),                          # Stage 1 Poisson problem.
                    nvec=nvec, weight_kernel="wendland_c4", spatial_order=order, linear_solver="amg", verbose=False,                    # Wendland C4 + AMG.
                ).solve()                                                                                                               # Solve Stage 1.
                c2    = Cloud.from_array(p)                                                                                             # Stage 2 cloud.
                r2    = Solver(                                                                                                         # Stage 2: solve nabla^2 u = w.
                    c2.set_boundary(Dirichlet(u_bc)), PDE(operator=[0, 0, 2, 0, 2, 0], source=r1.solution, order=0),                    # Stage 2 coupled Poisson.
                    nvec=nvec, weight_kernel="wendland_c4", spatial_order=order, linear_solver="amg", verbose=False,                    # Wendland C4 + AMG.
                ).solve()                                                                                                               # Solve Stage 2.
                dt_bvp = time.perf_counter() - t_bvp                                                                                    # Total coupled runtime.
                errs   = compute_error_metrics(p, r2.neighbors, r2.solution, u_trig)                                                    # Compute BVP error norms.

                rows.append({                                                                                                           # Coupled BVP record.
                    "lake": lake, "scale": int(scale), "num_nodes": int(p.shape[0]), "empirical_h": h_emp,                              # Geometry columns.
                    "mode": "coupled_bvp", "spatial_order": order, "rmse": errs["rmse"],                                                # Coupled BVP RMSE.
                    "rel_l2_error": errs["rel_l2_error"], "max_abs_error": errs["max_abs_error"],                                       # Relative & peak errors.
                    "compute_time_s": round(dt_bvp, 6),                                                                                 # Coupled solve runtime.
                })                                                                                                                      # End BVP record.
        if verbose:                                                                                                                     # Per-lake progress log.
            logger.info(f"  Biharmonic study completed for {lake}")                                                                     # Log progress.

    df  = pd.DataFrame(rows)                                                                                                            # Build DataFrame.
    out = os.path.join(metrics_dir, "study_biharmonic.csv")                                                                             # Output CSV path.
    df.to_csv(out, index=False)                                                                                                         # Persist study CSV.
    if verbose:                                                                                                                         # Completion summary.
        logger.info(f"Saved Study 2 ({len(df)} rows) -> {out}")                                                                         # Log output path.
    return df                                                                                                                           # Return DataFrame.

def run_adaptivity_study(verbose: bool = True) -> pd.DataFrame:                                                                         # Study 3: Meshless h-adaptivity.
    """Compare Solver.solve_adaptive() vs uniform Scales 1..4 on a steep localized Gaussian peak."""
    cfg, manifest = _load_cfg_and_manifest()                                                                                            # Load config & manifest.
    metrics_dir   = os.path.join(_RESEARCH_DIR, "results", "metrics")                                                                   # Metrics folder.
    showcase_root = os.path.join(_RESEARCH_DIR, "results", "showcase")                                                                  # Visual output folder.
    os.makedirs(metrics_dir, exist_ok=True)                                                                                             # Ensure metrics dir exists.

    lakes = cfg["showcase_lakes"]                                                                                                       # 5 representative lakes.
    alpha = 80.0                                                                                                                        # Steep localized peak sharpness.
    rows: List[Dict[str, Any]] = []                                                                                                     # Study result rows.

    if verbose:                                                                                                                         # Study header log.
        logger.info("\n=== Study 3: Meshless h-Adaptivity vs Uniform Refinement (5 lakes, alpha=80 peak) ===")                          # Log study start.

    for lake in lakes:                                                                                                                  # Loop over representative lakes.
        slug     = manifest["lakes"][lake]["slug"]                                                                                      # ASCII slug.
        p1       = load_cloud(os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["1"]["cloud_csv"]))                         # Base coarse Scale 1 cloud.
        inner1   = p1[p1[:, 2] == 0]                                                                                                    # Interior nodes of Scale 1.
        xm, ym   = float(np.mean(p1[:, 0])), float(np.mean(p1[:, 1]))                                                                   # Centroid coordinates.
        idx_c    = int(np.argmin((inner1[:, 0] - xm)**2 + (inner1[:, 1] - ym)**2))                                                      # Nearest interior node to center.
        xc, yc   = float(inner1[idx_c, 0]), float(inner1[idx_c, 1])                                                                     # Peak center (same across scales).

        u_exact = lambda xx, yy: np.exp(-alpha * ((xx - xc)**2 + (yy - yc)**2))                                                         # Sharp Gaussian exact solution.
        f_src   = lambda xx, yy: 4.0 * alpha * (alpha * ((xx - xc)**2 + (yy - yc)**2) - 1.0) * u_exact(xx, yy)                          # Exact Laplacian forcing.

        # 1. Uniform baseline across Scales 1..4
        for scale in ("1", "2", "3", "4"):                                                                                              # Evaluate all 4 uniform scales.
            p_u = load_cloud(os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"][scale]["cloud_csv"]))                        # Load uniform cloud.
            for order, nvec in ((2, 16), (4, 25)):                                                                                      # Order 2 and order 4.
                cloud = Cloud.from_array(p_u)                                                                                           # Instantiate Cloud.
                dom   = cloud.set_boundary(Dirichlet(u_exact))                                                                          # Dirichlet peak BC.
                pde   = PDE(operator=[0, 0, 2, 0, 2, 0], source=f_src, order=0)                                                         # Poisson PDE.
                res   = Solver(                                                                                                         # Uniform solve.
                    dom, pde, nvec=nvec, weight_kernel="wendland_c4", spatial_order=order, linear_solver="amg", verbose=False,          # Wendland C4 + AMG.
                ).solve()                                                                                                               # Run solve.
                errs  = compute_error_metrics(p_u, res.neighbors, res.solution, u_exact(p_u[:, 0], p_u[:, 1]))                          # Compute errors.
                rows.append({                                                                                                           # Uniform trial record.
                    "lake": lake, "strategy": "uniform", "spatial_order": order, "level": int(scale),                                   # Strategy & scale level.
                    "num_nodes": int(p_u.shape[0]), "rmse": errs["rmse"], "max_abs_error": errs["max_abs_error"],                       # Nodes & error norms.
                    "rel_l2_error": errs["rel_l2_error"], "compute_time_s": round(float(res.compute_time), 6),                          # Runtime.
                })                                                                                                                      # End uniform record.

        # 2. Adaptive refinement starting from Scale 1 (0, 1, 2, 3 refinement passes)
        for order, nvec in ((2, 16), (4, 25)):                                                                                          # Order 2 and order 4 adaptive.
            level_clouds: List[np.ndarray] = []                                                                                         # Store clouds for progression plot.
            for n_pass in (0, 1, 2, 3):                                                                                                 # 4 progressive refinement levels.
                c_lvl = Cloud.from_array(p1)                                                                                            # Start from coarse Scale 1.
                r_lvl = Solver(                                                                                                         # Configure adaptive Solver.
                    c_lvl.set_boundary(Dirichlet(u_exact)), PDE(operator=[0, 0, 2, 0, 2, 0], source=f_src, order=0),                    # Localized peak PDE.
                    nvec=nvec, weight_kernel="wendland_c4", spatial_order=order, linear_solver="amg", verbose=False,                    # Wendland C4 + AMG.
                ).solve_adaptive(max_levels=n_pass, tol=0.0, indicator="combined", dorfler_theta=0.45)                                  # Dörfler bulk marking.
                p_cur = r_lvl.p if r_lvl.p is not None else p1                                                                          # Refined cloud at level.
                e_cur = compute_error_metrics(p_cur, r_lvl.neighbors, r_lvl.solution, u_exact(p_cur[:, 0], p_cur[:, 1]))                # Exact error metrics.
                level_clouds.append(p_cur)                                                                                              # Store cloud snapshot.
                rows.append({                                                                                                           # Record exact level row.
                    "lake": lake, "strategy": "adaptive_dorfler", "spatial_order": order, "level": n_pass + 1,                          # Level metadata.
                    "num_nodes": int(p_cur.shape[0]), "rmse": e_cur["rmse"], "max_abs_error": e_cur["max_abs_error"],                   # Nodes & error norms.
                    "rel_l2_error": e_cur["rel_l2_error"], "compute_time_s": round(float(r_lvl.compute_time), 6),                       # Runtime.
                })                                                                                                                      # End level row.

            if lake == "Patzcuaro" and order == 4 and len(level_clouds) == 4:                                                           # Save adaptive progression panel.
                fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=220)                                                              # 4-panel progression figure.
                for ax, pc, lvl_i in zip(axes, level_clouds, range(1, 5)):                                                              # Plot each adaptive level.
                    inn = pc[:, 2] == 0                                                                                                 # Interior nodes mask.
                    bnd = pc[:, 2] != 0                                                                                                 # Boundary nodes mask.
                    ax.scatter(pc[inn, 0], pc[inn, 1], s=2.2, c="#1f77b4", alpha=0.7, edgecolors="none")                                # Interior nodes scatter.
                    ax.scatter(pc[bnd, 0], pc[bnd, 1], s=4.0, c="#d62728", edgecolors="none")                                           # Boundary nodes scatter.
                    ax.set_aspect("equal")                                                                                              # Preserve 1:1 lake geometry.
                    ax.set_title(f"Level {lvl_i} (N = {len(pc):,})", fontsize=10, fontweight="bold")                                    # Panel title with node count.
                    ax.set_xticks([])                                                                                                   # Clean axis ticks.
                    ax.set_yticks([])                                                                                                   # Clean axis ticks.
                fig.suptitle("Patzcuaro: Meshless h-Adaptivity (O(h^4) Wendland C4, Dorfler Marking)", fontsize=12, fontweight="bold")  # Main figure title.
                plt.tight_layout()                                                                                                      # Adjust panel spacing.
                out_dir = os.path.join(showcase_root, slug)                                                                             # Patzcuaro visual output dir.
                os.makedirs(out_dir, exist_ok=True)                                                                                     # Create directory if missing.
                fig.savefig(os.path.join(out_dir, f"{slug}_h_adaptivity.png"), bbox_inches="tight")                                     # Save progression panel.
                plt.close(fig)                                                                                                          # Release Matplotlib figure.

        if verbose:                                                                                                                     # Per-lake progress log.
            logger.info(f"  h-Adaptivity study completed for {lake}")                                                                   # Log progress.

    df  = pd.DataFrame(rows)                                                                                                            # Build DataFrame.
    out = os.path.join(metrics_dir, "study_adaptivity.csv")                                                                             # Output CSV path.
    df.to_csv(out, index=False)                                                                                                         # Persist study CSV.
    if verbose:                                                                                                                         # Completion summary.
        logger.info(f"Saved Study 3 ({len(df)} rows) -> {out}")                                                                         # Log output path.
    return df                                                                                                                           # Return DataFrame.

def run_amg_scaling_study(verbose: bool = True) -> pd.DataFrame:                                                                        # Study 4: AMG scaling Scales 1..5.
    """Benchmark spsolve, Krylov+ILU, and NativeAMG (CPU & CUDA) across Scales 1..5."""
    cfg, manifest = _load_cfg_and_manifest()                                                                                            # Load config & manifest.
    metrics_dir   = os.path.join(_RESEARCH_DIR, "results", "metrics")                                                                   # Metrics folder.
    os.makedirs(metrics_dir, exist_ok=True)                                                                                             # Ensure folder exists.

    lakes    = cfg["amg_scale5_lakes"]                                                                                                  # 3 Scale-5 AMG lakes.
    problems = ["Poisson", "Poisson_Neumann", "Perturbation", "Heat", "Wave"]                                                           # 5 scaling PDEs.
    cuda_ok  = _has_cuda()                                                                                                              # Probe CUDA availability.
    cfl_val  = float(cfg.get("cfl", 0.5))                                                                                               # Target CFL number.
    tol_val  = float(cfg.get("tol", 1e-9))                                                                                              # Iterative tolerance.
    rows: List[Dict[str, Any]] = []                                                                                                     # Study result rows.

    if verbose:                                                                                                                         # Study header log.
        logger.info(f"\n=== Study 4: Linear Solver & AMG Scaling (Scales 1..5, cuda={cuda_ok}) ===")                                    # Log study start.

    for lake in lakes:                                                                                                                  # Loop over Scale-5 lakes.
        avail_scales = sorted(manifest["lakes"][lake]["scales"].keys(), key=int)                                                        # Scales 1..5.
        for scale in avail_scales:                                                                                                      # Loop over scales 1..5.
            sc_info = manifest["lakes"][lake]["scales"][scale]                                                                          # Scale metadata.
            p       = load_cloud(os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"]))                                                     # Load cloud array.

            for prob_name in problems:                                                                                                  # Loop over 5 PDEs.
                solver_specs = [                                                                                                        # Solver/device pairs to compare.
                    ("spsolve", None, "cpu"),                                                                                           # Direct SuperLU CPU baseline.
                    ("bicgstab" if prob_name == "Perturbation" else "cg", "ilu", "cpu"),                                                # Krylov + ILU CPU baseline.
                    ("amg", "amg", "cpu"),                                                                                              # NativeAMG CPU.
                ]                                                                                                                       # End CPU solver specs.
                if cuda_ok:                                                                                                             # Add CUDA AMG when available.
                    solver_specs.append(("amg", "amg", "cuda"))                                                                         # NativeAMG CUDA GPU.

                for order, nvec in ((2, 16), (4, 25)):                                                                                  # Both O(h^2) and O(h^4).
                    for lin_solver, precond, dev in solver_specs:                                                                       # Run each solver configuration.
                        cloud  = Cloud.from_array(p)                                                                                    # Fresh Cloud instance.
                        prob   = build_problem(prob_name, cloud)                                                                        # Build PDE instance.
                        # Cap transient horizon on Scale 5 to keep multi-solver comparison crisp while measuring per-step scaling
                        t_span = prob.t_span                                                                                            # Default physical time horizon.
                        if prob.order > 0 and scale == "5" and t_span is not None:                                                      # Shorten Scale 5 transient horizon.
                            t_span = (t_span[0], min(t_span[1], 0.1))                                                                   # Fixed short window on ~50k nodes.

                        try:                                                                                                            # Execute solver cleanly.
                            solver = Solver(                                                                                            # Configure OOP Solver.
                                prob.domain, prob.pde, device=dev, nvec=nvec, upwind=prob.upwind,                                       # Device, star, upwind.
                                cfl=cfl_val, implicit=True, verbose=False, weight_kernel="wendland_c4",                                 # Wendland C4 kernel.
                                spatial_order=order, linear_solver=lin_solver, preconditioner=precond, tol=tol_val,                     # Solver & preconditioner.
                            )                                                                                                           # End Solver init.
                            result = solver.solve(t_span=t_span) if prob.order > 0 else solver.solve()                                  # Solve PDE.
                            T_arr  = (                                                                                                  # Discrete time grid.
                                np.linspace(t_span[0], t_span[1], result.solution.shape[1])                                             # Transient times.
                                if (prob.order > 0 and t_span is not None) else None                                                    # None if stationary.
                            )                                                                                                           # End time grid.
                            u_ex   = prob.exact_fn(p, T_arr)                                                                            # Exact analytical solution.
                            errs   = compute_error_metrics(p, result.neighbors, result.solution, u_ex)                                  # Compute accuracy metrics.

                            rows.append({                                                                                               # Record scaling trial.
                                "lake": lake, "scale": int(scale), "num_nodes": int(p.shape[0]),                                        # Geometry columns.
                                "empirical_h": float(sc_info["empirical_h"]), "problem": prob_name,                                     # Spacing and PDE.
                                "spatial_order": order, "linear_solver": lin_solver,                                                    # Order & solver.
                                "preconditioner": precond or "none", "device": dev,                                                     # Preconditioner & device.
                                "converged": bool(result.converged),                                                                    # Convergence status.
                                "compute_time_s": round(float(result.compute_time), 6),                                                 # Wall seconds.
                                "t_steps": int(result.t_steps) if result.t_steps is not None else 1,                                    # Time step count.
                                "iterations": int(result.iterations) if result.iterations is not None else 0,                           # Solver iterations.
                                "rmse": errs["rmse"], "max_abs_error": errs["max_abs_error"], "status": "ok",                           # Accuracy & status.
                            })                                                                                                          # End scaling record.
                        except Exception as exc:                                                                                        # Capture solver error.
                            logger.warning(f"  Scaling warning {lake}/S{scale} {prob_name} o={order} {lin_solver}/{dev}: {exc}")        # Log warning cleanly.
                            rows.append({                                                                                               # Record failure cleanly.
                                "lake": lake, "scale": int(scale), "num_nodes": int(p.shape[0]),                                        # Geometry columns.
                                "empirical_h": float(sc_info["empirical_h"]), "problem": prob_name,                                     # Spacing and PDE.
                                "spatial_order": order, "linear_solver": lin_solver,                                                    # Order & solver.
                                "preconditioner": precond or "none", "device": dev,                                                     # Preconditioner & device.
                                "converged": False, "compute_time_s": np.nan, "t_steps": 0, "iterations": 0,                            # Blank telemetry.
                                "rmse": np.nan, "max_abs_error": np.nan, "status": f"error: {exc}",                                     # Error detail.
                            })                                                                                                          # End failure record.
            if verbose:                                                                                                                 # Per-scale progress log.
                logger.info(f"  AMG scaling completed for {lake} Scale {scale} (N={p.shape[0]:,})")                                     # Log scale progress.

    df  = pd.DataFrame(rows)                                                                                                            # Build DataFrame.
    out = os.path.join(metrics_dir, "study_amg_scaling.csv")                                                                            # Output CSV path.
    df.to_csv(out, index=False)                                                                                                         # Persist study CSV.
    if verbose:                                                                                                                         # Completion summary.
        logger.info(f"Saved Study 4 ({len(df)} rows) -> {out}")                                                                         # Log output path.
    return df                                                                                                                           # Return DataFrame.

def run_all_studies(selected: Optional[List[str]] = None, verbose: bool = True) -> None:                                                # Run all or chosen studies.
    """Execute the four focused v0.13.0 scientific studies."""
    study_map = {                                                                                                                       # Study dispatch table.
        "kernels": run_kernel_ablation,                                                                                                 # Study 1.
        "biharmonic": run_biharmonic_study,                                                                                             # Study 2.
        "adaptivity": run_adaptivity_study,                                                                                             # Study 3.
        "amg": run_amg_scaling_study,                                                                                                   # Study 4.
    }                                                                                                                                   # End dispatch map.
    to_run = selected or list(study_map.keys())                                                                                         # Default to all 4 studies.
    for key in to_run:                                                                                                                  # Invoke each requested study.
        if key not in study_map:                                                                                                        # Validate study name.
            raise ValueError(f"Unknown study '{key}'. Choose from {list(study_map.keys())}.")                                           # Reject invalid name.
        study_map[key](verbose=verbose)                                                                                                 # Execute study.

def main() -> None:                                                                                                                     # CLI entrypoint.
    """Parse CLI arguments and run selected focused scientific studies."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")                                                                       # Configure info logger.
    parser = argparse.ArgumentParser(description="Run focused mGFD v0.13.0 scientific studies.")                                        # Argument parser.
    parser.add_argument("--studies", nargs="*", default=None, choices=["kernels", "biharmonic", "adaptivity", "amg"],                   # Optional subset selector.
                        help="Studies to execute (default: all four).")                                                                 # Help description.
    args = parser.parse_args()                                                                                                          # Parse CLI arguments.
    run_all_studies(selected=args.studies, verbose=True)                                                                                # Run requested studies.

if __name__ == "__main__":                                                                                                              # Script execution guard.
    main()                                                                                                                              # Execute CLI.
