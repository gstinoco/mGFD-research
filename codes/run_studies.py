"""
run_studies - Focused Scientific Studies for mGFD v0.13.2

Overview:
    Executes three targeted scientific studies on the 5 representative lakes to evaluate
    mGFD v0.13.2 advances in depth:
      1. Fourth-order Biharmonic operator accuracy and coupled BVP convergence.
      2. Meshless h-adaptivity (Solver.solve_adaptive) vs uniform refinement.
      3. Linear solver and NativeAMG scaling across Scales 1..5 (CPU vs CUDA GPU).

Public API:
    run_biharmonic_study        Evaluate 14/15-term Biharmonic operator and coupled BVP.
    run_adaptivity_study        Compare solve_adaptive vs uniform refinement on steep peak.
    run_amg_scaling_study       Benchmark spsolve, ILU, Krylov, and AMG on Scales 1..5.
    run_all_studies             Execute selected or all three focused studies.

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
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
_REPO_ROOT = os.path.dirname(_RESEARCH_DIR)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
for _p in (_SRC_DIR, _CODES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metrics import compute_error_metrics
from mGFD import PDE, Cloud, Dirichlet, Solver, compute_neighbors
from mGFD.io import load_cloud
from mGFD.spatial import compute_sparse_matrix
from problems import build_problem

logger = logging.getLogger(__name__)


def _has_cuda() -> bool:
    """Return True if CuPy is installed and a CUDA GPU device is accessible."""
    try:
        import cupy as cp

        return bool(cp.cuda.is_available())
    except Exception:
        return False


def _load_cfg_and_manifest() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load codes/config.json and data/manifest.json."""
    with open(os.path.join(_CODES_DIR, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(_RESEARCH_DIR, "data", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return cfg, manifest


def run_biharmonic_study(verbose: bool = True) -> pd.DataFrame:
    """Evaluate direct 14/15-term Biharmonic operator accuracy and coupled BVP convergence."""
    cfg, manifest = _load_cfg_and_manifest()
    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    lakes = cfg["showcase_lakes"]
    scales = sorted(cfg["dataset_generation"]["scales_base_h"].keys(), key=int)
    rows: List[Dict[str, Any]] = []

    L14 = np.zeros(14, dtype=np.float64)
    L14[9] = 24.0
    L14[11] = 8.0
    L14[13] = 24.0
    L15 = np.zeros(15, dtype=np.float64)
    L15[:14] = L14
    L15[14] = 3.0

    if verbose:
        logger.info(
            f"\n=== Study 2: Fourth-Order Biharmonic Operator & Coupled BVP (5 lakes x {len(scales)} scales) ==="
        )

    for lake in lakes:
        for scale in scales:
            sc_info = manifest["lakes"][lake]["scales"][scale]
            p = load_cloud(os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"]))
            x, y = p[:, 0], p[:, 1]
            inner = p[:, 2] == 0
            h_emp = float(sc_info["empirical_h"])

            # 1. Direct 14-term & 15-term Biharmonic operator accuracy on smooth trigonometric field
            vec4 = compute_neighbors(p, nvec=25, min_neighbors=20)
            u_trig = np.sin(np.pi * x) * np.sin(np.pi * y)
            b_exact = 4.0 * (np.pi**4) * u_trig
            t0 = time.perf_counter()
            K14 = compute_sparse_matrix(p, vec4, L14, spatial_order=4)
            K15 = compute_sparse_matrix(p, vec4, L15, spatial_order=4)
            t_op = time.perf_counter() - t0
            err14 = (K14 @ u_trig)[inner] - b_exact[inner]
            err15 = (K15 @ u_trig)[inner] - (b_exact[inner] + 3.0 * u_trig[inner])
            b_norm = float(np.linalg.norm(b_exact[inner]))

            rows.append(
                {
                    "lake": lake,
                    "scale": int(scale),
                    "num_nodes": int(p.shape[0]),
                    "empirical_h": h_emp,
                    "mode": "direct_operator_14",
                    "spatial_order": 4,
                    "rmse": float(np.sqrt(np.mean(err14**2))),
                    "rel_l2_error": float(np.linalg.norm(err14) / b_norm),
                    "max_abs_error": float(np.max(np.abs(err14))),
                    "compute_time_s": round(t_op, 6),
                }
            )
            rows.append(
                {
                    "lake": lake,
                    "scale": int(scale),
                    "num_nodes": int(p.shape[0]),
                    "empirical_h": h_emp,
                    "mode": "direct_operator_15_reaction",
                    "spatial_order": 4,
                    "rmse": float(np.sqrt(np.mean(err15**2))),
                    "rel_l2_error": float(
                        np.linalg.norm(err15)
                        / float(np.linalg.norm(b_exact[inner] + 3.0 * u_trig[inner]))
                    ),
                    "max_abs_error": float(np.max(np.abs(err15))),
                    "compute_time_s": round(t_op, 6),
                }
            )

            # 2. Coupled simply-supported Biharmonic BVP: nabla^2 w = f, nabla^2 u = w (O(h^2) vs O(h^4))
            w_bc = lambda xx, yy: -2.0 * (np.pi**2) * np.sin(np.pi * xx) * np.sin(np.pi * yy)
            f_bih = lambda xx, yy: 4.0 * (np.pi**4) * np.sin(np.pi * xx) * np.sin(np.pi * yy)
            u_bc = lambda xx, yy: np.sin(np.pi * xx) * np.sin(np.pi * yy)

            for order, nvec in ((2, 16), (4, 25)):
                t_bvp = time.perf_counter()
                c1 = Cloud.from_array(p)
                r1 = Solver(
                    c1.set_boundary(Dirichlet(w_bc)),
                    PDE(operator=[0, 0, 2, 0, 2, 0], source=f_bih, order=0),
                    nvec=nvec,
                    spatial_order=order,
                    linear_solver="amg",
                    verbose=False,
                ).solve()
                c2 = Cloud.from_array(p)
                r2 = Solver(
                    c2.set_boundary(Dirichlet(u_bc)),
                    PDE(operator=[0, 0, 2, 0, 2, 0], source=r1.solution, order=0),
                    nvec=nvec,
                    spatial_order=order,
                    linear_solver="amg",
                    verbose=False,
                ).solve()
                dt_bvp = time.perf_counter() - t_bvp
                errs = compute_error_metrics(p, r2.neighbors, r2.solution, u_trig)

                rows.append(
                    {
                        "lake": lake,
                        "scale": int(scale),
                        "num_nodes": int(p.shape[0]),
                        "empirical_h": h_emp,
                        "mode": "coupled_bvp",
                        "spatial_order": order,
                        "rmse": errs["rmse"],
                        "rel_l2_error": errs["rel_l2_error"],
                        "max_abs_error": errs["max_abs_error"],
                        "compute_time_s": round(dt_bvp, 6),
                    }
                )
        if verbose:
            logger.info(f"  Biharmonic study completed for {lake}")

    df = pd.DataFrame(rows)
    out = os.path.join(metrics_dir, "study_biharmonic.csv")
    df.to_csv(out, index=False)
    if verbose:
        logger.info(f"Saved Study 2 ({len(df)} rows) -> {out}")
    return df


def run_adaptivity_study(verbose: bool = True) -> pd.DataFrame:
    """Compare Solver.solve_adaptive() vs uniform Scales 1..4 on a steep localized Gaussian peak."""
    cfg, manifest = _load_cfg_and_manifest()
    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")
    showcase_root = os.path.join(_RESEARCH_DIR, "results", "showcase")
    os.makedirs(metrics_dir, exist_ok=True)

    lakes = cfg["showcase_lakes"]
    alpha = 80.0
    rows: List[Dict[str, Any]] = []

    if verbose:
        logger.info(
            "\n=== Study 3: Meshless h-Adaptivity vs Uniform Refinement (5 lakes, alpha=80 peak) ==="
        )

    for lake in lakes:
        slug = manifest["lakes"][lake]["slug"]
        p1 = load_cloud(
            os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["1"]["cloud_csv"])
        )
        inner1 = p1[p1[:, 2] == 0]
        xm, ym = float(np.mean(p1[:, 0])), float(np.mean(p1[:, 1]))
        idx_c = int(np.argmin((inner1[:, 0] - xm) ** 2 + (inner1[:, 1] - ym) ** 2))
        xc, yc = float(inner1[idx_c, 0]), float(inner1[idx_c, 1])

        u_exact = lambda xx, yy: np.exp(-alpha * ((xx - xc) ** 2 + (yy - yc) ** 2))
        f_src = (
            lambda xx, yy: 4.0
            * alpha
            * (alpha * ((xx - xc) ** 2 + (yy - yc) ** 2) - 1.0)
            * u_exact(xx, yy)
        )

        # 1. Uniform baseline across Scales 1..4
        for scale in ("1", "2", "3", "4"):
            p_u = load_cloud(
                os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"][scale]["cloud_csv"])
            )
            for order, nvec in ((2, 16), (4, 25)):
                cloud = Cloud.from_array(p_u)
                dom = cloud.set_boundary(Dirichlet(u_exact))
                pde = PDE(operator=[0, 0, 2, 0, 2, 0], source=f_src, order=0)
                res = Solver(
                    dom,
                    pde,
                    nvec=nvec,
                    spatial_order=order,
                    linear_solver="amg",
                    verbose=False,
                ).solve()
                errs = compute_error_metrics(
                    p_u, res.neighbors, res.solution, u_exact(p_u[:, 0], p_u[:, 1])
                )
                rows.append(
                    {
                        "lake": lake,
                        "strategy": "uniform",
                        "spatial_order": order,
                        "level": int(scale),
                        "num_nodes": int(p_u.shape[0]),
                        "rmse": errs["rmse"],
                        "max_abs_error": errs["max_abs_error"],
                        "rel_l2_error": errs["rel_l2_error"],
                        "compute_time_s": round(float(res.compute_time), 6),
                    }
                )

        # 2. Adaptive refinement starting from Scale 1 (0, 1, 2, 3 refinement passes)
        for order, nvec in ((2, 16), (4, 25)):
            level_clouds: List[np.ndarray] = []
            for n_pass in (0, 1, 2, 3):
                c_lvl = Cloud.from_array(p1)
                r_lvl = Solver(
                    c_lvl.set_boundary(Dirichlet(u_exact)),
                    PDE(operator=[0, 0, 2, 0, 2, 0], source=f_src, order=0),
                    nvec=nvec,
                    spatial_order=order,
                    linear_solver="amg",
                    verbose=False,
                ).solve_adaptive(
                    max_levels=n_pass, tol=0.0, indicator="combined", dorfler_theta=0.45
                )
                p_cur = r_lvl.p if r_lvl.p is not None else p1
                e_cur = compute_error_metrics(
                    p_cur, r_lvl.neighbors, r_lvl.solution, u_exact(p_cur[:, 0], p_cur[:, 1])
                )
                level_clouds.append(p_cur)
                rows.append(
                    {
                        "lake": lake,
                        "strategy": "adaptive_dorfler",
                        "spatial_order": order,
                        "level": n_pass + 1,
                        "num_nodes": int(p_cur.shape[0]),
                        "rmse": e_cur["rmse"],
                        "max_abs_error": e_cur["max_abs_error"],
                        "rel_l2_error": e_cur["rel_l2_error"],
                        "compute_time_s": round(float(r_lvl.compute_time), 6),
                    }
                )

            if lake == "Patzcuaro" and order == 4 and len(level_clouds) == 4:
                fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=220)
                for ax, pc, lvl_i in zip(axes, level_clouds, range(1, 5)):
                    inn = pc[:, 2] == 0
                    bnd = pc[:, 2] != 0
                    ax.scatter(
                        pc[inn, 0], pc[inn, 1], s=2.2, c="#1f77b4", alpha=0.7, edgecolors="none"
                    )
                    ax.scatter(pc[bnd, 0], pc[bnd, 1], s=4.0, c="#d62728", edgecolors="none")
                    ax.set_aspect("equal")
                    ax.set_title(f"Level {lvl_i} (N = {len(pc):,})", fontsize=10, fontweight="bold")
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.suptitle(
                    "Patzcuaro: Meshless h-Adaptivity (O(h^4) mGFD, Dorfler Marking)",
                    fontsize=12,
                    fontweight="bold",
                )
                plt.tight_layout()
                out_dir = os.path.join(showcase_root, slug)
                os.makedirs(out_dir, exist_ok=True)
                fig.savefig(os.path.join(out_dir, f"{slug}_h_adaptivity.png"), bbox_inches="tight")
                plt.close(fig)

        if verbose:
            logger.info(f"  h-Adaptivity study completed for {lake}")

    df = pd.DataFrame(rows)
    out = os.path.join(metrics_dir, "study_adaptivity.csv")
    df.to_csv(out, index=False)
    if verbose:
        logger.info(f"Saved Study 3 ({len(df)} rows) -> {out}")
    return df


def run_amg_scaling_study(verbose: bool = True) -> pd.DataFrame:
    """Benchmark spsolve, Krylov+ILU, and NativeAMG (CPU & CUDA) across Scales 1..5."""
    cfg, manifest = _load_cfg_and_manifest()
    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    lakes = cfg["amg_scale5_lakes"]
    problems = ["Poisson", "Poisson_Neumann", "Perturbation", "Heat", "Wave"]
    cuda_ok = _has_cuda()
    cfl_val = float(cfg.get("cfl", 0.5))
    tol_val = float(cfg.get("tol", 1e-9))
    rows: List[Dict[str, Any]] = []

    if verbose:
        logger.info(f"\n=== Study 4: Linear Solver & AMG Scaling (Scales 1..5, cuda={cuda_ok}) ===")

    for lake in lakes:
        avail_scales = sorted(manifest["lakes"][lake]["scales"].keys(), key=int)
        for scale in avail_scales:
            sc_info = manifest["lakes"][lake]["scales"][scale]
            p = load_cloud(os.path.join(_RESEARCH_DIR, sc_info["cloud_csv"]))

            for prob_name in problems:
                solver_specs = [
                    ("spsolve", None, "cpu"),
                    ("bicgstab" if prob_name == "Perturbation" else "cg", "ilu", "cpu"),
                    ("amg", "amg", "cpu"),
                ]
                if cuda_ok:
                    solver_specs.append(("amg", "amg", "cuda"))

                for order, nvec in ((2, 16), (4, 25)):
                    for lin_solver, precond, dev in solver_specs:
                        cloud = Cloud.from_array(p)
                        prob = build_problem(prob_name, cloud)
                        # Cap transient horizon on Scale 5 to keep multi-solver comparison crisp while measuring per-step scaling
                        t_span = prob.t_span
                        if prob.order > 0 and scale == "5" and t_span is not None:
                            t_span = (t_span[0], min(t_span[1], 0.1))

                        try:
                            solver = Solver(
                                prob.domain,
                                prob.pde,
                                device=dev,
                                nvec=nvec,
                                upwind=prob.upwind,
                                cfl=cfl_val,
                                implicit=True,
                                verbose=False,
                                spatial_order=order,
                                linear_solver=lin_solver,
                                preconditioner=precond,
                                tol=tol_val,
                            )
                            result = (
                                solver.solve(t_span=t_span) if prob.order > 0 else solver.solve()
                            )
                            T_arr = (
                                np.linspace(t_span[0], t_span[1], result.solution.shape[1])
                                if (prob.order > 0 and t_span is not None)
                                else None
                            )
                            u_ex = prob.exact_fn(p, T_arr)
                            errs = compute_error_metrics(p, result.neighbors, result.solution, u_ex)

                            rows.append(
                                {
                                    "lake": lake,
                                    "scale": int(scale),
                                    "num_nodes": int(p.shape[0]),
                                    "empirical_h": float(sc_info["empirical_h"]),
                                    "problem": prob_name,
                                    "spatial_order": order,
                                    "linear_solver": lin_solver,
                                    "preconditioner": precond or "none",
                                    "device": dev,
                                    "converged": bool(result.converged),
                                    "compute_time_s": round(float(result.compute_time), 6),
                                    "t_steps": (
                                        int(result.t_steps) if result.t_steps is not None else 1
                                    ),
                                    "iterations": (
                                        int(result.iterations)
                                        if result.iterations is not None
                                        else 0
                                    ),
                                    "rmse": errs["rmse"],
                                    "max_abs_error": errs["max_abs_error"],
                                    "status": "ok",
                                }
                            )
                        except Exception as exc:
                            logger.warning(
                                f"  Scaling warning {lake}/S{scale} {prob_name} o={order} {lin_solver}/{dev}: {exc}"
                            )
                            rows.append(
                                {
                                    "lake": lake,
                                    "scale": int(scale),
                                    "num_nodes": int(p.shape[0]),
                                    "empirical_h": float(sc_info["empirical_h"]),
                                    "problem": prob_name,
                                    "spatial_order": order,
                                    "linear_solver": lin_solver,
                                    "preconditioner": precond or "none",
                                    "device": dev,
                                    "converged": False,
                                    "compute_time_s": np.nan,
                                    "t_steps": 0,
                                    "iterations": 0,
                                    "rmse": np.nan,
                                    "max_abs_error": np.nan,
                                    "status": f"error: {exc}",
                                }
                            )
            if verbose:
                logger.info(f"  AMG scaling completed for {lake} Scale {scale} (N={p.shape[0]:,})")

    df = pd.DataFrame(rows)
    out = os.path.join(metrics_dir, "study_amg_scaling.csv")
    df.to_csv(out, index=False)
    if verbose:
        logger.info(f"Saved Study 4 ({len(df)} rows) -> {out}")
    return df


def run_all_studies(selected: Optional[List[str]] = None, verbose: bool = True) -> None:
    """Execute the three focused v0.13.2 scientific studies."""
    study_map = {
        "biharmonic": run_biharmonic_study,
        "adaptivity": run_adaptivity_study,
        "amg": run_amg_scaling_study,
    }
    to_run = selected or list(study_map.keys())
    for key in to_run:
        if key not in study_map:
            raise ValueError(f"Unknown study '{key}'. Choose from {list(study_map.keys())}.")
        study_map[key](verbose=verbose)


def main() -> None:
    """Parse CLI arguments and run selected focused scientific studies."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Run focused mGFD v0.13.2 scientific studies.")
    parser.add_argument(
        "--studies",
        nargs="*",
        default=None,
        choices=["biharmonic", "adaptivity", "amg"],
        help="Studies to execute (default: all three).",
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
    run_all_studies(selected=args.studies, verbose=True)
    if args.archive:
        from versioning import archive_metrics

        archive_metrics(tag=args.archive_tag)


if __name__ == "__main__":
    main()
