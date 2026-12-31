"""
codes.run_software_diagnostics - Targeted Round-2 Diagnostics for mGFD Software Paper

Overview:
    Collects the verification diagnostics requested by Round-2 pre-submission
    review and writes ``results/metrics/study_software_diagnostics.json``:
      1. Mixed-boundary O(h^4) fallback replacement diagnostics (Catemaco and
         Balkhash Scale 5) plus 20-lake worst-case and fallback censuses.
      2. Three-path RTX 4060 GPU comparison on Patzcuaro S5 O4:
         CUDA Graph replay (``graph``) vs identical RawKernels eager
         (``raw_eager``) vs eager CuPy (``cupy_eager``), including Heat startup
         vs main replay counts and Wave filter replay counts.
      3. Matched-tolerance Lake Ness S5 Wave O4 (t in [0, 1]) with true in-solve
         peak CuPy pool memory and full space-time fieldwise CPU LU vs CUDA diff.
      4. 25 short-horizon S5 O4 GPU checks recording both in-solve peak and
         post-solve CuPy pool memory, coarse AMG size, and reduced/orig residuals.
      5. Live Phase-1 Perturbation O4 paired check on Ness, Patzcuaro, and
         Titicaca Scale 5 (explaining reduced vs original residual denominators).
      6. Regular Patzcuaro (h=0.005) island component IDs, Biharmonic selective
         enlargement (default cap=3e4 vs cap=None), and centroid check.
      7. Reconciled manifest, conditional Perturbation matched stats, Biharmonic,
         and Listings 1-3 live checks.
"""

import gc
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import numba as nb
import numpy as np
import pandas as pd
import shapely
from scipy.sparse.linalg import splu

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
_METRICS_DIR = os.path.join(_RESEARCH_DIR, "results", "metrics")
if _CODES_DIR not in sys.path:
    sys.path.insert(0, _CODES_DIR)

from mGFD import Cloud, Dirichlet, Domain, PDE, Solver, compute_neighbors  # noqa: E402
from mGFD.cloud_generator import generate_cloud_regular  # noqa: E402
from mGFD.cloud_generator.geometry import create_closed_contour, make_valid_polygon  # noqa: E402
from mGFD.cloud_generator.io import load_regions  # noqa: E402
from mGFD.io import load_cloud  # noqa: E402
from mGFD.solvers import _krylov as krylov_mod, amg as amg_mod  # noqa: E402
from mGFD.spatial import (  # noqa: E402
    assembly as Assembly,
    compute_K_matvec,
    compute_sparse_matrix,
    ghost as Ghost,
    normals as Normals,
)
from mGFD.utils.core_utils import get_valid_triangulation  # noqa: E402
from metrics import compute_error_metrics  # noqa: E402
from problems import build_problem  # noqa: E402


def _mixed_poisson_o4_causal(lake: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Repeat exact-RHS fallback replacement diagnostic at spatial_order=4."""
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    cloud_csv = os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["5"]["cloud_csv"])
    p = load_cloud(cloud_csv)
    normals = Normals.estimate_cloud_normals(p)
    x, y, flag = p[:, 0], p[:, 1], p[:, 2]
    is_bnd = flag != 0
    y_med = float(np.median(y[is_bnd]))
    bc_types = np.zeros(len(p), dtype=np.int32)
    bc_types[is_bnd] = 1
    bc_types[is_bnd & (y < y_med)] = 2

    u_ex = 2.0 * np.exp(2.0 * x + y)
    f_src = 10.0 * np.exp(2.0 * x + y)
    g_n = (4.0 * normals[:, 0] + 2.0 * normals[:, 1]) * np.exp(2.0 * x + y)

    K, vec = Assembly.assemble_operator_matrix(p, L, 25, symmetric=False, spatial_order=4)
    K, c_neu, is_g = Ghost.apply_ghost_neumann(K, p, vec, L, bc_types, normals, spatial_order=4)
    is_neu = bc_types == 2
    is_fb = is_neu & (~is_g)
    row_nnz = np.diff(K.indptr)
    is_ray = is_fb & (row_nnz == 2)

    rhs_orig = np.zeros(len(p), dtype=np.float64)
    rhs_orig[bc_types == 0] = f_src[bc_types == 0]
    rhs_orig[bc_types == 1] = u_ex[bc_types == 1]
    rhs_orig[is_g] = f_src[is_g] - c_neu[is_g] * g_n[is_g]
    rhs_orig[is_fb] = g_n[is_fb]

    K_ex = K.dot(u_ex)
    lu = splu(K.tocsc())

    def _eval(rhs_v: np.ndarray) -> Dict[str, Any]:
        u = lu.solve(rhs_v)
        err = np.abs(u - u_ex)
        return {
            "rmse": float(np.sqrt(np.mean(err**2))),
            "neu_bnd_rmse": float(np.sqrt(np.mean(err[is_neu] ** 2))),
            "max_abs": float(np.max(err)),
            "worst_idx": int(np.argmax(err)),
        }

    rhs_no_fb = rhs_orig.copy()
    rhs_no_fb[is_fb] = K_ex[is_fb]
    rhs_no_ray = rhs_orig.copy()
    rhs_no_ray[is_ray] = K_ex[is_ray]

    return {
        "lake": lake,
        "num_nodes": int(len(p)),
        "n_neumann": int(np.sum(is_neu)),
        "n_ghost": int(np.sum(is_g)),
        "n_fallback": int(np.sum(is_fb)),
        "n_ray_2pt": int(np.sum(is_ray)),
        "original": _eval(rhs_orig),
        "exact_rhs_all_fallbacks": _eval(rhs_no_fb),
        "exact_rhs_rays_only": _eval(rhs_no_ray),
    }


def _mixed_o4_census(manifest: Dict[str, Any], df_master: pd.DataFrame) -> Dict[str, Any]:
    """Compute O4 mixed-boundary fallback counts and O2/O4 worst-case stats across 20 S5 lakes."""
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    fallback_rows = []
    for lake in sorted(manifest["lakes"].keys()):
        cloud_csv = os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["5"]["cloud_csv"])
        p = load_cloud(cloud_csv)
        normals = Normals.estimate_cloud_normals(p)
        is_bnd = p[:, 2] != 0
        y_med = float(np.median(p[is_bnd, 1]))
        bc_types = np.zeros(len(p), dtype=np.int32)
        bc_types[is_bnd] = 1
        bc_types[is_bnd & (p[:, 1] < y_med)] = 2
        K, vec = Assembly.assemble_operator_matrix(p, L, 25, symmetric=False, spatial_order=4)
        _, _, is_g = Ghost.apply_ghost_neumann(K, p, vec, L, bc_types, normals, spatial_order=4)
        is_neu = bc_types == 2
        fallback_rows.append(
            {
                "lake": lake,
                "n_neumann": int(np.sum(is_neu)),
                "n_fallback": int(np.sum(is_neu & (~is_g))),
            }
        )

    fam_stats: Dict[str, Any] = {}
    for fam in ("Poisson_Neumann", "Heat_Neumann", "Wave_Neumann"):
        sub = df_master[
            (df_master["problem"] == fam)
            & (df_master["scale"] == 5)
            & (df_master["linear_solver"] == "spsolve")
        ]
        piv = sub.pivot(index="lake", columns="spatial_order", values=["rmse", "max_abs_error"])
        o4_worse = piv[piv[("rmse", 4)] > piv[("rmse", 2)]].index.tolist()
        w_idx = piv[("rmse", 4)].idxmax()
        m_idx = piv[("max_abs_error", 4)].idxmax()
        fam_stats[fam] = {
            "o2_med_rmse": float(piv[("rmse", 2)].median()),
            "o4_med_rmse": float(piv[("rmse", 4)].median()),
            "o4_worst_lake": str(w_idx),
            "o4_worst_rmse": float(piv.loc[w_idx, ("rmse", 4)]),
            "o4_max_abs_lake": str(m_idx),
            "o4_max_abs_err": float(piv.loc[m_idx, ("max_abs_error", 4)]),
            "o4_worse_than_o2_count": int(len(o4_worse)),
            "o4_worse_than_o2_lakes": [str(x) for x in o4_worse],
        }
    return {"fallback_counts_s5_o4": fallback_rows, "families_s5": fam_stats}


def _gpu_graph_and_wave_checks(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Run 3-path GPU replay isolation, Ness Wave fieldwise parity, and in-solve VRAM checks."""
    import cupy as cp

    if not cp.cuda.is_available():
        return {"cuda_available": False}

    out: Dict[str, Any] = {
        "cuda_available": True,
        "numba_threads": int(nb.get_num_threads()),
        "warmup_runs": 1,
        "timed_repeats": 3,
    }
    patz_s5 = load_cloud(
        os.path.join(_RESEARCH_DIR, manifest["lakes"]["Patzcuaro"]["scales"]["5"]["cloud_csv"])
    )

    # 1. Three-path GPU execution comparison (Patzcuaro S5 O4, 1 warm-up + 3 synchronized repeats)
    graph_cases = [
        ("Poisson", None),
        ("Heat", (0.0, 0.1)),
        ("Wave", (0.0, 0.1)),
    ]
    orig_amg_init = amg_mod.NativeAMG.__init__
    orig_bicg_init = krylov_mod.CUDAKrylovWorkspace.__init__
    graph_results: Dict[str, Any] = {}

    for prob_name, t_cap in graph_cases:
        prob_res: Dict[str, Any] = {}
        ref_sol = None
        for mode in ("graph", "raw_eager", "cupy_eager"):
            times: List[float] = []
            last_info: Dict[str, Any] = {}
            max_diff_vs_graph = 0.0

            if mode == "raw_eager":
                def _amg_init_raw(self_a: Any, *args: Any, **kwargs: Any) -> None:
                    kwargs["gpu_vcycle_mode"] = "raw_eager"
                    orig_amg_init(self_a, *args, **kwargs)

                def _bicg_init_raw(self_k: Any, *args: Any, **kwargs: Any) -> None:
                    kwargs["use_cuda_graph"] = False
                    kwargs["raw_eager"] = True
                    orig_bicg_init(self_k, *args, **kwargs)

                amg_mod.NativeAMG.__init__ = _amg_init_raw  # type: ignore[method-assign]
                krylov_mod.CUDAKrylovWorkspace.__init__ = _bicg_init_raw  # type: ignore[method-assign]
            elif mode == "cupy_eager":
                def _amg_init_cupy(self_a: Any, *args: Any, **kwargs: Any) -> None:
                    kwargs["gpu_vcycle_mode"] = "cupy_eager"
                    orig_amg_init(self_a, *args, **kwargs)

                def _bicg_init_cupy(self_k: Any, *args: Any, **kwargs: Any) -> None:
                    kwargs["use_cuda_graph"] = False
                    kwargs["raw_eager"] = False
                    orig_bicg_init(self_k, *args, **kwargs)

                amg_mod.NativeAMG.__init__ = _amg_init_cupy  # type: ignore[method-assign]
                krylov_mod.CUDAKrylovWorkspace.__init__ = _bicg_init_cupy  # type: ignore[method-assign]

            try:
                for rep in range(4):  # rep 0 = warm-up
                    cloud = Cloud.from_array(patz_s5)
                    prob = build_problem(prob_name, cloud)
                    t_span = t_cap if prob.order > 0 else None
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.cuda.Stream.null.synchronize()
                    t0 = time.perf_counter()
                    solver = Solver(
                        prob.domain,
                        prob.pde,
                        device="cuda",
                        nvec=25,
                        upwind=prob.upwind,
                        cfl=0.5,
                        implicit=True,
                        verbose=False,
                        spatial_order=4,
                        linear_solver="amg",
                        amg_backend="native",
                        tol=1e-9,
                    )
                    res = solver.solve(t_span=t_span) if prob.order > 0 else solver.solve()
                    cp.cuda.Stream.null.synchronize()
                    elapsed = time.perf_counter() - t0
                    if rep >= 1:
                        times.append(elapsed)
                    if mode == "graph" and rep == 3:
                        ref_sol = np.asarray(res.solution, dtype=np.float64).copy()
                    elif ref_sol is not None and rep == 3:
                        max_diff_vs_graph = float(np.max(np.abs(np.asarray(res.solution) - ref_sol)))
                    T_arr = (
                        np.linspace(t_span[0], t_span[1], res.solution.shape[1])
                        if (prob.order > 0 and t_span is not None)
                        else None
                    )
                    u_ex = prob.exact_fn(patz_s5, T_arr)
                    errs = compute_error_metrics(patz_s5, res.neighbors, res.solution, u_ex)
                    st = res.solver_stats or {}
                    last_info = {
                        "rmse": errs["rmse"],
                        "residual": res.residual,
                        "reduced_residual": getattr(res, "reduced_residual", None),
                        "iterations": int(res.iterations or 0),
                        "filter_iterations": int(st.get("filter_iterations", 0)),
                        "cuda_graph_captured": bool(st.get("cuda_graph_captured", False)),
                        "cuda_graph_replays": int(st.get("cuda_graph_replays", 0)),
                        "startup_cuda_graph_replays": int(st.get("startup_cuda_graph_replays", 0)),
                        "filter_graph_replays": int(st.get("filter_cuda_graph_replays", 0)),
                        "max_coarse_size": st.get("max_coarse_size"),
                        "in_solve_peak_pool_mib": round(float(st.get("cuda_pool_peak_bytes", 0)) / (1024.0 * 1024.0), 2),
                        "max_diff_vs_graph": max_diff_vs_graph,
                    }
            finally:
                amg_mod.NativeAMG.__init__ = orig_amg_init  # type: ignore[method-assign]
                krylov_mod.CUDAKrylovWorkspace.__init__ = orig_bicg_init  # type: ignore[method-assign]

            prob_res[mode] = {
                "mean_s": float(np.mean(times)),
                "std_s": float(np.std(times)),
                "times_s": times,
                **last_info,
            }
        prob_res["speedup_graph_vs_raw_eager"] = prob_res["raw_eager"]["mean_s"] / prob_res["graph"]["mean_s"]
        prob_res["speedup_graph_vs_cupy_eager"] = prob_res["cupy_eager"]["mean_s"] / prob_res["graph"]["mean_s"]
        graph_results[prob_name] = prob_res
        print(
            f"  3-Path {prob_name:<8}: graph={prob_res['graph']['mean_s']:.3f}s "
            f"(main={prob_res['graph']['cuda_graph_replays']}, start={prob_res['graph']['startup_cuda_graph_replays']}, filt={prob_res['graph']['filter_graph_replays']}) | "
            f"raw_eager={prob_res['raw_eager']['mean_s']:.3f}s ({prob_res['speedup_graph_vs_raw_eager']:.2f}x, diff={prob_res['raw_eager']['max_diff_vs_graph']:.2e}) | "
            f"cupy_eager={prob_res['cupy_eager']['mean_s']:.3f}s ({prob_res['speedup_graph_vs_cupy_eager']:.2f}x)"
        )
    out["gpu_three_path_patzcuaro_s5_o4"] = graph_results

    # 2. Wave matched-tolerance check on Ness S5 (full horizon t in [0, 1.0]) + fieldwise parity
    ness_s5 = load_cloud(
        os.path.join(_RESEARCH_DIR, manifest["lakes"]["Ness"]["scales"]["5"]["cloud_csv"])
    )
    wave_tol_rows = []
    cpu_lu_sol = None
    for label, dev, lsolver, tol_v in (
        ("cpu_lu_tol1e-9", "cpu", "spsolve", 1e-9),
        ("cuda_amg_tol1e-9", "cuda", "amg", 1e-9),
        ("cuda_amg_tol1e-10", "cuda", "amg", 1e-10),
        ("cuda_amg_tol1e-11", "cuda", "amg", 1e-11),
    ):
        cloud = Cloud.from_array(ness_s5)
        prob = build_problem("Wave", cloud)
        if dev == "cuda":
            cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        solver = Solver(
            prob.domain,
            prob.pde,
            device=dev,
            nvec=25,
            upwind=False,
            cfl=0.5,
            implicit=True,
            verbose=False,
            spatial_order=4,
            linear_solver=lsolver,
            amg_backend="native",
            tol=tol_v,
        )
        res = solver.solve(t_span=(0.0, 1.0))
        if dev == "cuda":
            cp.cuda.Stream.null.synchronize()
        elapsed = time.perf_counter() - t0
        sol_arr = np.asarray(res.solution, dtype=np.float64)
        T_arr = np.linspace(0.0, 1.0, sol_arr.shape[1])
        u_ex = prob.exact_fn(ness_s5, T_arr)
        errs = compute_error_metrics(ness_s5, res.neighbors, sol_arr, u_ex)
        st = res.solver_stats or {}
        if label == "cpu_lu_tol1e-9":
            cpu_lu_sol = sol_arr.copy()
        diff_all_max = diff_all_rel = diff_fin_max = None
        if cpu_lu_sol is not None and label != "cpu_lu_tol1e-9":
            d_all = sol_arr - cpu_lu_sol
            diff_all_max = float(np.max(np.abs(d_all)))
            diff_all_rel = float(np.linalg.norm(d_all) / max(float(np.linalg.norm(cpu_lu_sol)), 1e-30))
            diff_fin_max = float(np.max(np.abs(d_all[:, -1])))
        row = {
            "label": label,
            "device": dev,
            "solver": lsolver,
            "tol": tol_v,
            "time_s": elapsed,
            "t_steps": int(res.t_steps or 0),
            "sol_history_mib": round(float(sol_arr.nbytes) / (1024.0 * 1024.0), 2),
            "in_solve_peak_pool_mib": round(float(st.get("cuda_pool_peak_bytes", 0)) / (1024.0 * 1024.0), 2) if dev == "cuda" else None,
            "in_solve_used_pool_mib": round(float(st.get("cuda_pool_used_bytes", 0)) / (1024.0 * 1024.0), 2) if dev == "cuda" else None,
            "iterations": int(res.iterations or 0),
            "filter_iterations": int(st.get("filter_iterations", 0)),
            "rmse_mean_time": errs["rmse"],
            "final_rmse": errs["final_rmse"],
            "max_abs_diff_vs_cpu_lu": diff_all_max,
            "rel_l2_diff_vs_cpu_lu": diff_all_rel,
            "final_max_abs_diff_vs_cpu_lu": diff_fin_max,
            "residual": res.residual,
            "reduced_residual": getattr(res, "reduced_residual", None),
            "converged": bool(res.converged),
        }
        wave_tol_rows.append(row)
        print(
            f"  Ness S5 Wave {label:<18}: t={elapsed:6.2f}s rmse={errs['rmse']:.3e} "
            f"pool_peak={row['in_solve_peak_pool_mib']}MiB diff_lu={diff_all_max}"
        )
        del solver, res, sol_arr
        gc.collect()
        if dev == "cuda":
            cp.get_default_memory_pool().free_all_blocks()
    out["wave_matched_tol_ness_s5_o4"] = wave_tol_rows

    # 3. Max coarse size & in-solve vs post-solve CuPy pool bytes (25 S5 O4 runs)
    vram_rows = []
    pool = cp.get_default_memory_pool()
    for lake in ("Zirahuen", "Patzcuaro", "Huron", "Titicaca", "Ness"):
        p_lk = load_cloud(
            os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["5"]["cloud_csv"])
        )
        for prob_name in ("Poisson", "Poisson_Neumann", "Heat", "Wave", "Perturbation"):
            pool.free_all_blocks()
            cloud = Cloud.from_array(p_lk)
            prob = build_problem(prob_name, cloud)
            t_span = (0.0, 0.1) if prob.order > 0 else None
            solver = Solver(
                prob.domain,
                prob.pde,
                device="cuda",
                nvec=25,
                upwind=prob.upwind,
                cfl=0.5,
                implicit=True,
                verbose=False,
                spatial_order=4,
                linear_solver="amg",
                amg_backend="native",
                tol=1e-9,
            )
            res = solver.solve(t_span=t_span) if prob.order > 0 else solver.solve()
            cp.cuda.Stream.null.synchronize()
            st = res.solver_stats or {}
            post_mib = float(pool.total_bytes()) / (1024.0 * 1024.0)
            in_peak_mib = float(st.get("cuda_pool_peak_bytes", 0)) / (1024.0 * 1024.0)
            vram_rows.append(
                {
                    "lake": lake,
                    "problem": prob_name,
                    "num_nodes": int(len(p_lk)),
                    "max_coarse_size": st.get("max_coarse_size"),
                    "in_solve_peak_pool_mib": round(in_peak_mib, 2),
                    "post_solve_pool_mib": round(post_mib, 2),
                    "converged": bool(res.converged),
                    "graph_captured": bool(st.get("cuda_graph_captured", False)),
                    "orig_residual": res.residual,
                    "reduced_residual": getattr(res, "reduced_residual", None),
                }
            )
            pool.free_all_blocks()
    out["cuda_coarse_and_vram_s5_o4"] = vram_rows

    # 4. Live Phase-1 Perturbation O4 paired check (Ness, Patzcuaro, Titicaca S5)
    pert_live = []
    for lake in ("Ness", "Patzcuaro", "Titicaca"):
        p_lk = load_cloud(
            os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["5"]["cloud_csv"])
        )
        for dev, lsol in (("cpu", "spsolve"), ("cpu", "amg"), ("cuda", "amg")):
            cloud = Cloud.from_array(p_lk)
            prob = build_problem("Perturbation", cloud)
            if dev == "cuda":
                cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            res = Solver(
                prob.domain,
                prob.pde,
                device=dev,
                nvec=25,
                upwind=True,
                implicit=True,
                verbose=False,
                spatial_order=4,
                linear_solver=lsol,
                amg_backend="native",
                tol=1e-9,
            ).solve()
            if dev == "cuda":
                cp.cuda.Stream.null.synchronize()
            dt = time.perf_counter() - t0
            errs = compute_error_metrics(p_lk, res.neighbors, res.solution, prob.exact_fn(p_lk, None))
            pert_live.append(
                {
                    "lake": lake,
                    "device": dev,
                    "solver": lsol,
                    "converged": bool(res.converged),
                    "iterations": int(res.iterations or 0),
                    "time_s": round(dt, 4),
                    "rmse": errs["rmse"],
                    "orig_residual": res.residual,
                    "reduced_residual": getattr(res, "reduced_residual", None),
                }
            )
            print(
                f"  Perturb live {lake:<10} {dev:<4}/{lsol:<7}: ok={res.converged} "
                f"it={res.iterations} t={dt:.3f}s rmse={errs['rmse']:.3e} "
                f"orig_res={res.residual:.3e} red_res={res.reduced_residual:.3e}"
            )
    out["perturbation_o4_s5_live_check"] = pert_live
    return out


def _patzcuaro_regular_postfix_check() -> Dict[str, Any]:
    """Verify regular Patzcuaro (h=0.005) component IDs, Biharmonic cap, and centroids."""
    csv_in = os.path.join(_RESEARCH_DIR, "data", "Patzcuaro", "Patzcuaro_contours.csv")
    with tempfile.TemporaryDirectory() as tmp:
        csv_out = os.path.join(tmp, "Patzcuaro_reg_005.csv")
        res = generate_cloud_regular(csv_in, csv_out, cloud_size=0.005, inside_regions=False, save=False)
        assert res["success"]
        cloud = Cloud.from_file(csv_out)
        p = cloud.p
        n_f1 = int(np.sum(p[:, 2] == 1.0))
        n_f2 = int(np.sum(p[:, 2] == 2.0))
        comps_f2 = (
            sorted(int(x) for x in np.unique(cloud.boundary_components[p[:, 2] == 2.0]))
            if cloud.boundary_components is not None
            else []
        )

        # Direct 14-term Biharmonic assembly: unguarded vs default selective enlargement (3e4)
        L14 = np.zeros(14, dtype=np.float64)
        L14[9], L14[11], L14[13] = 24.0, 8.0, 24.0
        vec4 = compute_neighbors(p, 25, min_neighbors=20)
        inner = p[:, 2] == 0.0
        u_sin = np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1])
        b_ex = 4.0 * (np.pi**4) * u_sin[inner]
        bih_caps: Dict[str, Any] = {}
        for cname, cap in (("none", None), ("cap_3e4", 3e4), ("cap_3e3", 3e3)):
            d_c: Dict[str, Any] = {}
            d_mv: Dict[str, Any] = {}
            K_c = compute_sparse_matrix(p, vec4, L14, spatial_order=4, diagnostics=d_c, max_scaled_weight=cap)
            mv_c = compute_K_matvec(p, vec4, L14, spatial_order=4, diagnostics=d_mv, max_scaled_weight=cap)
            b_num = (K_c @ u_sin)[inner]
            b_mv = mv_c(u_sin)[inner]
            rel_sin = float(np.linalg.norm(b_num - b_ex) / np.linalg.norm(b_ex))
            rel_mv = float(np.linalg.norm(b_mv - b_ex) / np.linalg.norm(b_ex))
            max_csr_mv_diff = float(np.max(np.abs(b_num - b_mv)))
            bih_caps[cname] = {
                "rel_l2_sin": rel_sin,
                "rel_l2_matvec_sin": rel_mv,
                "max_abs_csr_vs_matvec": max_csr_mv_diff,
                "min_inner_nnz": int(np.min(np.diff(K_c.indptr)[inner])),
                "diag": d_c,
                "matvec_weight_expanded_nodes": int(d_mv.get("weight_expanded_nodes", 0)),
            }

        # Interior Lebesgue / diagonal-sign exceedance census on regular Patzcuaro O4 Laplacian
        L_lap = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
        K_lap = compute_sparse_matrix(p, vec4, L_lap, spatial_order=4).tocsr()
        inner_idx = np.where(inner)[0]
        lap_ratios = []
        lap_nonneg_diag = 0
        for ii in inner_idx:
            s0, s1 = K_lap.indptr[ii], K_lap.indptr[ii + 1]
            row_cols = K_lap.indices[s0:s1]
            row_vals = K_lap.data[s0:s1]
            dm = row_cols == ii
            dv = float(np.sum(row_vals[dm]))
            off = float(np.sum(np.abs(row_vals[~dm])))
            if dv >= 0.0:
                lap_nonneg_diag += 1
            lap_ratios.append(off / max(abs(dv), 1e-30))
        lap_ratios_arr = np.asarray(lap_ratios, dtype=np.float64)
        lap_gt_6 = int(np.sum(lap_ratios_arr > 6.0))
        lap_max_ratio = float(np.max(lap_ratios_arr))

        # Mixed ghost-Neumann interior Lebesgue census (south half Neumann)
        is_bnd = p[:, 2] != 0.0
        y_med = float(np.median(p[is_bnd, 1]))
        bc_types = np.zeros(len(p), dtype=np.int32)
        bc_types[is_bnd] = 1
        bc_types[is_bnd & (p[:, 1] < y_med)] = 2
        nrm = Normals.estimate_cloud_normals(p, boundary_components=cloud.boundary_components)
        K_mix_base, vec_mix = Assembly.assemble_operator_matrix(
            p, L_lap, 25, symmetric=False, spatial_order=4
        )
        K_mix_g, _, is_g = Ghost.apply_ghost_neumann(
            K_mix_base, p, vec_mix, L_lap, bc_types, nrm, spatial_order=4
        )
        is_neu = bc_types == 2
        is_fb = is_neu & (~is_g)
        touch_neu_nofb = 0
        gt_1p5_le_2p5 = 0
        gt_2p5 = 0
        for ii in inner_idx:
            nbs = vec_mix[ii]
            nbs = nbs[nbs >= 0]
            if np.any(is_neu[nbs]) and (not np.any(is_fb[nbs])):
                touch_neu_nofb += 1
                s0, s1 = K_mix_g.indptr[ii], K_mix_g.indptr[ii + 1]
                rc = K_mix_g.indices[s0:s1]
                rv = K_mix_g.data[s0:s1]
                dv = float(np.sum(rv[rc == ii]))
                off = float(np.sum(np.abs(rv[rc != ii])))
                lr = off / max(abs(dv), 1e-30)
                if lr > 2.5:
                    gt_2p5 += 1
                elif lr > 1.5:
                    gt_1p5_le_2p5 += 1

        regions = load_regions(csv_in)
        domain_poly = make_valid_polygon(create_closed_contour(regions[0]))
        for hr in regions[1:]:
            domain_poly = domain_poly.difference(make_valid_polygon(create_closed_contour(hr)))
        domain_poly = domain_poly.buffer(0)
        tris = get_valid_triangulation(p)
        assert tris is not None
        centroids = p[tris, :2].mean(axis=1)
        out_cnt = int(np.sum(~shapely.contains_xy(domain_poly, centroids[:, 0], centroids[:, 1])))

        return {
            "num_nodes": int(len(p)),
            "n_flag1_outer": n_f1,
            "n_flag2_hole": n_f2,
            "hole_component_ids": comps_f2,
            "biharmonic_caps": bih_caps,
            "lebesgue_census": {
                "dirichlet_o4_laplace": {
                    "n_interior": int(len(inner_idx)),
                    "n_ratio_gt_6": lap_gt_6,
                    "max_ratio": lap_max_ratio,
                    "n_nonneg_diag": int(lap_nonneg_diag),
                },
                "mixed_ghost_neumann_o4": {
                    "n_neumann": int(np.sum(is_neu)),
                    "n_flux_fallbacks": int(np.sum(is_fb)),
                    "n_interior_touching_neumann_no_fallback": int(touch_neu_nofb),
                    "n_ratio_gt_1p5_le_2p5": int(gt_1p5_le_2p5),
                    "n_ratio_gt_2p5": int(gt_2p5),
                },
            },
            "n_triangles": int(len(tris)),
            "n_centroids_outside_basin": out_cnt,
        }


def _reconciled_summaries(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute manifest medians, conditional Table 5/6 stats, Biharmonic, and Listings 1-3."""
    df_m = pd.read_csv(os.path.join(_METRICS_DIR, "benchmark_results.csv"))
    df_sc = pd.read_csv(os.path.join(_METRICS_DIR, "study_amg_scaling.csv"))
    df_bih = pd.read_csv(os.path.join(_METRICS_DIR, "study_biharmonic.csv"))

    sc_meds = {
        sc: float(np.median([manifest["lakes"][lk]["scales"][sc]["total_nodes"] for lk in manifest["lakes"]]))
        for sc in ("1", "2", "3", "4", "5")
    }

    # Conditional matched-lake Perturbation S5 O4 (Table 5)
    p5_o4 = df_m[(df_m["problem"] == "Perturbation") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 4)]
    s_lu = p5_o4[(p5_o4["linear_solver"] == "spsolve") & (p5_o4["converged"] == True)].set_index("lake")
    pert_t5: Dict[str, Any] = {}
    for dev in ("cpu", "cuda"):
        sub_a = p5_o4[(p5_o4["linear_solver"] == "amg") & (p5_o4["device"] == dev)]
        ok_a = sub_a[sub_a["converged"] == True].set_index("lake")
        fail_a = sub_a[sub_a["converged"] == False].set_index("lake")
        common = s_lu.index.intersection(ok_a.index)
        lu_m = float(s_lu.loc[common, "compute_time_s"].median())
        amg_m = float(ok_a.loc[common, "compute_time_s"].median())
        paired = s_lu.loc[common, "compute_time_s"] / ok_a.loc[common, "compute_time_s"]
        pert_t5[dev] = {
            "converged": int(len(ok_a)),
            "total": int(len(sub_a)),
            "matched_lu_median_s": lu_m,
            "matched_amg_median_s": amg_m,
            "ratio_of_medians": lu_m / amg_m,
            "paired_speedup_median": float(paired.median()),
            "matched_rmse_median": float(ok_a.loc[common, "rmse"].median()),
            "failed_lakes": sorted(str(x) for x in fail_a.index.tolist()),
            "failed_times_s": [float(x) for x in fail_a.sort_index()["compute_time_s"].tolist()],
        }

    # Wave S5 ratio of medians & paired + median RMSE ratio
    w_lu = df_m[(df_m["problem"] == "Wave") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 4) & (df_m["linear_solver"] == "spsolve")].set_index("lake")
    w_cu = df_m[(df_m["problem"] == "Wave") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 4) & (df_m["device"] == "cuda")].set_index("lake")
    paired_w = (w_lu["compute_time_s"] / w_cu["compute_time_s"]).dropna()

    # Biharmonic coupled ratio of medians (S1 vs S5? O2 vs O4 at S5)
    b_coup = df_bih[df_bih["mode"] == "coupled_bvp"]
    bc_o2_s5 = float(b_coup[(b_coup["spatial_order"] == 2) & (b_coup["scale"] == 5)]["rmse"].median())
    bc_o4_s5 = float(b_coup[(b_coup["spatial_order"] == 4) & (b_coup["scale"] == 5)]["rmse"].median())

    # Listings 1-3 live checks (use fresh unit-square clouds per configuration!)
    u_sin = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_sin = lambda x, y: -2.0 * (np.pi**2) * u_sin(x, y)
    l1_o2_n15 = Solver(Domain(Cloud.unit_square(n=31), Dirichlet(0.0)), PDE.poisson(source=f_sin), spatial_order=2, nvec=15, verbose=False).solve().error(u_sin)["rmse"]
    l1_o2_n16 = Solver(Domain(Cloud.unit_square(n=31), Dirichlet(0.0)), PDE.poisson(source=f_sin), spatial_order=2, nvec=16, verbose=False).solve().error(u_sin)["rmse"]
    l1_o4_n25 = Solver(Domain(Cloud.unit_square(n=31), Dirichlet(0.0)), PDE.poisson(source=f_sin), spatial_order=4, nvec=25, verbose=False).solve().error(u_sin)["rmse"]

    # Cache invalidation probe on one reused Cloud across nvec = 15, 16, 25, 40
    sq_reuse = Cloud.unit_square(n=31)
    dom_reuse = Domain(sq_reuse, Dirichlet(0.0))
    reuse_widths = [
        int(Solver(dom_reuse, PDE.poisson(source=f_sin), spatial_order=ord_v, nvec=nv_v, verbose=False).solve().neighbors.shape[1])
        for ord_v, nv_v in ((2, 15), (2, 16), (4, 25), (4, 40))
    ]

    # Ness Scale 1 Dirichlet & Mixed Poisson canonicalized CSR reduction check
    ness_s1_path = os.path.join(_RESEARCH_DIR, manifest["lakes"]["Ness"]["scales"]["1"]["cloud_csv"])
    u_exp = lambda x, y: 2.0 * np.exp(2.0 * x + y)
    f_exp = lambda x, y: 10.0 * np.exp(2.0 * x + y)
    p_n1 = Cloud.from_file(ness_s1_path)
    ness_dir_amg = Solver(Domain(Cloud.from_array(p_n1.p.copy()), Dirichlet(u_exp)), PDE.poisson(source=f_exp), spatial_order=4, linear_solver="amg", amg_backend="native", device="cpu", tol=1e-9, verbose=False).solve()
    ness_dir_lu = Solver(Domain(Cloud.from_array(p_n1.p.copy()), Dirichlet(u_exp)), PDE.poisson(source=f_exp), spatial_order=4, linear_solver="spsolve", device="cpu", verbose=False).solve()
    prob_nm = build_problem("Poisson_Neumann", Cloud.from_array(p_n1.p.copy()))
    ness_mix_amg = Solver(prob_nm.domain, prob_nm.pde, spatial_order=4, linear_solver="amg", amg_backend="native", device="cpu", tol=1e-9, verbose=False).solve()

    patz_s2_path = os.path.join(_RESEARCH_DIR, manifest["lakes"]["Patzcuaro"]["scales"]["2"]["cloud_csv"])
    p_s2 = Cloud.from_file(patz_s2_path)
    l2_1e9 = Solver(Domain(p_s2, Dirichlet(u_exp)), PDE.poisson(source=f_exp), spatial_order=4, linear_solver="amg", amg_backend="native", device="cpu", tol=1e-9, verbose=False).solve()
    l2_1e10 = Solver(Domain(p_s2, Dirichlet(u_exp)), PDE.poisson(source=f_exp), spatial_order=4, linear_solver="amg", amg_backend="native", device="cpu", tol=1e-10, verbose=False).solve()

    L14 = np.zeros(14, dtype=np.float64)
    L14[9], L14[11], L14[13] = 24.0, 8.0, 24.0
    vec4 = compute_neighbors(p_s2.p, 25, min_neighbors=20)
    d3: Dict[str, Any] = {}
    K_bih = compute_sparse_matrix(p_s2.p, vec4, L14, spatial_order=4, diagnostics=d3)
    inner = p_s2.p[:, 2] == 0.0
    u_b = u_sin(p_s2.p[:, 0], p_s2.p[:, 1])
    b_ex = 4.0 * (np.pi**4) * u_b[inner]
    l3_rel = float(np.linalg.norm((K_bih @ u_b)[inner] - b_ex) / np.linalg.norm(b_ex))

    # Scaling non-converged count
    sc_nonconv_cnt = int((df_sc["converged"] == False).sum())

    return {
        "manifest_scale_node_medians": sc_meds,
        "perturbation_table5_matched_s5_o4": pert_t5,
        "scaling_non_converged_count": sc_nonconv_cnt,
        "wave_s5_o4_ratio_of_medians": float(w_lu["compute_time_s"].median() / w_cu["compute_time_s"].median()),
        "wave_s5_o4_paired_ratio_median": float(paired_w.median()),
        "wave_s5_o4_paired_ratio_iqr": [float(paired_w.quantile(0.25)), float(paired_w.quantile(0.75))],
        "wave_s5_o4_rmse_ratio_med": float(w_cu["rmse"].median() / w_lu["rmse"].median()),
        "biharmonic_coupled_s5_o2_over_o4_ratio": float(bc_o2_s5 / bc_o4_s5),
        "listing1": {
            "o2_nvec15_rmse": float(l1_o2_n15),
            "o2_nvec16_rmse": float(l1_o2_n16),
            "o4_nvec25_rmse": float(l1_o4_n25),
            "ratio_o2_n15_over_o4": float(l1_o2_n15 / l1_o4_n25),
            "ratio_o2_n16_over_o4": float(l1_o2_n16 / l1_o4_n25),
            "reused_cloud_widths": reuse_widths,
        },
        "ness_s1_csr_reduction": {
            "num_nodes": int(len(p_n1.p)),
            "n_interior": int(np.sum(p_n1.p[:, 2] == 0.0)),
            "n_active_dirichlet": int(np.sum(p_n1.p[:, 2] == 0.0)),
            "n_active_mixed": int(np.sum(prob_nm.domain.classify_boundary_nodes()[0] != 1)),
            "dirichlet_amg": {"iters": int(ness_dir_amg.iterations or 0), "orig_res": ness_dir_amg.residual, "red_res": ness_dir_amg.reduced_residual},
            "dirichlet_lu": {"orig_res": ness_dir_lu.residual, "red_res": ness_dir_lu.reduced_residual},
            "mixed_amg": {"iters": int(ness_mix_amg.iterations or 0), "orig_res": ness_mix_amg.residual, "red_res": ness_mix_amg.reduced_residual},
        },
        "listing2_patzcuaro_s2": {
            "num_nodes": int(len(p_s2.p)),
            "tol_1e-9": {"iters": int(l2_1e9.iterations or 0), "rmse": float(l2_1e9.error(u_exp)["rmse"]), "rel_l2": float(l2_1e9.error(u_exp)["rel_l2"]), "orig_res": l2_1e9.residual, "red_res": l2_1e9.reduced_residual},
            "tol_1e-10": {"iters": int(l2_1e10.iterations or 0), "rmse": float(l2_1e10.error(u_exp)["rmse"]), "rel_l2": float(l2_1e10.error(u_exp)["rel_l2"]), "orig_res": l2_1e10.residual, "red_res": l2_1e10.reduced_residual},
        },
        "listing3_patzcuaro_s2_bih": {"rel_l2": l3_rel, "diag": d3},
    }


def main() -> None:
    with open(os.path.join(_RESEARCH_DIR, "data", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    df_master = pd.read_csv(os.path.join(_METRICS_DIR, "benchmark_results.csv"))

    print("[1/4] Mixed-boundary O4 fallback diagnostics...")
    cat_o4 = _mixed_poisson_o4_causal("Catemaco", manifest)
    bal_o4 = _mixed_poisson_o4_causal("Balkhash", manifest)
    census_o4 = _mixed_o4_census(manifest, df_master)

    print("[2/4] RTX 4060 three-path GPU, Ness Wave fieldwise parity, VRAM, and Perturbation live checks...")
    gpu_checks = _gpu_graph_and_wave_checks(manifest)

    print("[3/4] Regular Patzcuaro (h=0.005) post-fix check...")
    patz_reg = _patzcuaro_regular_postfix_check()
    print(
        f"  Patzcuaro reg: N={patz_reg['num_nodes']} ids={patz_reg['hole_component_ids']} "
        f"bih_none={patz_reg['biharmonic_caps']['none']['rel_l2_sin']:.4f} "
        f"bih_3e4={patz_reg['biharmonic_caps']['cap_3e4']['rel_l2_sin']:.4f} "
        f"out_centroids={patz_reg['n_centroids_outside_basin']}"
    )

    print("[4/4] Reconciled summaries and Listings 1-3...")
    summaries = _reconciled_summaries(manifest)

    out = {
        "mixed_o4_catemaco_causal": cat_o4,
        "mixed_o4_balkhash_causal": bal_o4,
        "mixed_o4_census": census_o4,
        "gpu_checks": gpu_checks,
        "patzcuaro_regular_postfix": patz_reg,
        "reconciled_summaries": summaries,
    }
    out_path = os.path.join(_METRICS_DIR, "study_software_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Round-2 software diagnostics -> {out_path}")


if __name__ == "__main__":
    main()
