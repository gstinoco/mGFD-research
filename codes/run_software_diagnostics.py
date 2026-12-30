"""
codes.run_software_diagnostics - Targeted Diagnostics for mGFD Software Paper

Overview:
    Collects the verification diagnostics requested by the pre-submission review
    and writes ``results/metrics/study_software_diagnostics.json``:
      1. Mixed-boundary O(h^4) fallback replacement diagnostics (Catemaco and
         Balkhash Scale 5) plus 20-lake worst-case and fallback censuses.
      2. Controlled RTX 4060 GPU checks: CUDA Graph ON vs OFF (Poisson, Heat,
         Wave), wave matched-tolerance checks (1e-9, 1e-10, 1e-11), coarsest
         AMG sizes, and peak CuPy pool allocations.
      3. Regular Patzcuaro (h=0.005) hole-flag reload, Biharmonic 14-term star
         expansion, and polygon-centroid triangulation check.
      4. Reconciled manifest/Table 5/Table 6/Biharmonic/Listing 1-3 summaries.
"""

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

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
from mGFD.spatial import compute_sparse_matrix, ghost as Ghost, normals as Normals  # noqa: E402
from mGFD.spatial import assembly as Assembly  # noqa: E402
from mGFD.solvers import amg as amg_mod, _krylov as krylov_mod  # noqa: E402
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
    """Run controlled CUDA Graph ON/OFF, wave tolerance, and peak VRAM checks on RTX 4060."""
    import cupy as cp

    if not cp.cuda.is_available():
        return {"cuda_available": False}

    out: Dict[str, Any] = {"cuda_available": True}
    patz_s5 = load_cloud(
        os.path.join(_RESEARCH_DIR, manifest["lakes"]["Patzcuaro"]["scales"]["5"]["cloud_csv"])
    )

    # 1. CUDA Graph ON vs OFF (Patzcuaro S5 O4, 1 warm-up + 3 timed repeats)
    graph_cases = [
        ("Poisson", None),
        ("Heat", (0.0, 0.1)),
        ("Wave", (0.0, 0.1)),
    ]
    orig_amg_vcycle = amg_mod.NativeAMG._vcycle_gpu
    orig_bicg_solve = krylov_mod.CUDAKrylovWorkspace.solve_bicgstab
    graph_results: Dict[str, Any] = {}

    for prob_name, t_cap in graph_cases:
        prob_res: Dict[str, Any] = {}
        for mode in ("on", "off"):
            times: List[float] = []
            last_info: Dict[str, Any] = {}
            if mode == "off":
                def _eager_vcycle(self_a: Any, lvl: int, b: Any) -> Any:
                    return self_a._vcycle_gpu_eager(lvl, b)

                amg_mod.NativeAMG._vcycle_gpu = _eager_vcycle  # type: ignore[method-assign]
                saved_bicg_init = krylov_mod.CUDAKrylovWorkspace.__init__

                def _nog_bicg_init(self_k: Any, *args: Any, **kwargs: Any) -> None:
                    saved_bicg_init(self_k, *args, **kwargs)
                    self_k._bicg_graph = None
                    self_k.cuda_graph_captured = False

                krylov_mod.CUDAKrylovWorkspace.__init__ = _nog_bicg_init  # type: ignore[method-assign]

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
                    T_arr = (
                        np.linspace(t_span[0], t_span[1], res.solution.shape[1])
                        if (prob.order > 0 and t_span is not None)
                        else None
                    )
                    u_ex = prob.exact_fn(patz_s5, T_arr)
                    errs = compute_error_metrics(patz_s5, res.neighbors, res.solution, u_ex)
                    last_info = {
                        "rmse": errs["rmse"],
                        "residual": res.residual,
                        "iterations": int(res.iterations or 0),
                        "filter_iterations": int((res.solver_stats or {}).get("filter_iterations", 0)),
                        "cuda_graph_captured": bool((res.solver_stats or {}).get("cuda_graph_captured", False)),
                        "cuda_graph_replays": int((res.solver_stats or {}).get("cuda_graph_replays", 0)),
                        "filter_graph_replays": int((res.solver_stats or {}).get("filter_cuda_graph_replays", 0)),
                        "max_coarse_size": (res.solver_stats or {}).get("max_coarse_size"),
                    }
            finally:
                if mode == "off":
                    amg_mod.NativeAMG._vcycle_gpu = orig_amg_vcycle  # type: ignore[method-assign]
                    krylov_mod.CUDAKrylovWorkspace.__init__ = saved_bicg_init  # type: ignore[method-assign]
                    krylov_mod.CUDAKrylovWorkspace.solve_bicgstab = orig_bicg_solve  # type: ignore[method-assign]

            prob_res[mode] = {
                "mean_s": float(np.mean(times)),
                "std_s": float(np.std(times)),
                "times_s": times,
                **last_info,
            }
        prob_res["speedup_on_vs_off"] = prob_res["off"]["mean_s"] / prob_res["on"]["mean_s"]
        graph_results[prob_name] = prob_res
        print(
            f"  Graph {prob_name:<8}: ON={prob_res['on']['mean_s']:.3f}+/-{prob_res['on']['std_s']:.3f}s "
            f"(replays={prob_res['on']['cuda_graph_replays']}, filt={prob_res['on']['filter_graph_replays']}) | "
            f"OFF={prob_res['off']['mean_s']:.3f}+/-{prob_res['off']['std_s']:.3f}s | "
            f"ratio={prob_res['speedup_on_vs_off']:.2f}x"
        )
    out["cuda_graph_on_vs_off_patzcuaro_s5_o4"] = graph_results

    # 2. Wave matched-tolerance check on Ness S5 (full horizon t in [0, 1.0])
    ness_s5 = load_cloud(
        os.path.join(_RESEARCH_DIR, manifest["lakes"]["Ness"]["scales"]["5"]["cloud_csv"])
    )
    wave_tol_rows = []
    for label, dev, lsolver, tol_v in (
        ("cpu_lu_tol1e-9", "cpu", "spsolve", 1e-9),
        ("cpu_amg_tol1e-9", "cpu", "amg", 1e-9),
        ("cpu_amg_tol1e-10", "cpu", "amg", 1e-10),
        ("cuda_amg_tol1e-9", "cuda", "amg", 1e-9),
        ("cuda_amg_tol1e-10", "cuda", "amg", 1e-10),
        ("cuda_amg_tol1e-11", "cuda", "amg", 1e-11),
    ):
        cloud = Cloud.from_array(ness_s5)
        prob = build_problem("Wave", cloud)
        if dev == "cuda":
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
        T_arr = np.linspace(0.0, 1.0, res.solution.shape[1])
        u_ex = prob.exact_fn(ness_s5, T_arr)
        errs = compute_error_metrics(ness_s5, res.neighbors, res.solution, u_ex)
        row = {
            "label": label,
            "device": dev,
            "solver": lsolver,
            "tol": tol_v,
            "time_s": elapsed,
            "t_steps": int(res.t_steps or 0),
            "iterations": int(res.iterations or 0),
            "filter_iterations": int((res.solver_stats or {}).get("filter_iterations", 0)),
            "rmse_mean_time": errs["rmse"],
            "final_rmse": errs["final_rmse"],
            "residual": res.residual,
            "converged": bool(res.converged),
        }
        wave_tol_rows.append(row)
        print(
            f"  Ness S5 Wave {label:<18}: t={elapsed:6.2f}s rmse={errs['rmse']:.3e} "
            f"final={errs['final_rmse']:.3e} it={row['iterations']} filt_it={row['filter_iterations']}"
        )
    out["wave_matched_tol_ness_s5_o4"] = wave_tol_rows

    # 3. Max coarse size & peak CuPy pool bytes across 5 showcase lakes at S5 O4
    vram_rows = []
    pool = cp.get_default_memory_pool()
    for lake in ("Zirahuen", "Patzcuaro", "Huron", "Titicaca", "Ness"):
        p_lk = load_cloud(
            os.path.join(_RESEARCH_DIR, manifest["lakes"][lake]["scales"]["5"]["cloud_csv"])
        )
        for prob_name in ("Poisson", "Poisson_Neumann", "Heat", "Wave", "Perturbation"):
            pool.free_all_blocks()
            # Reset peak tracking via used snapshot after a clean solve of small horizon
            cloud = Cloud.from_array(p_lk)
            prob = build_problem(prob_name, cloud)
            t_span = (0.0, 0.1) if prob.order > 0 else None
            # Track peak total_bytes during setup & solve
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
            peak_mib = float(pool.total_bytes()) / (1024.0 * 1024.0)
            vram_rows.append(
                {
                    "lake": lake,
                    "problem": prob_name,
                    "num_nodes": int(len(p_lk)),
                    "max_coarse_size": (res.solver_stats or {}).get("max_coarse_size"),
                    "pool_total_mib": round(peak_mib, 2),
                    "converged": bool(res.converged),
                    "graph_captured": bool((res.solver_stats or {}).get("cuda_graph_captured", False)),
                }
            )
            pool.free_all_blocks()
    out["cuda_coarse_and_vram_s5_o4"] = vram_rows
    return out


def _patzcuaro_regular_postfix_check() -> Dict[str, Any]:
    """Verify regular Patzcuaro (h=0.005) hole flags, Biharmonic expansion, and centroids."""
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

        # Direct 14-term Biharmonic assembly
        L14 = np.zeros(14, dtype=np.float64)
        L14[9], L14[11], L14[13] = 24.0, 8.0, 24.0
        vec4 = compute_neighbors(p, 25, min_neighbors=20)
        diag_b: Dict[str, Any] = {}
        K14 = compute_sparse_matrix(p, vec4, L14, spatial_order=4, diagnostics=diag_b)
        inner = p[:, 2] == 0.0
        min_nnz = int(np.min(np.diff(K14.indptr)[inner]))
        u_q = p[:, 0] ** 4 + 2.0
        bih_err = float(np.max(np.abs((K14 @ u_q)[inner] - 24.0)))

        # Triangulation centroid check against input contour polygon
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
            "biharmonic_diag": diag_b,
            "biharmonic_min_inner_nnz": min_nnz,
            "biharmonic_max_err_x4": bih_err,
            "n_triangles": int(len(tris)),
            "n_centroids_outside_basin": out_cnt,
        }


def _reconciled_summaries(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute manifest medians, Table 5/6 stats, Biharmonic, and Listings 1-3."""
    df_m = pd.read_csv(os.path.join(_METRICS_DIR, "benchmark_results.csv"))
    df_c = pd.read_csv(os.path.join(_METRICS_DIR, "convergence_orders.csv"))
    df_sc = pd.read_csv(os.path.join(_METRICS_DIR, "study_amg_scaling.csv"))
    df_bih = pd.read_csv(os.path.join(_METRICS_DIR, "study_biharmonic.csv"))

    # Manifest medians
    sc_meds = {}
    for sc in ("1", "2", "3", "4", "5"):
        counts = [manifest["lakes"][lk]["scales"][sc]["total_nodes"] for lk in manifest["lakes"]]
        sc_meds[sc] = float(np.median(counts))

    # Table 6 accounting & Perturbation O4 matched-converged comparison
    sc_nonconv = df_sc[df_sc["converged"] == False][
        ["lake", "scale", "problem", "spatial_order", "linear_solver", "preconditioner", "device", "iterations", "rmse", "compute_time_s"]
    ].to_dict(orient="records")

    p_s5_o4 = df_sc[
        (df_sc["problem"] == "Perturbation") & (df_sc["scale"] == 5) & (df_sc["spatial_order"] == 4)
    ]
    t6_pert = {}
    for lsol, pre, dev in (
        ("spsolve", "none", "cpu"),
        ("bicgstab", "ilu", "cpu"),
        ("amg", "amg", "cpu"),
        ("amg", "amg", "cuda"),
    ):
        sub = p_s5_o4[
            (p_s5_o4["linear_solver"] == lsol)
            & (p_s5_o4["preconditioner"] == pre)
            & (p_s5_o4["device"] == dev)
        ]
        ok = sub[sub["converged"] == True]
        fail = sub[sub["converged"] == False]
        t6_pert[f"{lsol}_{pre}_{dev}"] = {
            "converged_count": int(len(ok)),
            "total": int(len(sub)),
            "median_time_converged_s": float(ok["compute_time_s"].median()) if len(ok) else None,
            "median_iter_converged": float(ok["iterations"].median()) if len(ok) else None,
            "failed_lakes": fail["lake"].tolist(),
            "failed_times_s": fail["compute_time_s"].tolist(),
        }

    # Wave S5 paired ratio
    w_lu = df_m[(df_m["problem"] == "Wave") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 4) & (df_m["linear_solver"] == "spsolve")].set_index("lake")
    w_cu = df_m[(df_m["problem"] == "Wave") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 4) & (df_m["device"] == "cuda")].set_index("lake")
    paired_w = (w_lu["compute_time_s"] / w_cu["compute_time_s"]).dropna()

    # Biharmonic summary
    bih_summary = {}
    for mode in df_bih["mode"].unique():
        sb = df_bih[df_bih["mode"] == mode]
        for ord_v in sorted(sb["spatial_order"].unique()):
            so = sb[sb["spatial_order"] == ord_v]
            if so.empty:
                continue
            s1 = so[so["scale"] == 1]["rel_l2_error"].median()
            s5 = so[so["scale"] == 5]["rel_l2_error"].median()
            s5_rmse = so[so["scale"] == 5]["rmse"].median()
            s5_t = so[so["scale"] == 5]["compute_time_s"].median()
            slopes = []
            for lk, g in so.groupby("lake"):
                gs = g.sort_values("empirical_h", ascending=False)
                if len(gs) >= 2:
                    m_sl, _ = np.polyfit(np.log(gs["empirical_h"]), np.log(gs["rel_l2_error"]), 1)
                    slopes.append(float(m_sl))
            bih_summary[f"{mode}_o{ord_v}"] = {
                "s1_rel_l2_med": float(s1),
                "s5_rel_l2_med": float(s5),
                "s5_rmse_med": float(s5_rmse),
                "s5_time_med": float(s5_t),
                "slope_med": float(np.median(slopes)) if slopes else None,
            }

    # Listings 1-3 live checks
    sq31 = Cloud.unit_square(n=31)
    u_sin = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_sin = lambda x, y: -2.0 * (np.pi**2) * u_sin(x, y)
    l1_o2 = Solver(Domain(sq31, Dirichlet(0.0)), PDE.poisson(source=f_sin), spatial_order=2, verbose=False).solve().error(u_sin)["rmse"]
    l1_o4 = Solver(Domain(sq31, Dirichlet(0.0)), PDE.poisson(source=f_sin), spatial_order=4, verbose=False).solve().error(u_sin)["rmse"]

    patz_s2_path = os.path.join(_RESEARCH_DIR, manifest["lakes"]["Patzcuaro"]["scales"]["2"]["cloud_csv"])
    p_s2 = Cloud.from_file(patz_s2_path)
    u_exp = lambda x, y: 2.0 * np.exp(2.0 * x + y)
    f_exp = lambda x, y: 10.0 * np.exp(2.0 * x + y)
    l2_1e9 = Solver(Domain(p_s2, Dirichlet(u_exp)), PDE.poisson(source=f_exp), spatial_order=4, linear_solver="amg", amg_backend="native", device="cpu", tol=1e-9, verbose=False).solve()
    l2_1e10 = Solver(Domain(p_s2, Dirichlet(u_exp)), PDE.poisson(source=f_exp), spatial_order=4, linear_solver="amg", amg_backend="native", device="cpu", tol=1e-10, verbose=False).solve()

    L14 = np.zeros(14, dtype=np.float64)
    L14[9], L14[11], L14[13] = 24.0, 8.0, 24.0
    vec4 = compute_neighbors(p_s2.p, 25, min_neighbors=20)
    K_bih = compute_sparse_matrix(p_s2.p, vec4, L14, spatial_order=4)
    inner = p_s2.p[:, 2] == 0.0
    u_b = u_sin(p_s2.p[:, 0], p_s2.p[:, 1])
    b_ex = 4.0 * (np.pi**4) * u_b[inner]
    b_num = (K_bih @ u_b)[inner]
    l3_rel = float(np.linalg.norm(b_num - b_ex) / np.linalg.norm(b_ex))

    # Poisson paired vs ratio of medians (S5)
    p_o2 = df_m[(df_m["problem"] == "Poisson") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 2) & (df_m["linear_solver"] == "spsolve")].set_index("lake")["rmse"]
    p_o4 = df_m[(df_m["problem"] == "Poisson") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 4) & (df_m["linear_solver"] == "spsolve")].set_index("lake")["rmse"]

    # O2 Poisson S5 CPU AMG vs CUDA AMG
    po2_cpu_amg = df_m[(df_m["problem"] == "Poisson") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 2) & (df_m["linear_solver"] == "amg") & (df_m["device"] == "cpu")]["compute_time_s"].median()
    po2_gpu_amg = df_m[(df_m["problem"] == "Poisson") & (df_m["scale"] == 5) & (df_m["spatial_order"] == 2) & (df_m["linear_solver"] == "amg") & (df_m["device"] == "cuda")]["compute_time_s"].median()

    return {
        "manifest_scale_node_medians": sc_meds,
        "scaling_non_converged_rows": sc_nonconv,
        "table6_perturbation_s5_o4": t6_pert,
        "wave_s5_o4_paired_ratio_median": float(paired_w.median()),
        "wave_s5_o4_paired_ratio_iqr": [float(paired_w.quantile(0.25)), float(paired_w.quantile(0.75))],
        "poisson_s5_paired_gain_median": float((p_o2 / p_o4).median()),
        "poisson_s5_ratio_of_medians": float(p_o2.median() / p_o4.median()),
        "poisson_s5_o2_cpu_amg_med_s": float(po2_cpu_amg),
        "poisson_s5_o2_cuda_amg_med_s": float(po2_gpu_amg),
        "biharmonic_summary": bih_summary,
        "listing1": {"o2_rmse": float(l1_o2), "o4_rmse": float(l1_o4), "ratio": float(l1_o2 / l1_o4)},
        "listing2_patzcuaro_s2": {
            "num_nodes": int(len(p_s2.p)),
            "tol_1e-9": {"iters": int(l2_1e9.iterations or 0), "rmse": float(l2_1e9.error(u_exp)["rmse"]), "rel_l2": float(l2_1e9.error(u_exp)["rel_l2"])},
            "tol_1e-10": {"iters": int(l2_1e10.iterations or 0), "rmse": float(l2_1e10.error(u_exp)["rmse"]), "rel_l2": float(l2_1e10.error(u_exp)["rel_l2"])},
        },
        "listing3_patzcuaro_s2_bih_rel_l2": l3_rel,
    }


def main() -> None:
    with open(os.path.join(_RESEARCH_DIR, "data", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    df_master = pd.read_csv(os.path.join(_METRICS_DIR, "benchmark_results.csv"))

    print("[1/4] Mixed-boundary O4 fallback diagnostics (Catemaco & Balkhash + 20-lake census)...")
    cat_o4 = _mixed_poisson_o4_causal("Catemaco", manifest)
    bal_o4 = _mixed_poisson_o4_causal("Balkhash", manifest)
    census_o4 = _mixed_o4_census(manifest, df_master)
    print(f"  Catemaco O4: fb={cat_o4['n_fallback']} orig={cat_o4['original']['rmse']:.3e} no_fb={cat_o4['exact_rhs_all_fallbacks']['rmse']:.3e}")
    print(f"  Balkhash O4: fb={bal_o4['n_fallback']} orig={bal_o4['original']['rmse']:.3e} no_fb={bal_o4['exact_rhs_all_fallbacks']['rmse']:.3e}")

    print("[2/4] Controlled RTX 4060 GPU checks...")
    gpu_checks = _gpu_graph_and_wave_checks(manifest)

    print("[3/4] Regular Patzcuaro (h=0.005) post-fix check...")
    patz_reg = _patzcuaro_regular_postfix_check()
    print(f"  Patzcuaro reg: N={patz_reg['num_nodes']} f1={patz_reg['n_flag1_outer']} f2={patz_reg['n_flag2_hole']} expanded={patz_reg['biharmonic_diag']['expanded_nodes']} out_centroids={patz_reg['n_centroids_outside_basin']}")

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
    print(f"Saved software diagnostics -> {out_path}")


if __name__ == "__main__":
    main()
