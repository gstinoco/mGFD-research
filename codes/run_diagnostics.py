"""
codes.run_diagnostics - Focused Spectral, Backend, and Boundary Diagnostics

Overview:
    Executes focused verification diagnostics (clean-cloud Lake Ness energy and
    propagator norms, cross-backend field agreement, Schur interval certification,
    fresh-cloud wave controls, sharp-peninsula cosine audit, and pure Neumann
    pinning) without re-running the full 2,295-case production archive. Every solver
    configuration receives a fresh ``Cloud`` instance so cached ``cloud.neighbors``
    matrices are never shared between symmetrized (9-neighbor) and unsymmetrized
    (14-neighbor) operators.

    Outputs:
        - ``results/metrics/study_diagnostics.json``
        - ``ness_s3_energy_clean.npz`` (written to optional ``--npz-out`` path)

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

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import LinearOperator, eigsh, splu, spsolve

_CODES_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _CODES_DIR.parent
_MANIFEST = json.loads((_RESEARCH_DIR / "data/manifest.json").read_text(encoding="utf-8"))
_HIST_V0133 = _RESEARCH_DIR / "results/history/v0.13.3/benchmark_results.csv"
_PERT_CORR = _RESEARCH_DIR / "results/metrics/perturbation_corrected_o2.csv"
_OUT_JSON = _RESEARCH_DIR / "results/metrics/study_diagnostics.json"
_NVEC = 16
_CFL = 0.5
_BENCH_TOL = 1e-9

if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

from codes.metrics import compute_convergence_order, compute_error_metrics  # noqa: E402
from codes.problems import build_problem  # noqa: E402
from mGFD import Cloud, Dirichlet, PDE, Solver  # noqa: E402
import mGFD.spatial.gammas as Gammas  # noqa: E402
import mGFD.spatial.ghost as Ghost  # noqa: E402
import mGFD.spatial.normals as Normals  # noqa: E402
from mGFD.solvers.linear_solvers import LinearSystemSolver  # noqa: E402
from mGFD.spatial.neighbors import compute_node_spacing  # noqa: E402


def _load_fresh_cloud(lake: str, scale: int) -> Cloud:
    """
    Load a fresh, uncached ``Cloud`` instance from the research manifest.

    Parameters
    ----------
    lake : str
        Lake name key in ``data/manifest.json``.
    scale : int
        Refinement scale index in ``{1, 2, 3, 4, 5}``.

    Returns
    -------
    cloud : Cloud
        New ``Cloud`` instance with ``neighbors=None``.
    """
    rel = _MANIFEST["lakes"][lake]["scales"][str(scale)]["cloud_csv"]
    return Cloud.from_file(str(_RESEARCH_DIR / rel))


def _adjoint_dot_test(
    step_apply: Callable[[np.ndarray], np.ndarray],
    step_apply_T: Callable[[np.ndarray], np.ndarray],
    dim: int,
    seed: int = 0,
) -> float:
    """
    Verify ``<G a, b> == <a, G^T b>`` and return the relative discrepancy.

    Parameters
    ----------
    step_apply : callable
        Forward one-step linear map ``x -> G x``.
    step_apply_T : callable
        Adjoint one-step linear map ``y -> G^T y``.
    dim : int
        State vector dimension.
    seed : int, default=0
        Random seed for test vectors.

    Returns
    -------
    rel_err : float
        Relative dot-product discrepancy ``|<Ga,b> - <a,G^Tb>| / |<Ga,b>|``.
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(dim)
    b = rng.standard_normal(dim)
    lhs = float(np.dot(step_apply(a), b))
    rhs = float(np.dot(a, step_apply_T(b)))
    return abs(lhs - rhs) / max(abs(lhs), 1e-30)


def _power_norm_with_residual(
    step_apply: Callable[[np.ndarray], np.ndarray],
    step_apply_T: Callable[[np.ndarray], np.ndarray],
    dim: int,
    steps_list: List[int],
    x_init: np.ndarray | None = None,
    n_iter: int = 30,
    seed: int = 7,
) -> Dict[str, Dict[str, float]]:
    """
    Estimate ``||G^n||_2`` via power iteration on ``(G^n)^T G^n`` with residuals.

    Runs from both a random unit vector and (optionally) a prescribed state ``x_init``,
    keeping the start that achieves the largest lower-bound gain ``sigma``.

    Parameters
    ----------
    step_apply : callable
        Forward one-step map ``x -> G x``.
    step_apply_T : callable
        Adjoint one-step map ``y -> G^T y``.
    dim : int
        State dimension.
    steps_list : list of int
        Update counts ``n`` to evaluate.
    x_init : ndarray, optional
        Additional starting vector included alongside random start.
    n_iter : int, default=30
        Maximum power iterations per start.
    seed : int, default=7
        Random seed for the random starting vector.

    Returns
    -------
    out : dict
        Per-step dictionary containing ``sigma``, ``sv_residual``, and ``start``.
    """
    rng = np.random.default_rng(seed)
    v_rand = rng.standard_normal(dim)
    v_rand /= np.linalg.norm(v_rand)
    starts: List[Tuple[str, np.ndarray]] = [("random", v_rand)]
    if x_init is not None:
        v_ic = np.asarray(x_init, dtype=np.float64).copy()
        v_ic /= np.linalg.norm(v_ic)
        starts.append(("phi0", v_ic))

    out: Dict[str, Dict[str, float]] = {}
    for n in steps_list:
        best_sigma = -1.0
        best_res = float("inf")
        best_name = ""
        for name, v0 in starts:
            v = v0.copy()
            sigma = 0.0
            for _ in range(n_iter):
                w = v.copy()
                for _s in range(n):
                    w = step_apply(w)
                nrm = float(np.linalg.norm(w))
                if not np.isfinite(nrm) or nrm == 0.0:
                    sigma = nrm
                    break
                z = w / nrm
                for _s in range(n):
                    z = step_apply_T(z)
                zn = float(np.linalg.norm(z))
                if not np.isfinite(zn) or zn == 0.0:
                    sigma = zn
                    break
                v = z / zn
                sigma = float(np.sqrt(nrm * zn))
            # Final exact singular-vector residual ||(G^n)^T (G^n v) - sigma^2 v|| / sigma^2
            w = v.copy()
            for _s in range(n):
                w = step_apply(w)
            sigma_final = float(np.linalg.norm(w))
            z = w.copy()
            for _s in range(n):
                z = step_apply_T(z)
            s2 = sigma_final * sigma_final
            sv_res = float(np.linalg.norm(z - s2 * v) / max(s2, 1e-30)) if np.isfinite(s2) else float("inf")
            if sigma_final > best_sigma:
                best_sigma = sigma_final
                best_res = sv_res
                best_name = name
        out[str(n)] = {"sigma": best_sigma, "sv_residual": best_res, "start": best_name}
    return out


def _lanczos_op_norm(
    step_apply: Callable[[np.ndarray], np.ndarray],
    step_apply_T: Callable[[np.ndarray], np.ndarray],
    dim: int,
    steps_list: List[int],
    tol: float = 1e-10,
    seed: int = 7,
) -> Dict[str, Dict[str, float]]:
    """
    Estimate ``||G^n||_2`` via Lanczos iteration (``eigsh``) on ``(G^n)^T G^n``.

    Computes the dominant eigenvalue ``sigma^2`` of the symmetric positive
    semidefinite normal operator ``(G^n)^T G^n`` and verifies the relative
    normal-equation residual ``||(G^n)^T (G^n v) - sigma^2 v||_2 / sigma^2``.

    Parameters
    ----------
    step_apply : callable
        Forward one-step linear map ``x -> G x``.
    step_apply_T : callable
        Adjoint one-step linear map ``y -> G^T y``.
    dim : int
        State vector dimension.
    steps_list : list of int
        Update counts ``n`` to evaluate.
    tol : float, default=1e-10
        Relative convergence tolerance passed to ``eigsh``.
    seed : int, default=7
        Seed for the reproducible initial Lanczos vector.

    Returns
    -------
    out : dict
        Per-step dictionary containing ``sigma``, ``sv_residual``, and ``method``.
    """
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(dim)
    v0 /= np.linalg.norm(v0)
    out: Dict[str, Dict[str, float]] = {}
    for n in steps_list:

        def _matvec(vec: np.ndarray, _n: int = n) -> np.ndarray:
            w = np.asarray(vec, dtype=np.float64).copy()
            for _s in range(_n):
                w = step_apply(w)
            for _s in range(_n):
                w = step_apply_T(w)
            return w

        op = LinearOperator((dim, dim), matvec=_matvec, dtype=np.float64)
        vals, vecs = eigsh(op, k=1, which="LA", v0=v0, tol=tol, maxiter=400)
        lam = max(float(vals[0]), 0.0)
        v = vecs[:, 0]
        v /= np.linalg.norm(v)
        w = v.copy()
        for _s in range(n):
            w = step_apply(w)
        sigma = float(np.linalg.norm(w))
        z = w.copy()
        for _s in range(n):
            z = step_apply_T(z)
        s2 = sigma * sigma
        sv_res = (
            float(np.linalg.norm(z - s2 * v) / max(s2, 1e-30))
            if np.isfinite(s2)
            else float("inf")
        )
        out[str(n)] = {"sigma": sigma, "sv_residual": sv_res, "method": "lanczos_eigsh"}
    return out


def run_ness_s3_reconciliation(npz_out: Path | None) -> Dict[str, Any]:
    """
    Reconcile Lake Ness Scale 3 trajectories, energy traces, and ``||G^n||_2``.

    Uses separate fresh ``Cloud`` instances for ``sym`` (9 neighbors), ``raw``
    (14 neighbors), and ``f3`` (14 neighbors), verifying that the single-step
    propagator reproduces ``Solver`` displacement and satisfies
    ``||u^n||_2 / ||u^0||_2 <= ||G_0^n||_2``. Records the carried filtered
    velocity directly for the ``f3`` energy trace and forms the exact Schur
    complement ``K_eff = K_aa - K_ab B_bb^{-1} B_ba`` on mixed Lake Ness.

    Parameters
    ----------
    npz_out : Path, optional
        Destination path for clean ``ness_s3_energy_clean.npz`` traces.

    Returns
    -------
    result : dict
        Summary trajectories, adjoint errors, conditioning stats, and propagator norms.
    """
    print("[A] Lake Ness S3 clean-cloud reconciliation (615 updates, dt=1/615)...")
    c = float(np.sqrt(0.5))
    L_wave = np.array([0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], dtype=float)

    # Symmetrized probe on its OWN fresh Cloud (9 neighbors)
    cl_probe = _load_fresh_cloud("Ness", 3)
    p = cl_probe.p
    inner = np.where(p[:, 2] == 0)[0]
    m_int = int(len(inner))
    dom_probe = cl_probe.set_boundary(Dirichlet(0.0))
    probe = Solver(
        dom_probe,
        PDE.wave(c=c, ic=np.zeros(len(p)), g=0.0),
        implicit=True,
        symmetric=True,
        wave_filter=False,
        spatial_order=2,
        nvec=_NVEC,
        cfl=_CFL,
        linear_solver="spsolve",
        tol=_BENCH_TOL,
        verbose=False,
    ).solve(t_span=(0.0, 1.0))
    K_sym, _ = Gammas.assemble_operator_matrix(
        p, L_wave, _NVEC, vec=probe.neighbors, symmetric=True, spatial_order=2
    )
    K_sym_ii = K_sym[inner][:, inner].tocsr()
    ev_la, vecs = eigsh(K_sym_ii, k=1, which="LA")
    phi_unit = vecs[:, 0] / np.linalg.norm(vecs[:, 0])
    phi0 = np.zeros(len(p))
    phi0[inner] = vecs[:, 0] / np.max(np.abs(vecs[:, 0]))

    traces: Dict[str, np.ndarray] = {}
    summary: Dict[str, Any] = {}
    u_raw_final = None
    u_f3_all = None
    vec_raw_used = None
    nt_ref = 0
    dt_ref = 0.0

    for key, sym, wf in [("raw", False, False), ("sym", True, False), ("f3", False, True)]:
        cl_run = _load_fresh_cloud("Ness", 3)
        dom_run = cl_run.set_boundary(Dirichlet(0.0))
        res = Solver(
            dom_run,
            PDE.wave(c=c, ic=phi0.copy(), g=0.0),
            implicit=True,
            symmetric=sym,
            wave_filter=wf,
            spatial_order=2,
            nvec=_NVEC,
            cfl=_CFL,
            linear_solver="spsolve",
            tol=_BENCH_TOL,
            verbose=False,
        ).solve(t_span=(0.0, 1.0))
        u = res.solution[inner, :]
        nt = int(u.shape[1])
        T = np.linspace(0.0, 1.0, nt)
        dt = float(T[1] - T[0])
        v = np.zeros_like(u)
        E = np.zeros(nt)
        u_rel = np.zeros(nt)
        u0_nrm = float(np.linalg.norm(u[:, 0]))
        E[0] = -0.5 * float(np.dot(u[:, 0], K_sym_ii.dot(u[:, 0])))
        u_rel[0] = 1.0
        for k in range(nt - 1):
            v[:, k + 1] = 2.0 * (u[:, k + 1] - u[:, k]) / dt - v[:, k]
            E[k + 1] = 0.5 * float(np.dot(v[:, k + 1], v[:, k + 1])) - 0.5 * float(
                np.dot(u[:, k + 1], K_sym_ii.dot(u[:, k + 1]))
            )
            u_rel[k + 1] = float(np.linalg.norm(u[:, k + 1])) / u0_nrm
        E_norm = E / E[0]
        nb_counts = sorted({int(x) for x in np.unique(np.sum(res.neighbors[inner] >= 0, axis=1))})
        traces[f"T_{key}"] = T
        traces[f"E_{key}"] = E_norm
        traces[f"U_{key}"] = u_rel
        summary[key] = {
            "n_samples": nt,
            "n_updates": nt - 1,
            "dt": dt,
            "interior_nb_counts": nb_counts,
            "e_min": float(np.min(E_norm)),
            "e_max": float(np.max(E_norm)),
            "e_final": float(E_norm[-1]),
            "max_dev": float(np.max(np.abs(E_norm - 1.0))),
            "u_rel_max": float(np.max(u_rel)),
            "u_rel_final": float(u_rel[-1]),
        }
        if key == "raw":
            u_raw_final = u[:, -1].copy()
            vec_raw_used = res.neighbors.copy()
            nt_ref = nt
            dt_ref = dt
        elif key == "f3":
            u_f3_all = u.copy()
        print(
            f"  Ness S3 {key:3s} (nb={nb_counts}): samples={nt} updates={nt-1} "
            f"E_final={E_norm[-1]:.6e} max|E/E0-1|={summary[key]['max_dev']:.3e} "
            f"U_final={u_rel[-1]:.4e}"
        )

    # Assemble exact 14-neighbor raw operator matching Solver raw/f3
    K_raw, _ = Gammas.assemble_operator_matrix(
        p, L_wave, _NVEC, vec=vec_raw_used, symmetric=False, spatial_order=2
    )
    K_ii = K_raw[inner][:, inner].tocsc()
    KT_ii = K_ii.T.tocsc()
    _, h_avg = compute_node_spacing(p)
    tau_f = float(h_avg) ** 2 / (c**2)
    sc = float(h_avg) / c
    n_upd = nt_ref - 1
    I_c = eye(m_int, format="csc")
    A_step = csc_matrix(I_c - 0.25 * (dt_ref**2) * K_ii)
    lu_A = splu(A_step)
    lu_AT = splu(A_step.T.tocsc())
    A_f = csc_matrix(I_c - tau_f * K_ii)
    lu_F = splu(A_f)
    lu_FT = splu(A_f.T.tocsc())

    # Conditioning stats for I - tau_f K_ii (separating pole distance from sigma_min)
    K_ii_dense = K_ii.toarray()
    eigs_raw_ii = np.linalg.eigvals(K_ii_dense)
    min_pole_dist = float(np.min(np.abs(1.0 - tau_f * eigs_raw_ii)))
    tau_f_K_inf = float(tau_f * np.max(np.abs(K_ii).sum(axis=1)))
    sigma_min_Af = float(np.linalg.svd(A_f.toarray(), compute_uv=False)[-1])

    def apply_F3(vec_v: np.ndarray) -> np.ndarray:
        w1 = lu_F.solve(vec_v)
        w2 = lu_F.solve(w1)
        w3 = lu_F.solve(w2)
        return 3.0 * w1 - 3.0 * w2 + w3

    def apply_F3T(vec_v: np.ndarray) -> np.ndarray:
        w1 = lu_FT.solve(vec_v)
        w2 = lu_FT.solve(w1)
        w3 = lu_FT.solve(w2)
        return 3.0 * w1 - 3.0 * w2 + w3

    def step_raw(x: np.ndarray) -> np.ndarray:
        u0, v0 = x[:m_int], x[m_int:] / sc
        u_pred = u0 + dt_ref * v0 + 0.25 * (dt_ref**2) * K_ii.dot(u0)
        u1 = lu_A.solve(u_pred)
        v1 = v0 + 0.5 * dt_ref * (K_ii.dot(u0) + K_ii.dot(u1))
        return np.concatenate([u1, sc * v1])

    def step_raw_T(y: np.ndarray) -> np.ndarray:
        yu, yv = y[:m_int], sc * y[m_int:]
        tu1 = yu + 0.5 * dt_ref * KT_ii.dot(yv)
        tu_pred = lu_AT.solve(tu1)
        tu0 = tu_pred + 0.25 * (dt_ref**2) * KT_ii.dot(tu_pred) + 0.5 * dt_ref * KT_ii.dot(yv)
        tv0 = yv + dt_ref * tu_pred
        return np.concatenate([tu0, tv0 / sc])

    def step_f3(x: np.ndarray) -> np.ndarray:
        u0, v0 = x[:m_int], x[m_int:] / sc
        u_pred = u0 + dt_ref * v0 + 0.25 * (dt_ref**2) * K_ii.dot(u0)
        u1 = lu_A.solve(u_pred)
        v1 = apply_F3(v0 + 0.5 * dt_ref * (K_ii.dot(u0) + K_ii.dot(u1)))
        return np.concatenate([u1, sc * v1])

    def step_f3_T(y: np.ndarray) -> np.ndarray:
        yu, yv = y[:m_int], sc * y[m_int:]
        tv_pre = apply_F3T(yv)
        tu1 = yu + 0.5 * dt_ref * KT_ii.dot(tv_pre)
        tu_pred = lu_AT.solve(tu1)
        tu0 = tu_pred + 0.25 * (dt_ref**2) * KT_ii.dot(tu_pred) + 0.5 * dt_ref * KT_ii.dot(tv_pre)
        tv0 = tv_pre + dt_ref * tu_pred
        return np.concatenate([tu0, tv0 / sc])

    # Replay trajectory through step_raw and compare with Solver
    x_ic = np.concatenate([phi0[inner], np.zeros(m_int)])
    x_re = x_ic.copy()
    for _ in range(n_upd):
        x_re = step_raw(x_re)
    assert u_raw_final is not None
    replay_max_diff = float(np.max(np.abs(x_re[:m_int] - u_raw_final)))
    assert replay_max_diff < 1e-6, f"Replay mismatch: {replay_max_diff}"

    # Replay f3 using the actual carried filtered velocity v_{k+1}^F for energy trace
    assert u_f3_all is not None
    E_f3_recon = traces["E_f3"].copy()
    E_f3_actual = np.zeros(nt_ref, dtype=np.float64)
    E0_f3 = -0.5 * float(np.dot(u_f3_all[:, 0], K_sym_ii.dot(u_f3_all[:, 0])))
    E_f3_actual[0] = E0_f3
    x_f3 = x_ic.copy()
    f3_replay_max_diff = 0.0
    for k in range(n_upd):
        x_f3 = step_f3(x_f3)
        uk = x_f3[:m_int]
        vk = x_f3[m_int:] / sc
        f3_replay_max_diff = max(f3_replay_max_diff, float(np.max(np.abs(uk - u_f3_all[:, k + 1]))))
        E_f3_actual[k + 1] = 0.5 * float(np.dot(vk, vk)) - 0.5 * float(
            np.dot(uk, K_sym_ii.dot(uk))
        )
    assert f3_replay_max_diff < 1e-10, f"F3 replay mismatch: {f3_replay_max_diff}"
    E_f3_actual_norm = E_f3_actual / E0_f3
    e_diff_arr = np.abs(E_f3_actual_norm - E_f3_recon)
    e_diff_idx = int(np.argmax(e_diff_arr))
    traces["E_f3"] = E_f3_actual_norm
    traces["E_f3_reconstructed"] = E_f3_recon
    summary["f3"]["e_final_reconstructed"] = float(E_f3_recon[-1])
    summary["f3"]["e_min"] = float(np.min(E_f3_actual_norm))
    summary["f3"]["e_max"] = float(np.max(E_f3_actual_norm))
    summary["f3"]["e_final"] = float(E_f3_actual_norm[-1])
    summary["f3"]["max_dev"] = float(np.max(np.abs(E_f3_actual_norm - 1.0)))
    summary["f3"]["max_abs_diff_vs_reconstructed"] = float(e_diff_arr[e_diff_idx])
    summary["f3"]["max_diff_update_idx"] = e_diff_idx
    summary["f3"]["replay_max_diff"] = f3_replay_max_diff
    print(
        f"  F3 actual velocity: E_final={E_f3_actual_norm[-1]:.8f} "
        f"(recon={E_f3_recon[-1]:.8f}, max_diff={e_diff_arr[e_diff_idx]:.6f} @ upd {e_diff_idx}, "
        f"replay_diff={f3_replay_max_diff:.2e})"
    )

    if npz_out is not None:
        np.savez(npz_out, **traces)

    adj_err_raw = _adjoint_dot_test(step_raw, step_raw_T, 2 * m_int, seed=1)
    adj_err_f3 = _adjoint_dot_test(step_f3, step_f3_T, 2 * m_int, seed=2)
    assert adj_err_raw < 1e-13 and adj_err_f3 < 1e-13

    # Modal spectral radius of unfiltered G_0 on K_ii
    q_dir = float(c * dt_ref / float(h_avg))
    z_raw_ii = tau_f * eigs_raw_ii
    s_raw = np.sqrt(eigs_raw_ii.astype(np.complex128))
    rho_raw_modes = np.maximum(
        np.abs((1.0 + 0.5 * dt_ref * s_raw) / (1.0 - 0.5 * dt_ref * s_raw)),
        np.abs((1.0 - 0.5 * dt_ref * s_raw) / (1.0 + 0.5 * dt_ref * s_raw)),
    )
    rho_G0 = float(np.max(rho_raw_modes))
    rho_G0_pow = float(rho_G0**n_upd)

    # Single-input (0, phi_unit) check at n=24 for filtered path
    x_phi_v = np.concatenate([np.zeros(m_int), phi_unit])
    x_24 = x_phi_v.copy()
    for _ in range(24):
        x_24 = step_f3(x_24)
    single_input_f3_n24 = float(np.linalg.norm(x_24))

    ns = [1, 10, 24, 50, 100, 300, n_upd]
    gn_raw = _lanczos_op_norm(step_raw, step_raw_T, 2 * m_int, ns, tol=1e-10)
    gn_f3 = _lanczos_op_norm(step_f3, step_f3_T, 2 * m_int, ns, tol=1e-10)
    assert summary["raw"]["u_rel_final"] <= gn_raw[str(n_upd)]["sigma"] * (1.0 + 1e-9)

    print(
        f"  Ness S3 A_f: tau_f||K||_inf={tau_f_K_inf:.3f}, "
        f"min|1-tau_f*lam|={min_pole_dist:.4f}, sigma_min(A_f)={sigma_min_Af:.4f}"
    )
    print(
        f"  Replay max diff={replay_max_diff:.3e}, adj_err_raw={adj_err_raw:.2e}, "
        f"adj_err_f3={adj_err_f3:.2e}"
    )
    print(
        f"  ||G_0^{n_upd}||_2={gn_raw[str(n_upd)]['sigma']:.5e} "
        f"(res={gn_raw[str(n_upd)]['sv_residual']:.2e}, rho^{n_upd}={rho_G0_pow:.3e})"
    )
    print(
        f"  ||G_F3^n||_2: n=24->{gn_f3['24']['sigma']:.5f} (0,phi->{single_input_f3_n24:.5f}), "
        f"n=300->{gn_f3['300']['sigma']:.5f}, n={n_upd}->{gn_f3[str(n_upd)]['sigma']:.5f} "
        f"(res={gn_f3[str(n_upd)]['sv_residual']:.2e})"
    )

    # Mixed Ness S3 (Wave_Neumann, ghost + F3, dt=0.001) using exact Schur complement K_eff
    cl_wn = _load_fresh_cloud("Ness", 3)
    prob_wn = build_problem("Wave_Neumann", cl_wn)
    bc_wn, _, _ = prob_wn.domain.classify_transient_boundaries(np.array([0.0]))
    c_wn = 1.0
    L_wn = np.array([0.0, 0.0, 2.0 * c_wn**2, 0.0, 2.0 * c_wn**2, 0.0], dtype=float)
    K_wn, vec_wn = Gammas.assemble_operator_matrix(
        cl_wn.p, L_wn, _NVEC, symmetric=False, spatial_order=2
    )
    K_wn, _, is_g_wn = Gammas.apply_ghost_neumann(
        K_wn, cl_wn.p, vec_wn, L_wn, bc_wn, cl_wn.normals, spatial_order=2
    )
    act_wn = np.where((bc_wn == 0) | is_g_wn)[0]
    fb_wn = np.where((bc_wn == 2) & (~is_g_wn))[0]
    m_act = int(len(act_wn))
    n_ghost = int(np.sum(is_g_wn))
    n_fb = int(len(fb_wn))
    K_aa = K_wn[act_wn][:, act_wn].tocsc()
    K_ab = K_wn[act_wn][:, fb_wn].tocsc()
    B_ba = K_wn[fb_wn][:, act_wn].tocsc()
    B_bb = K_wn[fb_wn][:, fb_wn].tocsc()
    nnz_K_ab = int(K_ab.nnz)
    cond2_B_bb = float(np.linalg.cond(B_bb.toarray())) if n_fb > 0 else 1.0

    if n_fb > 0:
        B_inv_Bba = spsolve(B_bb, B_ba.toarray())
        if B_inv_Bba.ndim == 1:
            B_inv_Bba = B_inv_Bba[None, :]
        K_eff = csc_matrix(K_aa.toarray() - K_ab.toarray() @ B_inv_Bba)
    else:
        K_eff = K_aa
    K_effT = K_eff.T.tocsc()

    _, h_wn = compute_node_spacing(cl_wn.p)
    tau_wn = float(h_wn) ** 2 / (c_wn**2)
    dt_wn = 0.001
    sc_w = float(h_wn) / c_wn
    I_wn = eye(m_act, format="csc")
    lu_Aw = splu(csc_matrix(I_wn - 0.25 * dt_wn**2 * K_eff))
    lu_AwT = splu(csc_matrix(I_wn - 0.25 * dt_wn**2 * K_eff).T.tocsc())
    lu_Fw = splu(csc_matrix(I_wn - tau_wn * K_eff))
    lu_FwT = splu(csc_matrix(I_wn - tau_wn * K_eff).T.tocsc())

    def step_wn(x: np.ndarray) -> np.ndarray:
        u0, v0 = x[:m_act], x[m_act:] / sc_w
        u1 = lu_Aw.solve(u0 + dt_wn * v0 + 0.25 * dt_wn**2 * K_eff.dot(u0))
        vp = v0 + 0.5 * dt_wn * (K_eff.dot(u0) + K_eff.dot(u1))
        w1 = lu_Fw.solve(vp)
        w2 = lu_Fw.solve(w1)
        w3 = lu_Fw.solve(w2)
        return np.concatenate([u1, sc_w * (3.0 * w1 - 3.0 * w2 + w3)])

    def step_wn_T(y: np.ndarray) -> np.ndarray:
        yu, yv = y[:m_act], sc_w * y[m_act:]
        w1 = lu_FwT.solve(yv)
        w2 = lu_FwT.solve(w1)
        w3 = lu_FwT.solve(w2)
        tv = 3.0 * w1 - 3.0 * w2 + w3
        tu_p = lu_AwT.solve(yu + 0.5 * dt_wn * K_effT.dot(tv))
        tu0 = tu_p + 0.25 * dt_wn**2 * K_effT.dot(tu_p) + 0.5 * dt_wn * K_effT.dot(tv)
        tv0 = tv + dt_wn * tu_p
        return np.concatenate([tu0, tv0 / sc_w])

    # Compare one step of Schur K_eff and principal K_aa against full constrained solves
    from scipy.sparse import bmat

    A_full_nw = bmat(
        [[I_wn - 0.25 * dt_wn**2 * K_aa, -0.25 * dt_wn**2 * K_ab], [B_ba, B_bb]], format="csc"
    )
    A_full_f = bmat([[I_wn - tau_wn * K_aa, -tau_wn * K_ab], [B_ba, B_bb]], format="csc")
    lu_full_nw = splu(A_full_nw)
    lu_full_f = splu(A_full_f)
    lu_Ap = splu(csc_matrix(I_wn - 0.25 * dt_wn**2 * K_aa))
    lu_Fp = splu(csc_matrix(I_wn - tau_wn * K_aa))
    rng_chk = np.random.default_rng(42)
    x_chk = rng_chk.standard_normal(2 * m_act)
    u0_c, v0_c = x_chk[:m_act], x_chk[m_act:] / sc_w
    ub0_c = -spsolve(B_bb, B_ba.dot(u0_c))
    ku0_c = K_aa.dot(u0_c) + K_ab.dot(ub0_c)
    rhs_nw_c = np.concatenate([u0_c + dt_wn * v0_c + 0.25 * dt_wn**2 * ku0_c, np.zeros(n_fb)])
    sol_nw_c = lu_full_nw.solve(rhs_nw_c)
    u1_c, ub1_c = sol_nw_c[:m_act], sol_nw_c[m_act:]
    ku1_c = K_aa.dot(u1_c) + K_ab.dot(ub1_c)
    vp_c = v0_c + 0.5 * dt_wn * (ku0_c + ku1_c)
    wf_c = vp_c
    ws_c = []
    for _st in range(3):
        wf_c = lu_full_f.solve(np.concatenate([wf_c, np.zeros(n_fb)]))[:m_act]
        ws_c.append(wf_c)
    x_full_c = np.concatenate([u1_c, sc_w * (3.0 * ws_c[0] - 3.0 * ws_c[1] + ws_c[2])])
    x_schur_c = step_wn(x_chk)
    u1_p = lu_Ap.solve(u0_c + dt_wn * v0_c + 0.25 * dt_wn**2 * K_aa.dot(u0_c))
    vp_p = v0_c + 0.5 * dt_wn * (K_aa.dot(u0_c) + K_aa.dot(u1_p))
    wp1 = lu_Fp.solve(vp_p)
    wp2 = lu_Fp.solve(wp1)
    wp3 = lu_Fp.solve(wp2)
    x_prin_c = np.concatenate([u1_p, sc_w * (3.0 * wp1 - 3.0 * wp2 + wp3)])
    rel_err_schur = float(np.linalg.norm(x_schur_c - x_full_c) / np.linalg.norm(x_full_c))
    rel_err_prin = float(np.linalg.norm(x_prin_c - x_full_c) / np.linalg.norm(x_full_c))
    assert rel_err_schur < 1e-13, f"Schur one-step mismatch: {rel_err_schur}"

    # Estimated spectral radius of G_eff
    eigs_eff = np.linalg.eigvals(K_eff.toarray())
    z_eff = tau_wn * eigs_eff
    q_wn = float(c_wn * dt_wn / float(h_wn))
    w_eff = -z_eff / (1.0 - z_eff)
    f_eff = 1.0 - w_eff**3
    y_eff = 0.25 * (q_wn**2) * z_eff
    T_eff = (1.0 + f_eff) * (1.0 + y_eff) / (1.0 - y_eff)
    disc_eff = np.sqrt(T_eff**2 - 4.0 * f_eff + 0j)
    rho_G_eff = float(np.max(np.maximum(np.abs(0.5 * (T_eff + disc_eff)), np.abs(0.5 * (T_eff - disc_eff)))))

    adj_err_wn = _adjoint_dot_test(step_wn, step_wn_T, 2 * m_act, seed=3)
    assert adj_err_wn < 1e-13
    gn_wn = _lanczos_op_norm(step_wn, step_wn_T, 2 * m_act, [1, 10, 50, 100, 300], tol=1e-10)
    print(
        f"  Mixed Ness S3 Schur (act={m_act}, ghost={n_ghost}, fb={n_fb}, "
        f"nnz(K_ab)={nnz_K_ab}, cond(B_bb)={cond2_B_bb:.2f}): "
        f"step_err_schur={rel_err_schur:.2e}, step_err_prin={rel_err_prin:.2e}, "
        f"rho={rho_G_eff:.12f}"
    )
    print(
        f"  Mixed Ness S3 ||G_eff^n||_2: 1->{gn_wn['1']['sigma']:.3f}, "
        f"100->{gn_wn['100']['sigma']:.5f}, 300->{gn_wn['300']['sigma']:.5f} "
        f"(res={gn_wn['300']['sv_residual']:.2e}, adj={adj_err_wn:.2e})"
    )

    return {
        "k_sym_la_eig": float(ev_la[0]),
        "energy_summary": summary,
        "replay_max_diff": replay_max_diff,
        "adjoint_dot_err_raw": adj_err_raw,
        "adjoint_dot_err_f3": adj_err_f3,
        "af_conditioning": {
            "tau_f_K_inf": tau_f_K_inf,
            "min_pole_dist": min_pole_dist,
            "sigma_min_Af": sigma_min_Af,
        },
        "state_scaling": "(u, h_avg * v / c)",
        "rho_G0": rho_G0,
        "rho_G0_pow_n_upd": rho_G0_pow,
        "single_input_0_phi_f3_n24": single_input_f3_n24,
        "gn_raw": gn_raw,
        "gn_f3": gn_f3,
        "mixed_ness_s3_f3": {
            "m_active": m_act,
            "n_ghost": n_ghost,
            "n_fallback": n_fb,
            "nnz_K_ab": nnz_K_ab,
            "cond2_B_bb": cond2_B_bb,
            "constrained_step_rel_err_schur": rel_err_schur,
            "constrained_step_rel_err_principal": rel_err_prin,
            "rho_G_eff": rho_G_eff,
            "dt": dt_wn,
            "q": q_wn,
            "adjoint_dot_err": adj_err_wn,
            "gn_f3": gn_wn,
        },
        "tau_f": tau_f,
        "h_avg": float(h_avg),
        "q": q_dir,
    }


def run_backend_field_comparisons(df_arch: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute single-pass field-to-field norms for the two largest RMSE gaps.

    Evaluates both benchmark tolerance (``tol=1e-9``) and tighter repeat runs
    (``tol=1e-10``), verifying Cauchy-Schwarz inequalities on the same arrays
    including ``t=0``.

    Parameters
    ----------
    df_arch : pandas.DataFrame
        Frozen v0.13.3 benchmark archive table.

    Returns
    -------
    out : dict
        Verified error metrics, gaps, and field norms per pair and tolerance.
    """
    print("[B] Single-pass backend field comparisons (tol=1e-9 and tol=1e-10)...")
    cases = [
        ("yuriria_s4_wave_neumann_cpu", "Wave_Neumann", "Yuriria", 4, "cpu"),
        ("smo_s5_wave_cpu_vs_cuda", "Wave", "Santa Maria del Oro", 5, "cuda"),
    ]
    out: Dict[str, Any] = {}
    for key, prob_name, lake, scale, dev_b in cases:
        arch_a = df_arch[
            (df_arch["problem"] == prob_name)
            & (df_arch["lake"] == lake)
            & (df_arch["scale"] == scale)
            & (df_arch["spatial_order"] == 2)
            & (df_arch["config_id"] == "o2_spsolve")
            & (df_arch["device"] == "cpu")
        ].iloc[0]
        arch_b = df_arch[
            (df_arch["problem"] == prob_name)
            & (df_arch["lake"] == lake)
            & (df_arch["scale"] == scale)
            & (df_arch["spatial_order"] == 2)
            & (df_arch["config_id"] == "o2_amg")
            & (df_arch["device"] == dev_b)
        ].iloc[0]
        entry: Dict[str, Any] = {
            "archive_rmse_lu": float(arch_a["rmse"]),
            "archive_rmse_amg": float(arch_b["rmse"]),
            "archive_rmse_gap": float(abs(arch_a["rmse"] - arch_b["rmse"])),
            "archive_final_gap": float(abs(arch_a["final_rmse"] - arch_b["final_rmse"])),
        }
        for tol_val, tag in [(1e-9, "tol_1e-9"), (1e-10, "tol_1e-10")]:
            cl_a = _load_fresh_cloud(lake, scale)
            pr_a = build_problem(prob_name, cl_a)
            res_a = Solver(
                pr_a.domain,
                pr_a.pde,
                device="cpu",
                nvec=_NVEC,
                upwind=pr_a.upwind,
                cfl=_CFL,
                implicit=True,
                verbose=False,
                spatial_order=2,
                linear_solver="spsolve",
                tol=tol_val,
            ).solve(t_span=pr_a.t_span)

            cl_b = _load_fresh_cloud(lake, scale)
            pr_b = build_problem(prob_name, cl_b)
            res_b = Solver(
                pr_b.domain,
                pr_b.pde,
                device=dev_b,
                nvec=_NVEC,
                upwind=pr_b.upwind,
                cfl=_CFL,
                implicit=True,
                verbose=False,
                spatial_order=2,
                linear_solver="amg",
                tol=tol_val,
            ).solve(t_span=pr_b.t_span)

            T = np.linspace(pr_a.t_span[0], pr_a.t_span[1], res_a.solution.shape[1])
            u_ex = pr_a.exact_fn(cl_a.p, T)
            e_a = compute_error_metrics(cl_a.p, res_a.neighbors, res_a.solution, u_ex)
            e_b = compute_error_metrics(cl_b.p, res_b.neighbors, res_b.solution, u_ex)
            diff = res_a.solution - res_b.solution
            rmse_gap = abs(float(e_a["rmse"]) - float(e_b["rmse"]))
            mean_sp_rms = float(np.mean(np.sqrt(np.mean(diff**2, axis=0))))
            pooled_rms = float(np.sqrt(np.mean(diff**2)))
            max_abs = float(np.max(np.abs(diff)))
            assert rmse_gap <= mean_sp_rms + 1e-15
            assert mean_sp_rms <= pooled_rms + 1e-15
            assert pooled_rms <= max_abs + 1e-15
            if tol_val == 1e-9:
                assert abs(float(e_a["rmse"]) - float(arch_a["rmse"])) < 1e-11
                assert abs(float(e_b["rmse"]) - float(arch_b["rmse"])) < 1e-11
            entry[tag] = {
                "n_samples": int(res_a.solution.shape[1]),
                "rmse_lu": float(e_a["rmse"]),
                "rmse_amg": float(e_b["rmse"]),
                "final_rmse_lu": float(e_a["final_rmse"]),
                "final_rmse_amg": float(e_b["final_rmse"]),
                "abs_rmse_gap": rmse_gap,
                "mean_spatial_rms_diff": mean_sp_rms,
                "pooled_rms_diff": pooled_rms,
                "max_abs_diff": max_abs,
            }
            print(
                f"  {key} [{tag}]: gap={rmse_gap:.6e} <= mean_sp={mean_sp_rms:.6e} "
                f"<= pooled={pooled_rms:.6e} <= max={max_abs:.6e}"
            )
        out[key] = entry
    return out


def run_schur_interval_certification(df_arch: pd.DataFrame) -> Dict[str, Any]:
    """
    Certify exact coupled Schur stability across ``q in (0, 0.50]`` on 6 S3 lakes.

    Tests both the second-pole condition ``1 - q^2 z_k / 4 != 0`` and the exact
    quadratic interval condition ``A > 0, P(a) > 0`` for ``a = q^2 / 4``.

    Parameters
    ----------
    df_arch : pandas.DataFrame
        Frozen v0.13.3 benchmark archive table.

    Returns
    -------
    out : dict
        Per-lake interval certification and worst-``rho`` eigenvalue records.
    """
    print("[C] 6-lake Scale 3 Schur interval certification (q in (0, 0.50])...")
    c = float(np.sqrt(0.5))
    L_wave = np.array([0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], dtype=float)
    lakes = ["Malawi", "Ness", "Chapala", "Erie", "Cuitzeo", "Alchichica"]
    a_lo = 0.164**2 / 4.0
    a_hi = 0.50**2 / 4.0
    records = []
    for lake in lakes:
        cl = _load_fresh_cloud(lake, 3)
        p = cl.p
        inn = np.where(p[:, 2] == 0)[0]
        K_raw, _ = Gammas.assemble_operator_matrix(p, L_wave, _NVEC, symmetric=False, spatial_order=2)
        _, h_avg = compute_node_spacing(p)
        tau_f = float(h_avg) ** 2 / (c**2)
        eigs = np.linalg.eigvals(K_raw[inn][:, inn].toarray())
        z = tau_f * eigs
        arch = df_arch[
            (df_arch["problem"] == "Wave")
            & (df_arch["lake"] == lake)
            & (df_arch["scale"] == 3)
            & (df_arch["spatial_order"] == 2)
            & (df_arch["config_id"] == "o2_spsolve")
            & (df_arch["device"] == "cpu")
        ].iloc[0]
        q_act = float(c * float(arch["dt"]) / float(h_avg))

        w = -z / (1.0 - z)
        f = 1.0 - w**3
        w_pos = z / (1.0 - z)
        w3 = w_pos**3
        A = -2.0 * np.real(w3) - np.abs(w3) ** 2
        B = np.abs(1.0 + f) ** 2
        b = np.imag(f)
        x, y = np.real(z), np.imag(z)
        s = np.abs(z) ** 2
        c2 = -(A**2) * s * x - 2.0 * A * b * y * s
        c1 = A**2 * (s + x**2) - (4.0 * b**2 + B**2) * y**2
        c0 = -(A**2) * x + 2.0 * A * b * y

        p_lo = c2 * a_lo**2 + c1 * a_lo + c0
        p_hi = c2 * a_hi**2 + c1 * a_hi + c0
        p_min_bench = np.minimum(p_lo, p_hi)
        p_min_full = np.minimum(c0, p_hi)
        p_min_interior = p_hi.copy()
        conv = c2 > 0.0
        if np.any(conv):
            a_vtx = -c1[conv] / (2.0 * c2[conv])
            in_b = (a_vtx > a_lo) & (a_vtx < a_hi)
            if np.any(in_b):
                ic_b = np.where(conv)[0][in_b]
                av = a_vtx[in_b]
                p_min_bench[ic_b] = np.minimum(
                    p_min_bench[ic_b], c2[ic_b] * av**2 + c1[ic_b] * av + c0[ic_b]
                )
            in_f = (a_vtx > 0.0) & (a_vtx < a_hi)
            if np.any(in_f):
                ic_f = np.where(conv)[0][in_f]
                av = a_vtx[in_f]
                pv = c2[ic_f] * av**2 + c1[ic_f] * av + c0[ic_f]
                p_min_full[ic_f] = np.minimum(p_min_full[ic_f], pv)
                p_min_interior[ic_f] = np.minimum(p_min_interior[ic_f], pv)

        # Reject interior zeros explicitly; allow c0 == 0 only with positive right slope c1 > 0
        assert bool(np.all(A > 0.0))
        assert bool(np.all(p_min_bench > 0.0))
        assert bool(np.all(p_min_interior > 0.0))
        assert bool(np.all((c0 > 0.0) | ((c0 == 0.0) & (c1 > 0.0))))
        assert bool(np.all(np.abs(1.0 - a_hi * z) > 1e-6))

        def _rho_all(qv: float) -> np.ndarray:
            yv = (qv**2) * z / 4.0
            T = (1.0 + f) * (1.0 + yv) / (1.0 - yv)
            disc = np.sqrt(T**2 - 4.0 * f + 0j)
            return np.maximum(np.abs(0.5 * (T + disc)), np.abs(0.5 * (T - disc)))

        rm_act = _rho_all(q_act)
        rm_025 = _rho_all(0.25)
        rm_05 = _rho_all(0.50)
        cplx = np.abs(np.imag(eigs)) > 1e-8
        ic_act = int(np.where(cplx)[0][int(np.argmax(rm_act[cplx]))])
        ic_025 = int(np.where(cplx)[0][int(np.argmax(rm_025[cplx]))])
        ic_05 = int(np.where(cplx)[0][int(np.argmax(rm_05[cplx]))])
        ip_min = int(np.argmin(p_min_full))
        ig = int(np.argmax(np.real(np.sqrt(eigs.astype(np.complex128)))))
        records.append(
            {
                "lake": lake,
                "m_s3": int(len(p)),
                "n_active": int(len(inn)),
                "n_complex": int(np.sum(cplx)),
                "q_act": q_act,
                "h_avg_unrounded": float(h_avg),
                "arch_s3_rmse": float(arch["rmse"]),
                "all_A_pos": True,
                "min_A": float(np.min(A)),
                "all_P_pos_0164_050": True,
                "min_P_0164_050": float(np.min(p_min_bench)),
                "min_P_full": float(np.min(p_min_full)),
                "min_P_interior": float(np.min(p_min_interior)),
                "min_P_mode_z_re": float(z[ip_min].real),
                "min_P_mode_z_im": float(z[ip_min].imag),
                "min_c0": float(np.min(c0)),
                "max_growth_lam_re": float(eigs[ig].real),
                "max_growth_lam_im": float(abs(eigs[ig].imag)),
                "max_growth_rate": float(np.real(np.sqrt(complex(eigs[ig])))),
                "rho_at_max_growth_q_act": float(rm_act[ig]),
                "rho_at_max_growth_q_050": float(rm_05[ig]),
                "max_all_rho_q_act": float(np.max(rm_act)),
                "max_cplx_rho_q_act": float(rm_act[ic_act]),
                "max_cplx_lam_q_act_re": float(eigs[ic_act].real),
                "max_cplx_lam_q_act_im": float(abs(eigs[ic_act].imag)),
                "max_cplx_rho_q_025": float(rm_025[ic_025]),
                "max_cplx_rho_q_050": float(rm_05[ic_05]),
                "max_cplx_lam_q_050_re": float(eigs[ic_05].real),
                "max_cplx_lam_q_050_im": float(abs(eigs[ic_05].imag)),
            }
        )
        print(
            f"  {lake:10s}: act={len(inn)} cplx={int(np.sum(cplx))} q={q_act:.6f} "
            f"minA={np.min(A):.3e} minP={np.min(p_min_full):.3e} "
            f"max_cplx={rm_act[ic_act]:.6f} q025={rm_025[ic_025]:.7f}"
        )
    return {"q_interval": [0.164, 0.50], "six_lakes": records}


def run_fresh_wave_controls(
    df_arch: pd.DataFrame, run_s5: bool = True, run_s4: bool = True
) -> Dict[str, Any]:
    """
    Recompute Scale 5 Wave and Scale 4 mixed Wave controls on fresh ``Cloud`` objects.

    Parameters
    ----------
    df_arch : pandas.DataFrame
        Frozen v0.13.3 benchmark archive table.
    run_s5 : bool, default=True
        Run the six Scale 5 Dirichlet ``Wave`` controls.
    run_s4 : bool, default=True
        Run the two Scale 4 mixed ``Wave_Neumann`` matched controls.

    Returns
    -------
    out : dict
        Clean Scale 5 Dirichlet (6 lakes) and Scale 4 mixed (Ness, Malawi) metrics.
    """
    print("[D] Fresh-Cloud Scale 5 Wave (6 lakes) & Scale 4 Wave_Neumann (2 lakes)...")
    lakes = ["Malawi", "Ness", "Chapala", "Erie", "Cuitzeo", "Alchichica"]
    s5_out = []
    if run_s5:
      for lake in lakes:
        arch = df_arch[
            (df_arch["problem"] == "Wave")
            & (df_arch["lake"] == lake)
            & (df_arch["scale"] == 5)
            & (df_arch["spatial_order"] == 2)
            & (df_arch["config_id"] == "o2_spsolve")
            & (df_arch["device"] == "cpu")
        ].iloc[0]
        dt = float(arch["dt"])

        cl_raw = _load_fresh_cloud(lake, 5)
        pr_raw = build_problem("Wave", cl_raw)
        res_raw = Solver(
            pr_raw.domain,
            pr_raw.pde,
            implicit=True,
            symmetric=False,
            wave_filter=False,
            spatial_order=2,
            nvec=_NVEC,
            cfl=_CFL,
            linear_solver="spsolve",
            tol=_BENCH_TOL,
            verbose=False,
        ).solve(t_span=(0.0, 1.0), dt=dt)
        T_r = np.linspace(0.0, 1.0, res_raw.solution.shape[1])
        e_raw = compute_error_metrics(
            cl_raw.p, res_raw.neighbors, res_raw.solution, pr_raw.exact_fn(cl_raw.p, T_r)
        )["rmse"]
        nb_raw = sorted({int(x) for x in np.unique(np.sum(res_raw.neighbors[cl_raw.p[:, 2] == 0] >= 0, axis=1))})

        cl_sym = _load_fresh_cloud(lake, 5)
        pr_sym = build_problem("Wave", cl_sym)
        res_sym = Solver(
            pr_sym.domain,
            pr_sym.pde,
            implicit=True,
            symmetric=True,
            wave_filter=False,
            spatial_order=2,
            nvec=_NVEC,
            cfl=_CFL,
            linear_solver="spsolve",
            tol=_BENCH_TOL,
            verbose=False,
        ).solve(t_span=(0.0, 1.0), dt=dt)
        T_s = np.linspace(0.0, 1.0, res_sym.solution.shape[1])
        e_sym = compute_error_metrics(
            cl_sym.p, res_sym.neighbors, res_sym.solution, pr_sym.exact_fn(cl_sym.p, T_s)
        )["rmse"]
        nb_sym = sorted({int(x) for x in np.unique(np.sum(res_sym.neighbors[cl_sym.p[:, 2] == 0] >= 0, axis=1))})
        e_f3 = float(arch["rmse"])
        gain = float(e_sym) / e_f3
        s5_out.append(
            {
                "lake": lake,
                "m_s5": int(len(cl_raw.p)),
                "n_samples": int(res_raw.solution.shape[1]),
                "nb_raw": nb_raw,
                "nb_sym": nb_sym,
                "rmse_raw": float(e_raw),
                "rmse_sym": float(e_sym),
                "rmse_f3_archive": e_f3,
                "gain_sym_over_f3": gain,
            }
        )
        print(
            f"  S5 {lake:10s}: raw(nb={nb_raw})={e_raw:.3e}, sym(nb={nb_sym})={e_sym:.3e}, "
            f"F3_arch={e_f3:.3e}, gain={gain:,.1f}x"
        )

    s4_wn = []
    if run_s4:
      for lake in ["Ness", "Malawi"]:
        arch = df_arch[
            (df_arch["problem"] == "Wave_Neumann")
            & (df_arch["lake"] == lake)
            & (df_arch["scale"] == 4)
            & (df_arch["spatial_order"] == 2)
            & (df_arch["config_id"] == "o2_spsolve")
            & (df_arch["device"] == "cpu")
        ].iloc[0]
        dt = float(arch["dt"])

        cl_s = _load_fresh_cloud(lake, 4)
        pr_s = build_problem("Wave_Neumann", cl_s)
        res_s = Solver(
            pr_s.domain,
            pr_s.pde,
            implicit=True,
            symmetric=True,
            wave_filter=False,
            spatial_order=2,
            nvec=_NVEC,
            cfl=_CFL,
            linear_solver="spsolve",
            tol=_BENCH_TOL,
            verbose=False,
        ).solve(t_span=(0.0, 0.3), dt=dt)
        T_s = np.linspace(0.0, 0.3, res_s.solution.shape[1])
        e_sym = compute_error_metrics(
            cl_s.p, res_s.neighbors, res_s.solution, pr_s.exact_fn(cl_s.p, T_s)
        )["rmse"]

        cl_rg = _load_fresh_cloud(lake, 4)
        pr_rg = build_problem("Wave_Neumann", cl_rg)
        res_rg = Solver(
            pr_rg.domain,
            pr_rg.pde,
            implicit=True,
            symmetric=False,
            wave_filter=False,
            spatial_order=2,
            nvec=_NVEC,
            cfl=_CFL,
            linear_solver="spsolve",
            tol=_BENCH_TOL,
            verbose=False,
        ).solve(t_span=(0.0, 0.3), dt=dt)
        T_rg = np.linspace(0.0, 0.3, res_rg.solution.shape[1])
        e_rg = compute_error_metrics(
            cl_rg.p, res_rg.neighbors, res_rg.solution, pr_rg.exact_fn(cl_rg.p, T_rg)
        )["rmse"]

        cl_f = _load_fresh_cloud(lake, 4)
        pr_f = build_problem("Wave_Neumann", cl_f)
        res_f = Solver(
            pr_f.domain,
            pr_f.pde,
            implicit=True,
            symmetric=False,
            wave_filter=True,
            spatial_order=2,
            nvec=_NVEC,
            cfl=_CFL,
            linear_solver="spsolve",
            tol=_BENCH_TOL,
            verbose=False,
        ).solve(t_span=(0.0, 0.3), dt=dt)
        T_f = np.linspace(0.0, 0.3, res_f.solution.shape[1])
        e_f3 = compute_error_metrics(
            cl_f.p, res_f.neighbors, res_f.solution, pr_f.exact_fn(cl_f.p, T_f)
        )["rmse"]
        assert abs(float(e_f3) - float(arch["rmse"])) < 1e-11
        s4_wn.append(
            {
                "lake": lake,
                "m_s4": int(len(cl_f.p)),
                "n_samples": int(res_f.solution.shape[1]),
                "rmse_sym_alg": float(e_sym),
                "rmse_raw_ghost": float(e_rg),
                "rmse_f3_ghost": float(e_f3),
                "rmse_f3_archive": float(arch["rmse"]),
                "ratio_sym_over_f3": float(e_sym) / float(e_f3),
                "ratio_raw_ghost_over_f3": float(e_rg) / float(e_f3),
            }
        )
        print(
            f"  S4 Wave_Neumann {lake:6s}: sym_alg={e_sym:.4e}, raw_ghost={e_rg:.4e}, "
            f"f3_ghost={e_f3:.4e} (sym/f3={e_sym/e_f3:,.1f}x, raw_ghost/f3={e_rg/e_f3:.2f}x)"
        )
    return {"wave_s5_6lakes": s5_out, "wave_neumann_s4": s4_wn}


def run_catemaco_pure_neumann_and_misc(df_arch: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute Catemaco tip cosines, Zirahuén pure Neumann normalized residuals,
    1D affine filter cancellation, and merged 180-regression summary counts.

    Parameters
    ----------
    df_arch : pandas.DataFrame
        Frozen v0.13.3 benchmark archive table.

    Returns
    -------
    out : dict
        Consolidated verification records.
    """
    print("[E/F] Catemaco cosines, pure Neumann residuals, 1D cancellation, merged counts...")
    # Catemaco S5 tip cosine and clamp audit
    cl_c = _load_fresh_cloud("Catemaco", 5)
    pr_c = build_problem("Poisson_Neumann", cl_c)
    p_c = cl_c.p
    bc_c, _, _ = pr_c.domain.classify_boundary_nodes()
    L_p = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=float)
    K_c, v_c = Gammas.assemble_operator_matrix(p_c, L_p, _NVEC, spatial_order=2)
    K_g, _, is_g = Ghost.apply_ghost_neumann(K_c, p_c, v_c, L_p, bc_c, cl_c.normals, spatial_order=2)
    K_csr = K_g.tocsr()
    fb_nodes = np.where((bc_c == 2) & (~is_g))[0]
    two_pt_rows = []
    for fi in fb_nodes:
        st, en = K_csr.indptr[fi], K_csr.indptr[fi + 1]
        cols = K_csr.indices[st:en]
        if len(cols) == 2:
            nb = int([cc for cc in cols if cc != fi][0])
            dx = float(p_c[nb, 0] - p_c[fi, 0])
            dy = float(p_c[nb, 1] - p_c[fi, 1])
            dist = float(np.hypot(dx, dy))
            cos_th = float(-(dx * cl_c.normals[fi, 0] + dy * cl_c.normals[fi, 1]) / dist)
            two_pt_rows.append(
                {
                    "node": int(fi),
                    "dist": dist,
                    "cos_theta": cos_th,
                    "clamped": bool(cos_th < 0.5),
                }
            )
    cat_summary = {
        "n_fallback": int(len(fb_nodes)),
        "n_two_point": int(len(two_pt_rows)),
        "n_clamped": int(sum(1 for r in two_pt_rows if r["clamped"])),
        "min_cos_theta": float(min(r["cos_theta"] for r in two_pt_rows)),
        "worst_node_803": next(r for r in two_pt_rows if r["node"] == 803),
    }

    # Zirahuén pure Neumann normalized residuals & inter-pin difference
    pn_rows = []
    for s in [1, 2, 3, 4, 5]:
        cl = _load_fresh_cloud("Zirahuen", s)
        p = cl.p
        normals = Normals.estimate_cloud_normals(p)
        x, y = p[:, 0], p[:, 1]
        u_ex = np.cos(np.pi * x) * np.cos(np.pi * y)
        u_ex_c = u_ex - np.mean(u_ex)
        b = -2.0 * np.pi**2 * np.cos(np.pi * x) * np.cos(np.pi * y)
        g_vals = -np.pi * (
            normals[:, 0] * np.sin(np.pi * x) * np.cos(np.pi * y)
            + normals[:, 1] * np.cos(np.pi * x) * np.sin(np.pi * y)
        )
        bc = np.where(p[:, 2] == 0, 0, 2)
        K_sp, vec = Gammas.assemble_operator_matrix(p, L_p, _NVEC, spatial_order=2)
        K_gn, c_neu, is_gn = Gammas.apply_ghost_neumann(K_sp, p, vec, L_p, bc, normals, spatial_order=2)
        b = b - c_neu * g_vals
        fb = (bc == 2) & (~is_gn)
        b[fb] = g_vals[fb]
        K_gn_csr = K_gn.tocsr()
        inn = np.where(p[:, 2] == 0)[0]
        cx, cy = float(np.mean(x[inn])), float(np.mean(y[inn]))
        pin_c = int(inn[int(np.argmin((x[inn] - cx) ** 2 + (y[inn] - cy) ** 2))])
        sols = {}
        for name, pin in [("pin0", 0), ("cent", pin_c)]:
            A = K_gn_csr.tolil()
            A.rows[pin] = [pin]
            A.data[pin] = [1.0]
            rhs = b.copy()
            rhs[pin] = 0.0
            u = spsolve(A.tocsc(), rhs)
            u_c = u - np.mean(u)
            res_raw = float(abs(K_gn_csr.getrow(pin).dot(u)[0] - b[pin]))
            res_norm = res_raw / max(float(abs(K_gn_csr[pin, pin])), 1e-30)
            sols[name] = {
                "u_c": u_c,
                "rmse": float(np.sqrt(np.mean((u_c - u_ex_c) ** 2))),
                "raw_residual": res_raw,
                "diag_norm_residual": res_norm,
            }
        diff = sols["pin0"]["u_c"] - sols["cent"]["u_c"]
        pn_rows.append(
            {
                "scale": s,
                "m": int(len(p)),
                "pin0_rmse": sols["pin0"]["rmse"],
                "pin0_raw_res": sols["pin0"]["raw_residual"],
                "pin0_norm_res": sols["pin0"]["diag_norm_residual"],
                "cent_rmse": sols["cent"]["rmse"],
                "cent_raw_res": sols["cent"]["raw_residual"],
                "cent_norm_res": sols["cent"]["diag_norm_residual"],
                "pin_diff_rms": float(np.sqrt(np.mean(diff**2))),
                "pin_diff_linf": float(np.max(np.abs(diff))),
            }
        )

    # 1D moving-boundary cancellation verification (Remark 3)
    mb_rows = []
    for N in [32, 64, 128]:
        h = 1.0 / N
        xi = np.arange(1, N, dtype=np.float64) * h
        v = xi**2
        main_d = np.full(N - 1, 3.0)
        off_d = np.full(N - 2, -1.0)
        R_inv = np.diag(main_d) + np.diag(off_d, 1) + np.diag(off_d, -1)
        R = np.linalg.inv(R_inv)
        e_last = np.zeros(N - 1)
        e_last[-1] = 1.0
        d = R @ e_last
        D = np.eye(N - 1) - R
        D2d = D @ (D @ d)
        D3v = D @ (D @ (D @ v))
        delta_v = -D3v + D2d
        mb_rows.append(
            {
                "N": N,
                "norm_D2d_inf": float(np.max(np.abs(D2d))),
                "norm_D3v_inf": float(np.max(np.abs(D3v))),
                "norm_delta_v_inf": float(np.max(np.abs(delta_v))),
                "ratio_over_h2": float(np.max(np.abs(delta_v)) / (h**2)),
            }
        )

    # Merged 180-regression counts (CPU sparse LU, O2, replacing Perturbation with corrected CSV)
    df_o2 = df_arch[(df_arch["spatial_order"] == 2) & (df_arch["problem"] != "Perturbation")].copy()
    df_p = pd.read_csv(_PERT_CORR)
    df_m = pd.concat([df_o2, df_p], ignore_index=True, sort=False)
    df_lu = df_m[(df_m["config_id"] == "o2_spsolve") & (df_m["device"] == "cpu")]
    slopes_lt2 = 0
    any_rise = 0
    all_slopes = []
    for (_, _), grp in df_lu.groupby(["problem", "lake"]):
        g = grp.sort_values("scale")
        p_val = compute_convergence_order(g["empirical_h"].tolist(), g["rmse"].tolist())
        all_slopes.append(p_val)
        if p_val < 2.0:
            slopes_lt2 += 1
        if bool(np.any(np.diff(g["rmse"].to_numpy()) > 0.0)):
            any_rise += 1
    assert slopes_lt2 == 21 and any_rise == 23
    return {
        "catemaco_s5_tip": cat_summary,
        "pure_neumann_zirahuen": pn_rows,
        "moving_boundary_1d_cancellation": mb_rows,
        "merged_o2_lu_counts": {
            "n_regressions": len(all_slopes),
            "median_p_1_5": float(np.median(all_slopes)),
            "mean_p_1_5": float(np.mean(all_slopes)),
            "std_p_1_5": float(np.std(all_slopes, ddof=1)),
            "n_slopes_lt2": slopes_lt2,
            "n_any_rise": any_rise,
        },
    }


def run_wave_audit_stats(df_arch: pd.DataFrame) -> Dict[str, Any]:
    """
    Collect live Scale 5 CPU filter stage iterations, 510-row wave benchmark
    paired accuracy/timing statistics, and the fixed-cloud scalar limit check.

    Parameters
    ----------
    df_arch : pandas.DataFrame
        Frozen v0.13.3 benchmark archive table.

    Returns
    -------
    out : dict
        Live filter stage stats, archived paired ratios/counts, and scalar limit check.
    """
    print("[G] Live Scale 5 filter stages, 510-row wave stats, and scalar limit...")
    # 1. Live Scale 5 CPU direct-main-solve filter stages (exact rhs w_cur, warm start x0=w_cur)
    c = float(np.sqrt(0.5))
    L_w = np.array([0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], dtype=float)
    live_stages: Dict[str, Any] = {}
    for lake, n_steps in [("Ness", 20), ("Zirahuen", 15)]:
        cl = _load_fresh_cloud(lake, 5)
        p = cl.p
        m = int(len(p))
        inn = np.where(p[:, 2] == 0)[0]
        is_diri = p[:, 2] != 0
        is_pde = ~is_diri
        arch = df_arch[
            (df_arch["problem"] == "Wave")
            & (df_arch["lake"] == lake)
            & (df_arch["scale"] == 5)
            & (df_arch["spatial_order"] == 2)
            & (df_arch["config_id"] == "o2_spsolve")
            & (df_arch["device"] == "cpu")
        ].iloc[0]
        dt = float(arch["dt"])
        K_sp, _ = Gammas.assemble_operator_matrix(p, L_w, _NVEC, symmetric=False, spatial_order=2)
        _, h_avg = compute_node_spacing(p)
        tau_f = float(h_avg) ** 2 / (c**2)
        tau_K_inf = float(tau_f * np.max(np.abs(K_sp[inn][:, inn]).sum(axis=1)))
        A_nw = (
            diags(is_pde.astype(float)) @ (eye(m) - 0.25 * (dt**2) * K_sp)
            + diags(is_diri.astype(float))
        ).tocsc()
        A_f = (
            diags(is_pde.astype(float)) @ (eye(m) - tau_f * K_sp)
            + diags(is_diri.astype(float))
        ).tocsr()
        lu_nw = splu(A_nw)
        sin_xy = np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1])
        lake_res: Dict[str, Any] = {
            "m": m,
            "h_avg": float(h_avg),
            "dt": dt,
            "tau_f_K_inf": tau_K_inf,
            "n_steps": n_steps,
            "n_stages": 3 * n_steps,
        }
        for label, tol in [("tol_1e-10", 1e-10), ("tol_1e-9", 1e-9)]:
            ls = LinearSystemSolver(
                A_f,
                method="bicgstab",
                preconditioner="jacobi",
                device="cpu",
                tol=tol,
                max_iter=200,
                verbose=False,
                allow_parallel_spmv=False,
            )
            u_cur = sin_xy.copy()
            v_cur = np.zeros(m, dtype=np.float64)
            a_cur = K_sp.dot(u_cur)
            a_cur[is_diri] = 0.0
            its: List[int] = []
            max_rel_res = 0.0
            all_ok = True
            for k in range(1, n_steps + 1):
                t_k = k * dt
                u_pred = u_cur + dt * v_cur + 0.25 * (dt**2) * a_cur
                v_pred = v_cur + 0.5 * dt * a_cur
                rhs = np.zeros(m, dtype=np.float64)
                rhs[is_pde] = u_pred[is_pde]
                rhs[is_diri] = np.cos(np.pi * t_k) * sin_xy[is_diri]
                u_new = lu_nw.solve(rhs)
                a_new = np.zeros(m, dtype=np.float64)
                a_new[is_pde] = 4.0 * (u_new[is_pde] - u_pred[is_pde]) / (dt**2)
                v_new = v_pred + 0.5 * dt * a_new
                v_diri_k = -np.pi * np.sin(np.pi * t_k) * sin_xy[is_diri]
                v_new[is_diri] = v_diri_k
                w_cur = v_new.copy()
                ws = []
                for _st in range(3):
                    rhs_f = np.zeros(m, dtype=np.float64)
                    rhs_f[is_pde] = w_cur[is_pde]
                    rhs_f[is_diri] = v_diri_k
                    w_sol, f_ok, n_it = ls.solve(rhs_f, x0=w_cur)
                    r = float(np.linalg.norm(rhs_f - A_f.dot(w_sol)) / max(np.linalg.norm(rhs_f), 1e-30))
                    its.append(int(n_it))
                    max_rel_res = max(max_rel_res, r)
                    all_ok = all_ok and bool(f_ok)
                    w_cur = w_sol
                    ws.append(w_cur)
                v_new = 3.0 * ws[0] - 3.0 * ws[1] + ws[2]
                v_new[is_diri] = v_diri_k
                a_new = K_sp.dot(u_new)
                a_new[is_diri] = 0.0
                u_cur, v_cur, a_cur = u_new, v_new, a_new
            lake_res[label] = {
                "it_min": int(min(its)),
                "it_med": float(np.median(its)),
                "it_max": int(max(its)),
                "max_full_rel_res": max_rel_res,
                "all_ok": all_ok,
            }
            print(
                f"  Live filter {lake:8s} ({3*n_steps} stages, {label}): "
                f"it={min(its)}-{max(its)} (med {np.median(its):.1f}), "
                f"max_res={max_rel_res:.2e}, ok={all_ok}"
            )
        live_stages[lake] = lake_res

    # 2. Exact 510-row wave benchmark stats (paired error ratios, speedups, slopes, rises)
    w = df_arch[(df_arch["spatial_order"] == 2) & (df_arch["problem"].isin(["Wave", "Wave_Neumann"]))].copy()
    n_rows = int(len(w))
    n_combos = int(w[["problem", "lake", "scale"]].drop_duplicates().shape[0])
    paired_stats: Dict[str, Any] = {}
    slope_stats: Dict[str, Any] = {}
    for prob in ["Wave", "Wave_Neumann"]:
        wp = w[w["problem"] == prob]
        lu5 = wp[(wp["scale"] == 5) & (wp["config_id"] == "o2_spsolve") & (wp["device"] == "cpu")].set_index("lake")
        amg5 = wp[(wp["scale"] == 5) & (wp["config_id"] == "o2_amg") & (wp["device"] == "cpu")].set_index("lake")
        cu5 = wp[(wp["scale"] == 5) & (wp["config_id"] == "o2_amg") & (wp["device"] == "cuda")].set_index("lake")
        err_cu_lu = cu5["rmse"] / lu5["rmse"]
        err_amg_lu = amg5["rmse"] / lu5["rmse"]
        sp_lu_cu = lu5["compute_time_s"] / cu5["compute_time_s"]
        sp_amg_cu = amg5["compute_time_s"] / cu5["compute_time_s"]
        lk_max_err = str(err_cu_lu.idxmax())
        lk_max_sp = str(sp_lu_cu.idxmax())
        lk_max_sp_amg = str(sp_amg_cu.idxmax())
        entry: Dict[str, Any] = {
            "cu_over_lu_err_med": float(err_cu_lu.median()),
            "cu_over_lu_err_max": float(err_cu_lu.max()),
            "cu_over_lu_err_max_lake": lk_max_err,
            "cu_over_lu_err_max_cuda_rmse": float(cu5.loc[lk_max_err, "rmse"]),
            "cu_over_lu_err_max_lu_rmse": float(lu5.loc[lk_max_err, "rmse"]),
            "cu_over_lu_err_gt2_count": int((err_cu_lu > 2.0).sum()),
            "amg_over_lu_err_med": float(err_amg_lu.median()),
            "amg_over_lu_err_max": float(err_amg_lu.max()),
            "lu_over_cu_time_med": float(sp_lu_cu.median()),
            "lu_over_cu_time_max": float(sp_lu_cu.max()),
            "lu_over_cu_time_max_lake": lk_max_sp,
            "amg_over_cu_time_med": float(sp_amg_cu.median()),
            "amg_over_cu_time_max": float(sp_amg_cu.max()),
            "amg_over_cu_time_max_lake": lk_max_sp_amg,
        }
        if prob == "Wave" and "Chapala" in cu5.index:
            entry["chapala_cuda_rmse"] = float(cu5.loc["Chapala", "rmse"])
            entry["chapala_lu_rmse"] = float(lu5.loc["Chapala", "rmse"])
        paired_stats[prob] = entry

        lu_all = wp[(wp["config_id"] == "o2_spsolve") & (wp["device"] == "cpu")]
        p15_list, p35_list = [], []
        n_lakes_rise = 0
        n_total_rises = 0
        rise_details = {}
        cat_info = {}
        for lk, grp in lu_all.groupby("lake"):
            g = grp.sort_values("scale")
            hs = g["empirical_h"].tolist()
            es = g["rmse"].tolist()
            p15 = float(compute_convergence_order(hs, es))
            g3 = g[g["scale"].isin([3, 4, 5])]
            p35 = float(compute_convergence_order(g3["empirical_h"].tolist(), g3["rmse"].tolist()))
            p15_list.append(p15)
            p35_list.append(p35)
            n_r = int(np.sum(np.diff(np.asarray(es)) > 0.0))
            if n_r > 0:
                n_lakes_rise += 1
                n_total_rises += n_r
                rise_details[str(lk)] = n_r
            if lk == "Catemaco":
                cat_info = {"p_1_5": p15, "p_3_5": p35, "n_rises": n_r}
        slope_stats[prob] = {
            "p_1_5_med": float(np.median(p15_list)),
            "p_3_5_med": float(np.median(p35_list)),
            "n_p_1_5_lt2": int(sum(1 for v in p15_list if v < 2.0)),
            "n_p_3_5_lt2": int(sum(1 for v in p35_list if v < 2.0)),
            "n_lakes_with_rise": n_lakes_rise,
            "n_total_rises": n_total_rises,
            "rise_details": rise_details,
            "catemaco": cat_info,
        }
        print(
            f"  {prob:12s}: cu/lu err med={entry['cu_over_lu_err_med']:.3f} max={entry['cu_over_lu_err_max']:.3f} "
            f"({lk_max_err}, >2: {entry['cu_over_lu_err_gt2_count']}), "
            f"p15<2={slope_stats[prob]['n_p_1_5_lt2']}, p35<2={slope_stats[prob]['n_p_3_5_lt2']}, "
            f"rises={n_total_rises} in {n_lakes_rise} lakes"
        )

    # 3. Fixed-cloud scalar non-convergence check: K=-1, tau_f=1, X0=(1,0), T=1, N=10000
    N_sc = 10000
    dt_sc = 1.0 / N_sc
    f_sc = 1.0 - (1.0 / 2.0) ** 3  # 7/8
    y_sc = -0.25 * (dt_sc**2)
    G_sc = np.array(
        [[1.0 + y_sc, dt_sc], [-f_sc * dt_sc, f_sc * (1.0 + y_sc)]], dtype=np.float64
    ) / (1.0 - y_sc)
    x_sc = np.array([1.0, 0.0], dtype=np.float64)
    for _ in range(N_sc):
        x_sc = G_sc @ x_sc
    scalar_limit = {
        "N": N_sc,
        "f": f_sc,
        "u_final": float(x_sc[0]),
        "v_final": float(x_sc[1]),
        "exact_u": float(np.cos(1.0)),
        "exact_v": float(-np.sin(1.0)),
    }
    print(
        f"  Scalar fixed-cloud N={N_sc}: ({x_sc[0]:.6f}, {x_sc[1]:.7f}) "
        f"vs ({np.cos(1.0):.6f}, {-np.sin(1.0):.6f})"
    )
    return {
        "n_wave_rows": n_rows,
        "n_unique_combinations": n_combos,
        "live_filter_stages_s5": live_stages,
        "paired_s5_stats": paired_stats,
        "slope_and_rise_stats": slope_stats,
        "fixed_cloud_scalar_limit": scalar_limit,
    }


def main() -> None:
    """Run focused spectral, backend, and boundary verification diagnostics."""
    parser = argparse.ArgumentParser(
        description="Run focused spectral, backend, and boundary verification diagnostics."
    )
    parser.add_argument(
        "--npz-out",
        type=str,
        default=None,
        help="Optional output path for clean Lake Ness S3 energy trace NPZ.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["ness", "backend", "schur", "s5_controls", "s4_mixed", "misc", "wave_audit"],
        default=None,
        help="Run only selected diagnostic sections and update existing JSON.",
    )
    args = parser.parse_args()
    npz_path = Path(args.npz_out) if args.npz_out else None

    t0 = time.perf_counter()
    df_arch = pd.read_csv(_HIST_V0133)
    if args.only and _OUT_JSON.exists():
        results = json.loads(_OUT_JSON.read_text(encoding="utf-8"))
        selected = set(args.only)
    else:
        results = {
            "metadata": {
                "archive_csv": str(_HIST_V0133.relative_to(_RESEARCH_DIR)),
                "perturbation_corrected_csv": str(_PERT_CORR.relative_to(_RESEARCH_DIR)),
                "nvec": _NVEC,
                "cfl": _CFL,
                "benchmark_tol": _BENCH_TOL,
            }
        }
        selected = {"ness", "backend", "schur", "s5_controls", "s4_mixed", "misc", "wave_audit"}

    if "ness" in selected:
        results["ness_s3_reconciliation"] = run_ness_s3_reconciliation(npz_path)
    if "backend" in selected:
        results["backend_field_comparisons"] = run_backend_field_comparisons(df_arch)
    if "schur" in selected:
        results["schur_interval_certification"] = run_schur_interval_certification(df_arch)
    if "s5_controls" in selected or "s4_mixed" in selected:
        prev = results.get("fresh_wave_controls", {})
        ctrl = run_fresh_wave_controls(
            df_arch,
            run_s5=("s5_controls" in selected),
            run_s4=("s4_mixed" in selected),
        )
        if "s5_controls" in selected:
            prev["wave_s5_6lakes"] = ctrl["wave_s5_6lakes"]
        if "s4_mixed" in selected:
            prev["wave_neumann_s4"] = ctrl["wave_neumann_s4"]
        results["fresh_wave_controls"] = prev
    if "misc" in selected:
        results["catemaco_pure_neumann_misc"] = run_catemaco_pure_neumann_and_misc(df_arch)
    if "wave_audit" in selected:
        results["wave_audit_stats"] = run_wave_audit_stats(df_arch)

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    _OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DONE in {results['elapsed_seconds']:.1f}s -> {_OUT_JSON}")


if __name__ == "__main__":
    main()
