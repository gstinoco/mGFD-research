"""
codes.run_boundary_studies - Boundary Discretization and Normal-Estimation Studies

Overview:
    Executes controlled verification experiments for Neumann boundary treatment
    and boundary normal estimation on unstructured 2D point clouds:
      1. Fixed single-trial unguarded ghost elimination versus guarded search
         across 20 Scale 5 lakes (mixed Poisson).
      2. Strictly frozen-interior 2x2 factorial ablation (linear vs quadratic
         normals, algebraic flux vs ghost-node elimination) with interior
         row-difference counts across 20 Scale 5 lakes.
      3. Pooled versus separated KD-tree boundary normal estimation on multiply
         connected lake clouds and smooth concentric annuli (including narrow
         gaps where pooled four-neighbor queries cross walls).
      4. Full-census Scale 5 ghost-row pivot, star, offset, and degree statistics
         plus degree-2 interior fallback moment residuals.
      5. Lake Catemaco Scale 5 RHS-replacement causal diagnostic isolating the
         10 fallback rows (and separately the 5 two-point ray rows).
      6. Extended pure Neumann pinning audit on Lake Zirahuen (raw residuals for
         both node-0 and centroid pins, plus left-null compatibility check).
      7. Transient step-count metadata, late-scale slope spreads, Scale 1
         fallback counts, Mixed Heat dt-halving control, and pointwise
         cross-backend field differences.
      8. Separate x^2 and y^2 operator moment checks for singular perturbation.

    Outputs:
        - ``results/metrics/study_boundary_ablation.json``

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
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import LinearOperator, eigs, norm as spnorm, splu, spsolve
from scipy.spatial import cKDTree

_CODES_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _CODES_DIR.parent
_MANIFEST = json.loads((_RESEARCH_DIR / "data/manifest.json").read_text(encoding="utf-8"))
_HIST_V0133 = _RESEARCH_DIR / "results/history/v0.13.3/benchmark_results.csv"
_PERT_CORR = _RESEARCH_DIR / "results/metrics/perturbation_corrected_o2.csv"
_OUT_JSON = _RESEARCH_DIR / "results/metrics/study_boundary_ablation.json"
_NVEC = 16

if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

from codes.metrics import compute_error_metrics  # noqa: E402
from codes.problems import build_problem  # noqa: E402
from mGFD import Cloud, Solver  # noqa: E402
import mGFD.spatial.gammas as Gammas  # noqa: E402
import mGFD.spatial.ghost as Ghost  # noqa: E402
import mGFD.spatial.normals as Normals  # noqa: E402
import mGFD.spatial.stencils as Stencils  # noqa: E402
from mGFD.solvers.linear_solvers import LinearSystemSolver  # noqa: E402
from mGFD.spatial.neighbors import compute_node_spacing  # noqa: E402


def _load_fresh_cloud(lake: str, scale: int) -> Cloud:
    """
    Load a fresh uncached ``Cloud`` instance from the dataset manifest.

    Parameters
    ----------
    lake : str
        Lake name key in ``data/manifest.json``.
    scale : int
        Refinement scale index in ``{1, 2, 3, 4, 5}``.

    Returns
    -------
    cloud : Cloud
        New ``Cloud`` instance with no cached neighbor table.
    """
    rel = _MANIFEST["lakes"][lake]["scales"][str(scale)]["cloud_csv"]
    return Cloud.from_file(str(_RESEARCH_DIR / rel))


def _mixed_poisson_setup(p: np.ndarray, normals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Build standard mixed Poisson boundary flags, exact field, source, and Neumann data.

    Parameters
    ----------
    p : ndarray of float, shape (m, 3)
        Point cloud coordinates and flags.
    normals : ndarray of float, shape (m, 2)
        Outward unit normal vectors.

    Returns
    -------
    bc_types : ndarray of int32, shape (m,)
        Node tags (0 interior, 1 Dirichlet, 2 Neumann).
    u_ex : ndarray of float, shape (m,)
        Analytical solution field.
    f_src : ndarray of float, shape (m,)
        Right-hand side forcing field.
    g_n : ndarray of float, shape (m,)
        Outward normal derivative evaluated with ``normals``.
    y_med : float
        Median boundary ordinate defining the mixed split.
    """
    b_mask = p[:, 2] != 0
    y_med = float(np.median(p[b_mask, 1]))
    bc_types = np.zeros(len(p), dtype=np.int32)
    bc_types[b_mask & (p[:, 1] >= y_med)] = 1
    bc_types[b_mask & (p[:, 1] < y_med)] = 2
    u_ex = 2.0 * np.exp(2.0 * p[:, 0] + p[:, 1])
    f_src = 10.0 * np.exp(2.0 * p[:, 0] + p[:, 1])
    g_n = (2.0 * normals[:, 0] + normals[:, 1]) * u_ex
    return bc_types, u_ex, f_src, g_n, y_med


def _estimate_linear_pca_normals_single_tree(
    p: np.ndarray, k_b: int = 4, k_int: int = 6
) -> np.ndarray:
    """
    Estimate baseline linear PCA outward normals using a single combined boundary tree.

    Parameters
    ----------
    p : ndarray of float, shape (m, 3)
        Point cloud coordinates and boundary flags.
    k_b : int, default=4
        Number of neighboring boundary nodes used in local covariance PCA.
    k_int : int, default=6
        Number of closest interior nodes averaged for the orientation witness.

    Returns
    -------
    normals : ndarray of float, shape (m, 2)
        Unit outward normals (zero on interior nodes).
    """
    m = p.shape[0]
    normals = np.zeros((m, 2), dtype=np.float64)
    boun_idx = np.where((p[:, 2] == 1) | (p[:, 2] == 2))[0]
    inne_idx = np.where(p[:, 2] == 0)[0]
    if len(boun_idx) == 0:
        return normals
    b_coords = p[boun_idx, :2]
    i_coords = p[inne_idx, :2]
    t_b = cKDTree(b_coords)
    t_i = cKDTree(i_coords)
    _, nb_b = t_b.query(b_coords, k=min(len(boun_idx), k_b + 1))
    _, nb_i = t_i.query(b_coords, k=min(len(inne_idx), k_int))
    if nb_b.ndim == 1:
        nb_b = nb_b[:, None]
    if nb_i.ndim == 1:
        nb_i = nb_i[:, None]
    for row, gi in enumerate(boun_idx):
        pts = b_coords[nb_b[row, 1:]]
        mu = np.mean(pts, axis=0)
        C = (pts - mu).T @ (pts - mu) / max(len(pts), 1)
        _, eigvecs = np.linalg.eigh(C)
        v = eigvecs[:, 0]
        vn = float(np.hypot(v[0], v[1]))
        v = v / vn if vn > 1e-14 else np.array([1.0, 0.0])
        c_int = np.mean(i_coords[nb_i[row]], axis=0)
        if np.dot(p[gi, :2] - c_int, v) < 0.0:
            v = -v
        normals[gi] = v
    return normals


def _estimate_linear_pca_normals_about_pi(
    p: np.ndarray, k_b: int = 4, n_interior_neighbors: int = 6
) -> np.ndarray:
    """
    Estimate linear PCA outward normals centered at ``p_i`` on separated boundary trees.

    Matches the initial frame of Eq. (12) (``sum (p_k - p_i)(p_k - p_i)^T``) and the
    same outward orientation rule as ``mGFD.spatial.normals.estimate_cloud_normals``,
    with quadratic tangent rotation disabled.

    Parameters
    ----------
    p : ndarray of float, shape (m, 3)
        Point cloud coordinates and boundary flags.
    k_b : int, default=4
        Number of neighboring boundary nodes queried per point.
    n_interior_neighbors : int, default=6
        Upper bound controlling interior orientation witness count.

    Returns
    -------
    normals : ndarray of float, shape (m, 2)
        Unit outward normals (zero on interior nodes).
    """
    m = p.shape[0]
    normals = np.zeros((m, 2), dtype=np.float64)
    boun_idx = np.where((p[:, 2] == 1) | (p[:, 2] == 2))[0].astype(np.int64)
    inne_idx = np.where(p[:, 2] == 0)[0]
    if len(boun_idx) == 0:
        return normals

    boun_coords = p[boun_idx, :2]
    has_interior = len(inne_idx) > 0
    if has_interior:
        i_coords = p[inne_idx, :2]
        t_i = cKDTree(i_coords)
        k_in = min(len(inne_idx), max(1, min(3, n_interior_neighbors)))
        _, in_raw = t_i.query(boun_coords, k=k_in)
        in_all = Normals._as_2d_index(in_raw, len(boun_idx))
        center_xy = np.zeros(2, dtype=np.float64)
    else:
        i_coords = np.zeros((1, 2), dtype=np.float64)
        in_all = np.zeros((len(boun_idx), 1), dtype=np.int64)
        center_xy = np.mean(boun_coords, axis=0)

    boun_pos = np.full(m, -1, dtype=np.int64)
    boun_pos[boun_idx] = np.arange(len(boun_idx), dtype=np.int64)

    groups: List[Tuple[np.ndarray, np.ndarray]] = []
    handled = np.zeros(len(boun_idx), dtype=bool)
    for fv in (1.0, 2.0):
        sub = np.where(p[:, 2] == fv)[0].astype(np.int64)
        if len(sub) >= 3:
            groups.append((sub, p[sub, :2]))
            handled[boun_pos[sub]] = True
    if not np.all(handled):
        rem_global = boun_idx[~handled]
        groups.append((rem_global, boun_coords))

    for sub_idx, src_coords in groups:
        tb = cKDTree(src_coords)
        kq = min(len(src_coords), max(2, k_b + 1))
        _, nb_raw = tb.query(p[sub_idx, :2], k=kq)
        nb_all = Normals._as_2d_index(nb_raw, len(sub_idx))
        for row, gi in enumerate(sub_idx):
            pi = p[gi, :2]
            nbr_loc = nb_all[row, 1:]
            d = src_coords[nbr_loc] - pi
            C = d.T @ d
            _, eigvecs = np.linalg.eigh(C)
            v = eigvecs[:, 0]
            vn = float(np.hypot(v[0], v[1]))
            v = v / vn if vn > 1e-14 else np.array([1.0, 0.0])
            bp = int(boun_pos[gi])
            if has_interior:
                v1 = i_coords[int(in_all[bp, 0])] - pi
                d1 = float(np.hypot(v1[0], v1[1]))
                if d1 > 1e-12 and abs(float(np.dot(v, v1))) / d1 >= 0.15:
                    vin = v1
                else:
                    vin = np.mean(i_coords[in_all[bp]], axis=0) - pi
            else:
                vin = center_xy - pi
            if float(np.dot(v, vin)) > 0.0:
                v = -v
            normals[gi] = v
    return normals


def _estimate_quad_normals_pooled(
    p: np.ndarray, n_boundary_neighbors: int = 4, n_interior_neighbors: int = 6
) -> Tuple[np.ndarray, int, int]:
    """
    Estimate quadratic-refined normals using one pooled KD-tree over all boundary tags.

    Uses the exact same corner, quadratic fit, orientation witness, and coherence
    kernels as ``mGFD.spatial.normals.estimate_cloud_normals``, differing only by
    pooling outer (``flag=1``) and island (``flag=2``) nodes in one search tree.

    Parameters
    ----------
    p : ndarray of float, shape (m, 3)
        Point cloud coordinates and boundary flags.
    n_boundary_neighbors : int, default=4
        Number of neighboring boundary nodes queried per point.
    n_interior_neighbors : int, default=6
        Upper bound controlling interior orientation witness count.

    Returns
    -------
    normals : ndarray of float, shape (m, 2)
        Unit outward normals computed from the pooled boundary tree.
    cross_queries : int
        Number of boundary nodes whose 4 nearest boundary neighbors cross tags.
    coherence_flips : int
        Number of isolated normal reversals applied by the coherence pass.
    """
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    m = p_arr.shape[0]
    normals = np.zeros((m, 2), dtype=np.float64)
    boun_idx = np.where((p_arr[:, 2] == 1) | (p_arr[:, 2] == 2))[0].astype(np.int64)
    inne_idx = np.where(p_arr[:, 2] == 0)[0]
    if len(boun_idx) == 0:
        return normals, 0, 0

    boun_coords = np.ascontiguousarray(p_arr[boun_idx, :2])
    tree_boun_all = cKDTree(boun_coords)
    k_b = min(len(boun_coords), max(2, n_boundary_neighbors + 1))
    k_query = max(k_b, 3) if len(boun_coords) >= 4 else k_b
    w_sub = -1 if len(boun_idx) >= 2000 else 1
    _, b_raw = tree_boun_all.query(boun_coords, k=k_query, workers=w_sub)
    b_all = Normals._as_2d_index(b_raw, len(boun_idx))

    # Count boundary nodes whose k_b-1 neighbors contain a different flag
    b_flags = p_arr[boun_idx, 2]
    nb_flags = b_flags[b_all[:, 1:k_b]]
    cross_queries = int(np.sum(np.any(nb_flags != b_flags[:, None], axis=1)))

    has_interior = len(inne_idx) > 0
    if has_interior:
        inne_coords = np.ascontiguousarray(p_arr[inne_idx, :2])
        tree_inne = cKDTree(inne_coords)
        k_in = min(len(inne_idx), max(1, min(3, n_interior_neighbors)))
        w_in = -1 if len(boun_idx) >= 2000 else 1
        _, in_all_raw = tree_inne.query(boun_coords, k=k_in, workers=w_in)
        in_all_idx = Normals._as_2d_index(in_all_raw, len(boun_idx))
        center_x = 0.0
        center_y = 0.0
    else:
        inne_coords = np.zeros((1, 2), dtype=np.float64)
        in_all_idx = np.zeros((len(boun_idx), 1), dtype=np.int64)
        center_x = float(np.mean(boun_coords[:, 0]))
        center_y = float(np.mean(boun_coords[:, 1]))

    Normals._compute_normals_group_jit(
        p_arr,
        boun_idx,
        boun_coords,
        np.ascontiguousarray(b_all[:, :k_b]),
        has_interior,
        inne_coords,
        np.ascontiguousarray(in_all_idx),
        center_x,
        center_y,
        normals,
    )

    coh_flips = 0
    if has_interior and len(boun_idx) >= 4:
        snap = normals[boun_idx].copy()
        Normals._coherence_pass_jit(
            p_arr,
            boun_idx,
            b_all,
            inne_coords,
            np.ascontiguousarray(in_all_idx[:, 0]),
            normals,
        )
        coh_flips = int(np.sum(np.sum(snap * normals[boun_idx], axis=1) < 0.0))

    return normals, cross_queries, coh_flips


def _build_inward_candidate_stars(
    p: np.ndarray,
    neu_idx: np.ndarray,
    normals: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Reproduce the exact candidate star lists and reference offsets of ``ghost.py``.

    Parameters
    ----------
    p : ndarray of float, shape (m, 3)
        Point cloud coordinates and boundary flags.
    neu_idx : ndarray of int, shape (n_neu,)
        Global indices of Neumann nodes.
    normals : ndarray of float, shape (m, 2)
        Unit outward normal vectors.

    Returns
    -------
    stars : list of dict
        Per-Neumann-node dictionary holding ``S_bal``, ``S_int``, ``S_loc``,
        ``h_base``, and ``h_loc``.
    """
    m = p.shape[0]
    int_idx = np.where(p[:, 2] == 0)[0].astype(np.int64)
    bnd_idx = np.where(p[:, 2] != 0)[0].astype(np.int64)
    neu_coords = np.ascontiguousarray(p[neu_idx, :2])
    n_neu = len(neu_idx)

    tree_int = cKDTree(p[int_idx, :2])
    tree_bnd = cKDTree(p[bnd_idx, :2])
    tree_all = cKDTree(p[:, :2])

    k_q = min(36, len(int_idx))
    k_b = min(25, len(bnd_idx))
    k_a = min(15, m)
    kd_w = -1 if n_neu >= 2000 else 1

    raw_int_all = int_idx[Ghost._as_2d_index(tree_int.query(neu_coords, k=k_q, workers=kd_w)[1], n_neu)]
    raw_bnd_all = bnd_idx[Ghost._as_2d_index(tree_bnd.query(neu_coords, k=k_b, workers=kd_w)[1], n_neu)]
    raw_all_all = Ghost._as_2d_index(tree_all.query(neu_coords, k=k_a, workers=kd_w)[1], n_neu)

    out: List[Dict[str, Any]] = []
    for k_idx, i in enumerate(neu_idx):
        px, py = float(p[i, 0]), float(p[i, 1])
        nx, ny = float(normals[i, 0]), float(normals[i, 1])

        inw_ids, inw_d, raw_d = [], [], []
        for j in range(k_q):
            nid = int(raw_int_all[k_idx, j])
            dx = float(p[nid, 0]) - px
            dy = float(p[nid, 1]) - py
            dj = math.hypot(dx, dy)
            raw_d.append(dj)
            if dx * nx + dy * ny <= 0.35 * dj:
                inw_ids.append(nid)
                inw_d.append(dj)

        if len(inw_ids) >= 10:
            n_int = min(24, len(inw_ids))
            nbrs_int = np.asarray(inw_ids[:n_int], dtype=np.int64)
            d_int = np.asarray(inw_d[:n_int], dtype=np.float64)
        else:
            n_int = min(24, k_q)
            nbrs_int = np.asarray(raw_int_all[k_idx, :n_int], dtype=np.int64)
            d_int = np.asarray(raw_d[:n_int], dtype=np.float64)

        h_base = float(np.mean(d_int[: min(3, n_int)])) if n_int > 0 else 0.0

        # Balanced star
        tx, ty = -ny, nx
        picked_b: List[int] = []
        if k_b > 0 and h_base > 0.0:
            for sign in (1.0, -1.0):
                b1_id, b1_err = -1, 1e300
                b2_id, b2_err = -1, 1e300
                for j in range(k_b):
                    bid = int(raw_bnd_all[k_idx, j])
                    if bid == i:
                        continue
                    dxb = float(p[bid, 0]) - px
                    dyb = float(p[bid, 1]) - py
                    db = math.hypot(dxb, dyb)
                    if db < 0.45 * h_base or dxb * nx + dyb * ny > 0.5 * db:
                        continue
                    if sign * (dxb * tx + dyb * ty) <= 0.3 * db:
                        continue
                    e1 = abs(db - h_base)
                    if e1 < b1_err:
                        b1_err, b1_id = e1, bid
                    if db >= 1.5 * h_base:
                        e2 = abs(db - 2.0 * h_base)
                        if e2 < b2_err:
                            b2_err, b2_id = e2, bid
                if b1_id >= 0:
                    picked_b.append(b1_id)
                    if b2_id >= 0 and b2_id != b1_id:
                        picked_b.append(b2_id)

        if picked_b:
            cand_raw = np.concatenate([nbrs_int[: min(20, n_int)], np.asarray(picked_b, dtype=np.int64)])
            nbrs_bal, _, n_bal = Ghost._dedup_sort_by_dist_jit(p, px, py, cand_raw, len(cand_raw), 24)
            nbrs_bal = nbrs_bal[:n_bal]
        else:
            nbrs_bal = nbrs_int

        # Local tip star
        loc_list = list(nbrs_int[: min(12, n_int)])
        for j in range(k_a):
            aid = int(raw_all_all[k_idx, j])
            if aid != i:
                loc_list.append(aid)
        loc_raw = np.asarray(loc_list, dtype=np.int64)
        nbrs_loc, d_loc, n_loc = Ghost._dedup_sort_by_dist_jit(p, px, py, loc_raw, len(loc_raw), 20)
        nbrs_loc = nbrs_loc[:n_loc]
        if n_loc >= 4:
            h_loc = 0.5 * (float(d_loc[1]) + float(d_loc[2]))
        elif n_loc == 3:
            h_loc = float(d_loc[1])
        elif n_loc == 2:
            h_loc = 0.5 * (float(d_loc[0]) + float(d_loc[1]))
        elif n_loc == 1:
            h_loc = float(d_loc[0])
        else:
            h_loc = h_base

        out.append(
            {
                "i": int(i),
                "S_bal": nbrs_bal,
                "S_int": nbrs_int,
                "S_loc": nbrs_loc,
                "h_base": h_base,
                "h_loc": h_loc,
            }
        )
    return out


def _replace_rows_csr(K_base: csr_matrix, row_indices: np.ndarray, K_src: csr_matrix) -> csr_matrix:
    """
    Construct a CSR matrix equal to ``K_base`` except on rows listed in ``row_indices``.

    Parameters
    ----------
    K_base : scipy.sparse.csr_matrix
        Base sparse matrix whose untouched rows remain bitwise identical.
    row_indices : ndarray of int
        Global row indices to overwrite from ``K_src``.
    K_src : scipy.sparse.csr_matrix
        Source sparse matrix supplying replacement rows.

    Returns
    -------
    K_out : scipy.sparse.csr_matrix
        Combined sparse matrix.
    """
    lil = K_base.tolil()
    src = K_src.tocsr()
    for r in row_indices:
        s0, s1 = src.indptr[r], src.indptr[r + 1]
        lil.rows[r] = src.indices[s0:s1].tolist()
        lil.data[r] = src.data[s0:s1].tolist()
    return lil.tocsr()


def _count_row_diffs(K_a: csr_matrix, K_b: csr_matrix, rows: np.ndarray, rtol: float = 1e-13) -> int:
    """
    Count rows in ``rows`` where sparse matrices ``K_a`` and ``K_b`` differ.

    Parameters
    ----------
    K_a, K_b : scipy.sparse.csr_matrix
        Sparse matrices of identical shape.
    rows : ndarray of int
        Row indices to compare.
    rtol : float, default=1e-13
        Relative tolerance above which a row is counted as modified.

    Returns
    -------
    n_diff : int
        Number of differing rows.
    """
    diff = (K_a - K_b).tocsr()
    n_diff = 0
    for r in rows:
        s0, s1 = diff.indptr[r], diff.indptr[r + 1]
        if s1 > s0:
            rmax = float(np.max(np.abs(diff.data[s0:s1])))
            a0, a1 = K_a.indptr[r], K_a.indptr[r + 1]
            scale = float(np.max(np.abs(K_a.data[a0:a1]))) if a1 > a0 else 1.0
            if rmax > rtol * max(scale, 1.0):
                n_diff += 1
    return n_diff


def run_exp1_fixed_vs_guarded_ghost() -> Dict[str, Any]:
    """
    Compare fixed single-trial unguarded ghost placement against guarded search on 20 S5 lakes.

    Returns
    -------
    result : dict
        Summary medians, maxima, catastrophic counts, and per-lake RMSE table.
    """
    print("[1/8] Fixed unguarded single-trial ghost vs guarded search (20 S5 lakes)...")
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    for lake in sorted(_MANIFEST["lakes"].keys()):
        p = _load_fresh_cloud(lake, 5).p
        normals = Normals.estimate_cloud_normals(p)
        bc_types, u_ex, f_src, g_n, _ = _mixed_poisson_setup(p, normals)
        K_base, vec = Gammas.assemble_operator_matrix(p, L, _NVEC, symmetric=False, spatial_order=2)
        neu_idx = np.where(bc_types == 2)[0].astype(np.int64)
        stars = _build_inward_candidate_stars(p, neu_idx, normals)

        # Guarded production ghost elimination
        K_g, c_g, is_g = Ghost.apply_ghost_neumann(K_base, p, vec, L, bc_types, normals, spatial_order=2)
        is_fb = (bc_types == 2) & (~is_g)
        rhs_g = np.zeros(len(p), dtype=np.float64)
        rhs_g[bc_types == 0] = f_src[bc_types == 0]
        rhs_g[bc_types == 1] = u_ex[bc_types == 1]
        rhs_g[is_g] = f_src[is_g] - c_g[is_g] * g_n[is_g]
        rhs_g[is_fb] = g_n[is_fb]
        u_g = spsolve(K_g.tocsc(), rhs_g)
        rmse_guarded = float(np.sqrt(np.mean((u_g - u_ex) ** 2)))

        # Fixed single-trial unguarded ghost (deg 3 k=14, deg 2 k=9, S_int, d_ref)
        res_u: Dict[str, Any] = {}
        for deg, k_cap in [(3, 14), (2, 9)]:
            lil = K_base.tolil()
            rhs_u = np.zeros(len(p), dtype=np.float64)
            rhs_u[bc_types == 0] = f_src[bc_types == 0]
            rhs_u[bc_types == 1] = u_ex[bc_types == 1]
            n_sing = 0
            for st in stars:
                i = st["i"]
                nbrs = st["S_int"][:k_cap]
                h_ref = st["h_base"]
                nx, ny = float(normals[i, 0]), float(normals[i, 1])
                L_n = np.array([nx, ny, 0.0, 0.0, 0.0], dtype=np.float64)
                dx = np.concatenate([[h_ref * nx], p[nbrs, 0] - p[i, 0]])
                dy = np.concatenate([[h_ref * ny], p[nbrs, 1] - p[i, 1]])
                g_c, ok_g = Stencils._solve_taylor_stencil_jit(dx, dy, L, deg)
                a_c, ok_a = Stencils._solve_taylor_stencil_jit(dx, dy, L_n, deg)
                if (not ok_g) or (not ok_a) or abs(a_c[0]) <= 1e-12:
                    n_sing += 1
                    lil.rows[i] = [i]
                    lil.data[i] = [1.0]
                    rhs_u[i] = u_ex[i]
                    continue
                mu = float(g_c[0] / a_c[0])
                w_real = g_c[1:] - mu * a_c[1:]
                w0 = float(-np.sum(g_c) + mu * np.sum(a_c))
                lil.rows[i] = [i] + [int(nb) for nb in nbrs]
                lil.data[i] = [w0] + [float(v) for v in w_real]
                rhs_u[i] = f_src[i] - mu * g_n[i]
            u_u = spsolve(lil.tocsc(), rhs_u)
            rm = float(np.sqrt(np.mean((u_u - u_ex) ** 2))) if np.all(np.isfinite(u_u)) else float("inf")
            res_u[f"deg{deg}_rmse"] = rm
            res_u[f"deg{deg}_singular"] = n_sing

        rows.append({"lake": lake, "guarded_rmse": rmse_guarded, **res_u})

    df = pd.DataFrame(rows)
    out = {
        "guarded_med": float(df["guarded_rmse"].median()),
        "guarded_max": float(df["guarded_rmse"].max()),
        "fixed_deg3_med": float(df["deg3_rmse"].median()),
        "fixed_deg3_max": float(df["deg3_rmse"].max()),
        "fixed_deg3_gt_1e-1": int((df["deg3_rmse"] > 1e-1).sum()),
        "fixed_deg3_gt_1e-3": int((df["deg3_rmse"] > 1e-3).sum()),
        "fixed_deg3_ratio_of_med": float(df["deg3_rmse"].median() / df["guarded_rmse"].median()),
        "fixed_deg3_med_paired_gain": float((df["deg3_rmse"] / df["guarded_rmse"]).median()),
        "fixed_deg3_singular_total": int(df["deg3_singular"].sum()),
        "fixed_deg2_med": float(df["deg2_rmse"].median()),
        "fixed_deg2_max": float(df["deg2_rmse"].max()),
        "fixed_deg2_gt_1e-1": int((df["deg2_rmse"] > 1e-1).sum()),
        "fixed_deg2_gt_1e-3": int((df["deg2_rmse"] > 1e-3).sum()),
        "fixed_deg2_ratio_of_med": float(df["deg2_rmse"].median() / df["guarded_rmse"].median()),
        "fixed_deg2_med_paired_gain": float((df["deg2_rmse"] / df["guarded_rmse"]).median()),
        "fixed_deg2_singular_total": int(df["deg2_singular"].sum()),
        "per_lake": rows,
    }
    print(
        f"  Guarded med={out['guarded_med']:.3e} max={out['guarded_max']:.3e} | "
        f"Fixed deg3 med={out['fixed_deg3_med']:.3e} max={out['fixed_deg3_max']:.3e} "
        f"(>0.1: {out['fixed_deg3_gt_1e-1']}, ratio={out['fixed_deg3_ratio_of_med']:.2f}x, "
        f"paired={out['fixed_deg3_med_paired_gain']:.2f}x) | "
        f"Fixed deg2 med={out['fixed_deg2_med']:.3e} max={out['fixed_deg2_max']:.3e} "
        f"(>0.1: {out['fixed_deg2_gt_1e-1']}, ratio={out['fixed_deg2_ratio_of_med']:.2f}x, "
        f"paired={out['fixed_deg2_med_paired_gain']:.2f}x)"
    )
    return out


def run_exp1b_unguarded_parabolic_amg() -> Dict[str, Any]:
    """
    Compare guarded vs unguarded degree-3 ghost rows on AMG, spectrum, and Heat CN.

    Evaluates Lake Catemaco and Lake Balkhash at Scale 5 for:
      - ``unguarded_deg3_Sint`` (single-trial degree-3 ghost on ``S_int``, k=14)
      - ``unguarded_deg3_Sbal`` (single-trial degree-3 ghost on ``S_bal``, k=14)
      - ``guarded`` (production ``apply_ghost_neumann``)

    Returns
    -------
    result : dict
        Per-lake AMG iterations, rightmost active eigenvalue, and Crank-Nicolson
        ``Heat_Neumann`` (t in [0, 0.5], 150 intervals, nu=0.2) final errors.
    """
    print("[1b/8] Unguarded deg-3 vs guarded stability (Catemaco & Balkhash S5)...")
    L_p = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    out: Dict[str, Any] = {}
    for lake in ("Catemaco", "Balkhash"):
        p = _load_fresh_cloud(lake, 5).p
        normals = Normals.estimate_cloud_normals(p)
        bc_types, u_ex, f_src, g_n, _ = _mixed_poisson_setup(p, normals)
        K_base, vec = Gammas.assemble_operator_matrix(p, L_p, _NVEC, symmetric=False, spatial_order=2)
        neu_idx = np.where(bc_types == 2)[0].astype(np.int64)
        stars = _build_inward_candidate_stars(p, neu_idx, normals)
        m = len(p)
        is_dir = bc_types == 1
        is_neu = bc_types == 2

        def _heat_cn(K_m: csr_matrix, c_m: np.ndarray, is_g_m: np.ndarray) -> Tuple[float, float]:
            nt = 151
            T = np.linspace(0.0, 0.5, nt)
            dt = float(T[1] - T[0])
            Kh = 0.2 * K_m
            ch = 0.2 * c_m
            is_pde = (bc_types == 0) | is_g_m
            is_fb = is_neu & (~is_g_m)
            A = (
                diags(is_pde.astype(float)) @ (eye(m) - 0.5 * dt * Kh)
                + diags(is_dir.astype(float))
                + diags(is_fb.astype(float)) @ K_m
            ).tocsc()
            B = (diags(is_pde.astype(float)) @ (eye(m) + 0.5 * dt * Kh)).tocsr()
            lu_h = splu(A)
            sin_xy = np.sin(math.pi * p[:, 0]) * np.sin(math.pi * p[:, 1])
            gx = math.pi * np.cos(math.pi * p[:, 0]) * np.sin(math.pi * p[:, 1])
            gy = math.pi * np.sin(math.pi * p[:, 0]) * np.cos(math.pi * p[:, 1])
            gn_base = normals[:, 0] * gx + normals[:, 1] * gy
            u_cur = sin_xy.copy()
            u_max = float(np.max(np.abs(u_cur)))
            for k in range(1, nt):
                e0 = math.exp(-2.0 * math.pi**2 * 0.2 * float(T[k - 1]))
                e1 = math.exp(-2.0 * math.pi**2 * 0.2 * float(T[k]))
                rhs_k = B.dot(u_cur)
                rhs_k[is_g_m] += dt * ch[is_g_m] * 0.5 * (e0 + e1) * gn_base[is_g_m]
                rhs_k[is_dir] = e1 * sin_xy[is_dir]
                if np.any(is_fb):
                    rhs_k[is_fb] = e1 * gn_base[is_fb]
                u_cur = lu_h.solve(rhs_k)
                u_max = max(u_max, float(np.max(np.abs(u_cur))))
            e_fin = math.exp(-2.0 * math.pi**2 * 0.2 * 0.5)
            fin_rmse = (
                float(np.sqrt(np.mean((u_cur - e_fin * sin_xy) ** 2)))
                if np.all(np.isfinite(u_cur))
                else float("inf")
            )
            return fin_rmse, u_max

        lake_entry: Dict[str, Any] = {
            "spectral_operator": "unscaled_laplacian_nu_1",
            "eigs_tol": 1e-10,
            "heat_metric": "final_time_nodal_rmse_prescribed_150_intervals_t_0_0.5_nu_0.2",
        }
        # Unguarded degree-3 variants
        for label, s_key in (("unguarded_deg3_Sint", "S_int"), ("unguarded_deg3_Sbal", "S_bal")):
            lil = K_base.tolil()
            c_u = np.zeros(m, dtype=np.float64)
            rhsu = np.zeros(m, dtype=np.float64)
            rhsu[bc_types == 0] = f_src[bc_types == 0]
            rhsu[is_dir] = u_ex[is_dir]
            for st in stars:
                i = st["i"]
                nbrs = st[s_key][:14]
                h_ref = st["h_base"]
                nx, ny = float(normals[i, 0]), float(normals[i, 1])
                dx = np.concatenate([[h_ref * nx], p[nbrs, 0] - p[i, 0]])
                dy = np.concatenate([[h_ref * ny], p[nbrs, 1] - p[i, 1]])
                g_c, _ = Stencils._solve_taylor_stencil_jit(dx, dy, L_p, 3)
                a_c, _ = Stencils._solve_taylor_stencil_jit(
                    dx, dy, np.array([nx, ny, 0.0, 0.0, 0.0], dtype=np.float64), 3
                )
                mu = float(g_c[0] / a_c[0])
                w_real = g_c[1:] - mu * a_c[1:]
                w0 = float(-np.sum(g_c) + mu * np.sum(a_c))
                lil.rows[i] = [i] + [int(x) for x in nbrs]
                lil.data[i] = [w0] + [float(x) for x in w_real]
                c_u[i] = mu
                rhsu[i] = f_src[i] - mu * g_n[i]
            Ku = lil.tocsr()
            amg_u = LinearSystemSolver(Ku, method="amg", device="cpu", tol=1e-9, max_iter=1000)
            xu, ok_u, it_u = amg_u.solve(rhsu)
            rmse_u = float(np.sqrt(np.mean((xu - u_ex) ** 2))) if np.all(np.isfinite(xu)) else float("inf")
            act = np.where((bc_types == 0) | is_neu)[0]
            Ku_act = Ku[act][:, act].tocsc()
            ev_lr, vec_lr = eigs(Ku_act, k=3, which="LR", tol=1e-10, maxiter=2000)
            idx_lr = int(np.argmax(ev_lr.real))
            lam_lr = ev_lr[idx_lr]
            v_lr = vec_lr[:, idx_lr]
            res_lr = float(
                np.linalg.norm(Ku_act.dot(v_lr) - lam_lr * v_lr)
                / (np.linalg.norm(v_lr) * max(1.0, abs(lam_lr)))
            )
            max_re = float(lam_lr.real)
            h_fin, h_max = _heat_cn(Ku, c_u, is_neu.copy())
            lake_entry[label] = {
                "amg_converged": bool(ok_u),
                "amg_iterations": int(it_u),
                "poisson_rmse": rmse_u,
                "max_re_eig_active": max_re,
                "eig_rel_res": res_lr,
                "heat_cn_final_rmse": h_fin,
                "heat_cn_max_abs_u": h_max,
            }
            print(
                f"  {lake:9s} {label:20s}: AMG it={it_u:3d} rmse={rmse_u:.3e} "
                f"maxRe={max_re:+.2e} (res={res_lr:.2e}) Heat_fin={h_fin:.3e} Heat_max={h_max:.3e}"
            )

        # Guarded production matrix
        Kg, cg, is_g = Ghost.apply_ghost_neumann(K_base, p, vec, L_p, bc_types, normals, spatial_order=2)
        is_fb = is_neu & (~is_g)
        rhsg = np.zeros(m, dtype=np.float64)
        rhsg[bc_types == 0] = f_src[bc_types == 0]
        rhsg[is_dir] = u_ex[is_dir]
        rhsg[is_g] = f_src[is_g] - cg[is_g] * g_n[is_g]
        rhsg[is_fb] = g_n[is_fb]
        amg_g = LinearSystemSolver(Kg, method="amg", device="cpu", tol=1e-9, max_iter=1000)
        xg, ok_g, it_g = amg_g.solve(rhsg)
        rmse_g = float(np.sqrt(np.mean((xg - u_ex) ** 2)))
        act_g = np.where((bc_types == 0) | is_g)[0]
        fb_g = np.where(is_fb)[0]
        Kaa_g = Kg[act_g][:, act_g].tocsc()
        ev_g, vec_g = eigs(Kaa_g, k=3, which="LR", tol=1e-10, maxiter=2000)
        idx_g = int(np.argmax(ev_g.real))
        lam_g = ev_g[idx_g]
        v_g = vec_g[:, idx_g]
        res_kaa = float(
            np.linalg.norm(Kaa_g.dot(v_g) - lam_g * v_g)
            / (np.linalg.norm(v_g) * max(1.0, abs(lam_g)))
        )
        max_re_g = float(lam_g.real)

        # Exact Schur-complement effective operator K_eff = K_aa - K_ab * B_bb^{-1} * B_ba
        if len(fb_g) > 0:
            Kab_g = Kg[act_g][:, fb_g].tocsc()
            Bba_g = Kg[fb_g][:, act_g].tocsc()
            Bbb_g = Kg[fb_g][:, fb_g].toarray()
            cond_bbb = float(np.linalg.cond(Bbb_g))
            Bbb_inv = np.linalg.inv(Bbb_g)

            def _keff_mv(v: np.ndarray) -> np.ndarray:
                return Kaa_g.dot(v) - Kab_g.dot(Bbb_inv @ Bba_g.dot(v))

            Keff_op = LinearOperator((len(act_g), len(act_g)), matvec=_keff_mv, dtype=np.float64)
            ev_eff, vec_eff = eigs(Keff_op, k=3, which="LR", tol=1e-10, maxiter=2000)
            idx_eff = int(np.argmax(ev_eff.real))
            lam_eff = ev_eff[idx_eff]
            v_eff = vec_eff[:, idx_eff]
            res_keff = float(
                np.linalg.norm(_keff_mv(v_eff) - lam_eff * v_eff)
                / (np.linalg.norm(v_eff) * max(1.0, abs(lam_eff)))
            )
            max_re_keff = float(lam_eff.real)
        else:
            cond_bbb = 1.0
            max_re_keff = max_re_g
            res_keff = res_kaa

        hg_fin, hg_max = _heat_cn(Kg, cg, is_g)
        lake_entry["guarded"] = {
            "amg_converged": bool(ok_g),
            "amg_iterations": int(it_g),
            "poisson_rmse": rmse_g,
            "max_re_eig_active": max_re_keff,
            "eig_rel_res": res_keff,
            "max_re_eig_keff": max_re_keff,
            "eig_keff_rel_res": res_keff,
            "max_re_eig_kaa": max_re_g,
            "eig_kaa_rel_res": res_kaa,
            "cond_Bbb": cond_bbb,
            "heat_cn_final_rmse": hg_fin,
            "heat_cn_max_abs_u": hg_max,
            "n_fallback": int(np.sum(is_fb)),
        }
        print(
            f"  {lake:9s} {'guarded':20s}: AMG it={it_g:3d} rmse={rmse_g:.3e} "
            f"maxRe(K_eff)={max_re_keff:+.2e} (res={res_keff:.2e}) "
            f"maxRe(K_aa)={max_re_g:+.2e} Heat_fin={hg_fin:.3e} Heat_max={hg_max:.3e} "
            f"(fb={int(np.sum(is_fb))}, cond_Bbb={cond_bbb:.2e})"
        )
        out[lake] = lake_entry
    return out


def run_exp2_frozen_interior_factorial() -> Dict[str, Any]:
    """
    Audit interior row differences and run strictly frozen-interior 2x2 factorial ablation.

    Returns
    -------
    result : dict
        Row-difference counts, frozen-interior and production medians, ratios, and paired gains.
    """
    print("[2/8] Strictly frozen-interior 2x2 factorial audit (20 S5 lakes)...")
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    tot_int = 0
    tot_diff_alg = 0
    tot_diff_ghost_lin = 0
    tot_diff_ghost_quad = 0
    max_g_diff = 0.0

    for lake in sorted(_MANIFEST["lakes"].keys()):
        p = _load_fresh_cloud(lake, 5).p
        n_lin = _estimate_linear_pca_normals_single_tree(p)
        n_quad = Normals.estimate_cloud_normals(p)
        bc_types, u_ex, f_src, g_lin, _ = _mixed_poisson_setup(p, n_lin)
        _, _, _, g_quad, _ = _mixed_poisson_setup(p, n_quad)
        int_idx = np.where(bc_types == 0)[0]
        neu_idx = np.where(bc_types == 2)[0]
        tot_int += len(int_idx)

        K_base, vec = Gammas.assemble_operator_matrix(p, L, _NVEC, symmetric=False, spatial_order=2)
        K_base_csr = K_base.tocsr()

        # Verify both methods receive identical g_N for each normal vector
        g_lin_check = (2.0 * n_lin[:, 0] + n_lin[:, 1]) * u_ex
        g_quad_check = (2.0 * n_quad[:, 0] + n_quad[:, 1]) * u_ex
        max_g_diff = max(
            max_g_diff,
            float(np.max(np.abs(g_lin - g_lin_check))),
            float(np.max(np.abs(g_quad - g_quad_check))),
        )

        # Standard algebraic-flux matrices
        K_alg_lin, _ = Gammas.assemble_operator_matrix(
            p, L, _NVEC, vec=vec, symmetric=False, bc_types=bc_types, normals=n_lin, spatial_order=2
        )
        K_alg_quad, _ = Gammas.assemble_operator_matrix(
            p, L, _NVEC, vec=vec, symmetric=False, bc_types=bc_types, normals=n_quad, spatial_order=2
        )
        d_alg = _count_row_diffs(K_base_csr, K_alg_quad.tocsr(), int_idx)
        tot_diff_alg += d_alg

        # Production ghost matrices (may tighten interior rows touching fallback nodes)
        Kg_lin, cg_lin, isg_lin = Ghost.apply_ghost_neumann(
            K_base_csr, p, vec, L, bc_types, n_lin, spatial_order=2
        )
        Kg_quad, cg_quad, isg_quad = Ghost.apply_ghost_neumann(
            K_base_csr, p, vec, L, bc_types, n_quad, spatial_order=2
        )
        d_gl = _count_row_diffs(K_base_csr, Kg_lin.tocsr(), int_idx)
        d_gq = _count_row_diffs(K_base_csr, Kg_quad.tocsr(), int_idx)
        tot_diff_ghost_lin += d_gl
        tot_diff_ghost_quad += d_gq

        # Strictly frozen interior matrices: paste ONLY Neumann boundary rows onto K_base
        K_lin_alg_frz = _replace_rows_csr(K_base_csr, neu_idx, K_alg_lin)
        K_quad_alg_frz = _replace_rows_csr(K_base_csr, neu_idx, K_alg_quad)
        K_lin_ghost_frz = _replace_rows_csr(K_base_csr, neu_idx, Kg_lin)
        K_quad_ghost_frz = _replace_rows_csr(K_base_csr, neu_idx, Kg_quad)

        # Sanity assert: zero interior row differences across all 4 frozen matrices
        assert _count_row_diffs(K_base_csr, K_lin_alg_frz, int_idx) == 0
        assert _count_row_diffs(K_base_csr, K_quad_alg_frz, int_idx) == 0
        assert _count_row_diffs(K_base_csr, K_lin_ghost_frz, int_idx) == 0
        assert _count_row_diffs(K_base_csr, K_quad_ghost_frz, int_idx) == 0

        def _solve_alg(K_m: csr_matrix, g_v: np.ndarray) -> float:
            rhs = np.zeros(len(p), dtype=np.float64)
            rhs[bc_types == 0] = f_src[bc_types == 0]
            rhs[bc_types == 1] = u_ex[bc_types == 1]
            rhs[bc_types == 2] = g_v[bc_types == 2]
            return float(np.sqrt(np.mean((spsolve(K_m.tocsc(), rhs) - u_ex) ** 2)))

        def _solve_ghost(K_m: csr_matrix, c_v: np.ndarray, is_g: np.ndarray, g_v: np.ndarray) -> float:
            rhs = np.zeros(len(p), dtype=np.float64)
            rhs[bc_types == 0] = f_src[bc_types == 0]
            rhs[bc_types == 1] = u_ex[bc_types == 1]
            is_fb = (bc_types == 2) & (~is_g)
            rhs[is_g] = f_src[is_g] - c_v[is_g] * g_v[is_g]
            rhs[is_fb] = g_v[is_fb]
            return float(np.sqrt(np.mean((spsolve(K_m.tocsc(), rhs) - u_ex) ** 2)))

        rows.append(
            {
                "lake": lake,
                "n_int": int(len(int_idx)),
                "diff_int_alg_vs_base": d_alg,
                "diff_int_ghost_lin_vs_base": d_gl,
                "diff_int_ghost_quad_vs_base": d_gq,
                "n_fb_lin": int(np.sum((bc_types == 2) & (~isg_lin))),
                "n_fb_quad": int(np.sum((bc_types == 2) & (~isg_quad))),
                "lin_alg_frozen": _solve_alg(K_lin_alg_frz, g_lin),
                "quad_alg_frozen": _solve_alg(K_quad_alg_frz, g_quad),
                "lin_ghost_frozen": _solve_ghost(K_lin_ghost_frz, cg_lin, isg_lin, g_lin),
                "quad_ghost_frozen": _solve_ghost(K_quad_ghost_frz, cg_quad, isg_quad, g_quad),
                "lin_alg_prod": _solve_alg(K_alg_lin, g_lin),
                "quad_alg_prod": _solve_alg(K_alg_quad, g_quad),
                "lin_ghost_prod": _solve_ghost(Kg_lin, cg_lin, isg_lin, g_lin),
                "quad_ghost_prod": _solve_ghost(Kg_quad, cg_quad, isg_quad, g_quad),
            }
        )

    df = pd.DataFrame(rows)
    frz_meds = {
        k: float(df[k].median())
        for k in ["lin_alg_frozen", "quad_alg_frozen", "lin_ghost_frozen", "quad_ghost_frozen"]
    }
    prod_meds = {
        k: float(df[k].median())
        for k in ["lin_alg_prod", "quad_alg_prod", "lin_ghost_prod", "quad_ghost_prod"]
    }
    out = {
        "total_interior_rows": tot_int,
        "diff_interior_alg_vs_base": tot_diff_alg,
        "diff_interior_ghost_lin_vs_base": tot_diff_ghost_lin,
        "diff_interior_ghost_quad_vs_base": tot_diff_ghost_quad,
        "max_g_N_mismatch": max_g_diff,
        "frozen_medians": frz_meds,
        "frozen_ratio_of_medians": {
            "ghost_on_lin": frz_meds["lin_alg_frozen"] / frz_meds["lin_ghost_frozen"],
            "ghost_on_quad": frz_meds["quad_alg_frozen"] / frz_meds["quad_ghost_frozen"],
            "quad_over_lin_alg": frz_meds["quad_alg_frozen"] / frz_meds["lin_alg_frozen"],
            "quad_over_lin_ghost": frz_meds["quad_ghost_frozen"] / frz_meds["lin_ghost_frozen"],
        },
        "frozen_paired_gains_med": {
            "ghost_on_lin": float((df["lin_alg_frozen"] / df["lin_ghost_frozen"]).median()),
            "ghost_on_quad": float((df["quad_alg_frozen"] / df["quad_ghost_frozen"]).median()),
        },
        "frozen_paired_gains_min": {
            "ghost_on_lin": float((df["lin_alg_frozen"] / df["lin_ghost_frozen"]).min()),
            "ghost_on_quad": float((df["quad_alg_frozen"] / df["quad_ghost_frozen"]).min()),
        },
        "frozen_win_counts": {
            "ghost_beats_alg_lin": int((df["lin_ghost_frozen"] < df["lin_alg_frozen"]).sum()),
            "ghost_beats_alg_quad": int((df["quad_ghost_frozen"] < df["quad_alg_frozen"]).sum()),
            "quad_beats_lin_ghost": int((df["quad_ghost_frozen"] < df["lin_ghost_frozen"]).sum()),
        },
        "prod_medians": prod_meds,
        "prod_ratio_of_medians": {
            "ghost_on_lin": prod_meds["lin_alg_prod"] / prod_meds["lin_ghost_prod"],
            "ghost_on_quad": prod_meds["quad_alg_prod"] / prod_meds["quad_ghost_prod"],
            "quad_over_lin_alg": prod_meds["quad_alg_prod"] / prod_meds["lin_alg_prod"],
            "quad_over_lin_ghost": prod_meds["quad_ghost_prod"] / prod_meds["lin_ghost_prod"],
        },
        "prod_paired_gains_med": {
            "ghost_on_lin": float((df["lin_alg_prod"] / df["lin_ghost_prod"]).median()),
            "ghost_on_quad": float((df["quad_alg_prod"] / df["quad_ghost_prod"]).median()),
        },
        "per_lake": rows,
    }
    print(
        f"  Row diffs vs K_base (out of {tot_int}): alg={tot_diff_alg}, "
        f"ghost_lin={tot_diff_ghost_lin}, ghost_quad={tot_diff_ghost_quad}"
    )
    print(f"  Frozen medians: { {k: f'{v:.3e}' for k, v in frz_meds.items()} }")
    print(
        f"  Frozen gains: lin={out['frozen_ratio_of_medians']['ghost_on_lin']:.2f}x "
        f"(paired {out['frozen_paired_gains_med']['ghost_on_lin']:.2f}x), "
        f"quad={out['frozen_ratio_of_medians']['ghost_on_quad']:.2f}x "
        f"(paired {out['frozen_paired_gains_med']['ghost_on_quad']:.2f}x)"
    )
    return out


def _build_annulus_cloud(
    r_in: float, r_out: float, h_target: float, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Build smooth concentric annulus cloud with uneven angular sampling and exact normals.

    Returns
    -------
    p : ndarray of float, shape (m, 3)
        Cloud coordinates and boundary tags (1 outer, 2 inner hole, 0 interior).
    n_exact : ndarray of float, shape (m, 2)
        Exact analytical outward unit normals.
    meta : dict
        Point counts and interior ring parameters.
    """
    n_out = max(24, int(round(2.0 * math.pi * r_out / h_target)))
    n_in = max(20, int(round(2.0 * math.pi * r_in / h_target)))

    phi_out = np.linspace(0.0, 2.0 * math.pi, n_out, endpoint=False)
    th_out = phi_out + 0.16 * np.sin(3.0 * phi_out)
    x_out, y_out = r_out * np.cos(th_out), r_out * np.sin(th_out)
    f_out = np.ones(n_out, dtype=np.float64)

    phi_in = np.linspace(0.0, 2.0 * math.pi, n_in, endpoint=False)
    th_in = phi_in + 0.16 * np.sin(3.0 * phi_in + 0.5)
    x_in, y_in = r_in * np.cos(th_in), r_in * np.sin(th_in)
    f_in = np.full(n_in, 2.0, dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_rings = max(3, int(round((r_out - r_in) / h_target)) - 1)
    radii = np.linspace(r_in, r_out, n_rings + 2)[1:-1]
    dr = (r_out - r_in) / (n_rings + 1)
    xs_int, ys_int = [], []
    for rk in radii:
        nk = max(12, int(round(2.0 * math.pi * rk / h_target)))
        phik = np.linspace(0.0, 2.0 * math.pi, nk, endpoint=False) + rng.uniform(0, 2 * math.pi / nk)
        rad_jit = rk + rng.uniform(-0.18 * dr, 0.18 * dr, size=nk)
        rad_jit = np.clip(rad_jit, r_in + 0.32 * dr, r_out - 0.32 * dr)
        ang_jit = phik + rng.uniform(-0.15 * (2 * math.pi / nk), 0.15 * (2 * math.pi / nk), size=nk)
        xs_int.append(rad_jit * np.cos(ang_jit))
        ys_int.append(rad_jit * np.sin(ang_jit))

    x_all = np.concatenate([x_out, x_in, *xs_int])
    y_all = np.concatenate([y_out, y_in, *ys_int])
    n_int_total = int(sum(len(a) for a in xs_int))
    f_all = np.concatenate([f_out, f_in, np.zeros(n_int_total)])
    p = np.column_stack([x_all, y_all, f_all])

    n_exact = np.zeros((len(p), 2), dtype=np.float64)
    r_out_n = np.hypot(x_out, y_out)
    n_exact[:n_out, 0] = x_out / r_out_n
    n_exact[:n_out, 1] = y_out / r_out_n
    r_in_n = np.hypot(x_in, y_in)
    n_exact[n_out : n_out + n_in, 0] = -x_in / r_in_n
    n_exact[n_out : n_out + n_in, 1] = -y_in / r_in_n
    meta = {
        "n_out": n_out,
        "n_in": n_in,
        "n_rings": n_rings,
        "radii": [float(r) for r in radii],
        "n_int": n_int_total,
        "n_total": int(len(p)),
    }
    return p, n_exact, meta


def _annulus_ang_stats(n_est: np.ndarray, n_ex: np.ndarray, bmask: np.ndarray) -> Dict[str, Any]:
    """Compute angular RMS error, max error via signed atan2, and reversed normal count."""
    ne = n_est[bmask]
    nx = n_ex[bmask]
    dots = np.sum(ne * nx, axis=1)
    dets = np.abs(ne[:, 0] * nx[:, 1] - ne[:, 1] * nx[:, 0])
    ang = np.degrees(np.arctan2(dets, dots))
    return {
        "rms_deg": float(np.sqrt(np.mean(ang**2))),
        "max_deg": float(np.max(ang)),
        "reversed": int(np.sum(dots < 0.0)),
    }


def run_exp3_pooled_vs_separated_trees() -> Dict[str, Any]:
    """
    Compare pooled versus separated boundary KD-trees on multiply connected lakes and annuli.

    Returns
    -------
    result : dict
        Cross-tag query counts, angular differences, and annulus accuracy tables.
    """
    print("[3/8] Pooled vs separated KD-tree normal estimation...")
    # 1. Multiply connected lakes across Scales 1..5
    mc_rows: List[Dict[str, Any]] = []
    for lake in sorted(_MANIFEST["lakes"].keys()):
        p1 = _load_fresh_cloud(lake, 1).p
        if not np.any(p1[:, 2] == 2):
            continue
        for sc in [1, 2, 3, 4, 5]:
            p = _load_fresh_cloud(lake, sc).p
            bmask = (p[:, 2] == 1) | (p[:, 2] == 2)
            n_sep = Normals.estimate_cloud_normals(p)
            n_pool, cross_q, coh_pool = _estimate_quad_normals_pooled(p)
            dots = np.clip(np.sum(n_sep[bmask] * n_pool[bmask], axis=1), -1.0, 1.0)
            ang = np.degrees(np.arccos(dots))
            mc_rows.append(
                {
                    "lake": lake,
                    "scale": sc,
                    "n_outer": int(np.sum(p[:, 2] == 1)),
                    "n_island": int(np.sum(p[:, 2] == 2)),
                    "pooled_cross_queries": cross_q,
                    "diff_gt_1deg": int(np.sum(ang > 1.0)),
                    "diff_gt_45deg": int(np.sum(ang > 45.0)),
                    "diff_gt_90deg": int(np.sum(ang > 90.0)),
                    "max_diff_deg": float(np.max(ang)),
                    "pooled_coh_flips": coh_pool,
                }
            )
    mc_cross_total = sum(r["pooled_cross_queries"] for r in mc_rows)
    print(
        f"  Multiply connected lake clouds tested: {len(mc_rows)}, "
        f"total pooled cross-tag queries: {mc_cross_total}"
    )

    # 2. Concentric annuli (r_in = 0.45, 0.80, and narrow r_in = 0.90)
    ann_out: Dict[str, Any] = {}
    ann_slopes: Dict[str, Any] = {}
    configs = [
        ("rin_0.45", 0.45, [0.08, 0.04, 0.02, 0.01]),
        ("rin_0.80", 0.80, [0.04, 0.02, 0.01, 0.005]),
        ("rin_0.90_narrow", 0.90, [0.08, 0.04, 0.02, 0.01]),
    ]
    for name, r_in, hs in configs:
        lv_rows = []
        for h_t in hs:
            p, n_ex, meta = _build_annulus_cloud(r_in, 1.0, h_t, seed=42)
            _, h_avg = compute_node_spacing(p)
            bmask = (p[:, 2] == 1) | (p[:, 2] == 2)

            # Separated normals (counting coherence flips)
            orig_coh = Normals._coherence_pass_jit
            sep_coh = [0]

            def _cnt_coh(p_, sub_idx, b_nb, in_c, nin, norm_arr):
                snap = norm_arr[sub_idx].copy()
                orig_coh(p_, sub_idx, b_nb, in_c, nin, norm_arr)
                sep_coh[0] += int(np.sum(np.sum(snap * norm_arr[sub_idx], axis=1) < 0.0))

            Normals._coherence_pass_jit = _cnt_coh
            try:
                n_sep = Normals.estimate_cloud_normals(p)
            finally:
                Normals._coherence_pass_jit = orig_coh

            n_pool, cross_q, coh_pool = _estimate_quad_normals_pooled(p)
            n_lin = _estimate_linear_pca_normals_single_tree(p)
            n_lin_pi = _estimate_linear_pca_normals_about_pi(p)

            lv = {
                "h_target": h_t,
                "h_avg": float(h_avg),
                **meta,
                "sep_quad": {**_annulus_ang_stats(n_sep, n_ex, bmask), "coh_flips": sep_coh[0]},
                "pool_quad": {
                    **_annulus_ang_stats(n_pool, n_ex, bmask),
                    "cross_queries": cross_q,
                    "coh_flips": coh_pool,
                },
                "pool_lin": _annulus_ang_stats(n_lin, n_ex, bmask),
                "sep_lin_pi": _annulus_ang_stats(n_lin_pi, n_ex, bmask),
            }
            if name in ("rin_0.45", "rin_0.80"):
                L_ann = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
                bc_ann = np.where(p[:, 2] == 1, 1, np.where(p[:, 2] == 2, 2, 0)).astype(np.int32)
                u_ex_ann = np.exp(0.6 * p[:, 0] + 0.4 * p[:, 1])
                f_ann = 0.52 * u_ex_ann
                g_exact_ann = (0.6 * n_ex[:, 0] + 0.4 * n_ex[:, 1]) * u_ex_ann
                K_base_ann, vec_ann = Gammas.assemble_operator_matrix(
                    p, L_ann, _NVEC, symmetric=False, spatial_order=2
                )
                for pkey, n_use in (("poisson_fitted_rmse", n_sep), ("poisson_exact_rmse", n_ex)):
                    Kg_a, cg_a, isg_a = Ghost.apply_ghost_neumann(
                        K_base_ann, p, vec_ann, L_ann, bc_ann, n_use, spatial_order=2
                    )
                    is_fb_a = (bc_ann == 2) & (~isg_a)
                    rhs_a = np.zeros(len(p), dtype=np.float64)
                    rhs_a[bc_ann == 0] = f_ann[bc_ann == 0]
                    rhs_a[bc_ann == 1] = u_ex_ann[bc_ann == 1]
                    rhs_a[isg_a] = f_ann[isg_a] - cg_a[isg_a] * g_exact_ann[isg_a]
                    rhs_a[is_fb_a] = g_exact_ann[is_fb_a]
                    u_sol_a = spsolve(Kg_a.tocsc(), rhs_a)
                    lv[pkey] = float(np.sqrt(np.mean((u_sol_a - u_ex_ann) ** 2)))
            lv_rows.append(lv)
            p_str = (
                f" | p_fit={lv['poisson_fitted_rmse']:.3e} p_ex={lv['poisson_exact_rmse']:.3e}"
                if "poisson_fitted_rmse" in lv
                else ""
            )
            print(
                f"  Annulus {name:15s} h={h_t:.3f} (m={meta['n_total']:5d}) | "
                f"cross={cross_q:4d} | sep_quad={lv['sep_quad']['rms_deg']:.4e} "
                f"sep_lin_pi={lv['sep_lin_pi']['rms_deg']:.4e} "
                f"pool_lin={lv['pool_lin']['rms_deg']:.4e} "
                f"pool_quad={lv['pool_quad']['rms_deg']:.4e} "
                f"(pool_rev={lv['pool_quad']['reversed']}, sep_rev={lv['sep_quad']['reversed']})"
                f"{p_str}"
            )
        ann_out[name] = lv_rows
        h_arr = np.log([r["h_avg"] for r in lv_rows])
        sl_entry = {
            "sep_quad": float(np.polyfit(h_arr, np.log([r["sep_quad"]["rms_deg"] for r in lv_rows]), 1)[0]),
            "sep_lin_pi": float(np.polyfit(h_arr, np.log([r["sep_lin_pi"]["rms_deg"] for r in lv_rows]), 1)[0]),
            "pool_lin": float(np.polyfit(h_arr, np.log([r["pool_lin"]["rms_deg"] for r in lv_rows]), 1)[0]),
        }
        if name in ("rin_0.45", "rin_0.80"):
            sl_entry["poisson_fitted"] = float(
                np.polyfit(h_arr, np.log([r["poisson_fitted_rmse"] for r in lv_rows]), 1)[0]
            )
            sl_entry["poisson_exact"] = float(
                np.polyfit(h_arr, np.log([r["poisson_exact_rmse"] for r in lv_rows]), 1)[0]
            )
        ann_slopes[name] = sl_entry

    return {
        "angle_metric": "atan2(|det(n_h, n)|, n_h . n) in degrees",
        "multiply_connected_lakes": {
            "note": "All 20 catalog lake CSVs store boundary nodes with flag=1 only (zero flag=2 nodes).",
            "lakes_with_flag2": 0,
            "rows": mc_rows,
        },
        "annuli": ann_out,
        "slopes": ann_slopes,
    }


def _rel_moment_defect(
    dx: np.ndarray, dy: np.ndarray, target: np.ndarray, coeffs: np.ndarray, deg: int
) -> Tuple[float, float]:
    """
    Compute scaled infinity-norm moment defect and smallest-to-largest singular-value ratio.

    Parameters
    ----------
    dx, dy : ndarray of float
        Neighbor offsets relative to the central node.
    target : ndarray of float
        Unscaled operator target vector ``[D, E, 2A, B, 2C, ...]``.
    coeffs : ndarray of float
        Computed stencil coefficients aligned with ``dx`` and ``dy``.
    deg : {1, 2, 3}
        Taylor polynomial degree.

    Returns
    -------
    rel_defect : float
        Relative infinity-norm residual ``||M c - beta||_inf / ||beta||_inf``.
    sigma_ratio : float
        Smallest-to-largest singular-value ratio ``sigma_min / sigma_max``.
    """
    R = float(np.max(np.hypot(dx, dy)))
    xh, yh = dx / R, dy / R
    if deg == 3:
        M = np.vstack([xh, yh, xh**2, xh * yh, yh**2, xh**3, xh**2 * yh, xh * yh**2, yh**3])
        beta = np.array(
            [target[0] / R, target[1] / R, target[2] / R**2, target[3] / R**2, target[4] / R**2, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
    elif deg == 2:
        M = np.vstack([xh, yh, xh**2, xh * yh, yh**2])
        beta = np.array(
            [target[0] / R, target[1] / R, target[2] / R**2, target[3] / R**2, target[4] / R**2],
            dtype=np.float64,
        )
    else:
        M = np.vstack([xh, yh])
        beta = np.array([target[0] / R, target[1] / R], dtype=np.float64)
    sv = np.linalg.svd(M, compute_uv=False)
    sratio = float(sv[-1] / sv[0]) if sv[0] > 0.0 else 0.0
    rel = float(np.max(np.abs(M @ coeffs - beta)) / np.max(np.abs(beta)))
    return rel, sratio


def run_exp4_full_ghost_census_and_deg2_residual() -> Dict[str, Any]:
    """
    Replay full ghost candidate search on all 20 S5 lakes and check deg-2 fallback residual.

    Returns
    -------
    result : dict
        Full-census ghost counts by degree/star/offset, pivot statistics, and fallback residuals.
    """
    print("[4/8] Full-census S5 ghost rows, boundary moment audit & deg-2 interior residuals...")
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    tot_neu = 0
    tot_ghost = 0
    tot_fb = 0
    by_deg = {"3": 0, "2": 0}
    by_star = {"S_bal": 0, "S_int": 0, "S_loc": 0}
    by_off = {"1.0": 0, "0.65": 0}
    d_astars: List[float] = []
    d_mus: List[float] = []
    bnd_audit: Dict[str, Any] = {
        "ghost_deg3": {"n": 0, "max_rel_L": 0.0, "max_rel_B": 0.0, "min_sigma_ratio": 1e300},
        "ghost_deg2": {"n": 0, "max_rel_L": 0.0, "max_rel_B": 0.0, "min_sigma_ratio": 1e300},
        "fb_deg2": {"n": 0, "max_rel_B": 0.0, "min_sigma_ratio": 1e300},
        "fb_deg1": {"n": 0, "max_rel_B": 0.0, "min_sigma_ratio": 1e300},
        "fb_ray": {"n": 0},
    }

    tot_int_nodes = 0
    int_census: Dict[str, Any] = {
        "frozen_base": {"n_cubic": 0, "n_quad": 0, "s0_failures": 0, "min_s5_s1": 1e300, "max_rel_res": 0.0, "quad_nodes": []},
        "guarded_ghost": {"n_cubic": 0, "n_quad": 0, "s0_failures": 0, "min_s5_s1": 1e300, "max_rel_res": 0.0, "quad_nodes": []},
        "algebraic_flux_control": {"n_cubic": 0, "n_quad": 0, "s0_failures": 0, "min_s5_s1": 1e300, "max_rel_res": 0.0},
    }

    for lake in sorted(_MANIFEST["lakes"].keys()):
        p = _load_fresh_cloud(lake, 5).p
        normals = Normals.estimate_cloud_normals(p)
        bc_types, _, _, _, _ = _mixed_poisson_setup(p, normals)
        K_base, vec = Gammas.assemble_operator_matrix(p, L, _NVEC, symmetric=False, spatial_order=2)
        neu_idx = np.where(bc_types == 2)[0].astype(np.int64)
        tot_neu += len(neu_idx)
        stars = _build_inward_candidate_stars(p, neu_idx, normals)

        # Verify against production apply_ghost_neumann counts and installed fallback rows
        K_g_prod, _, is_g_prod = Ghost.apply_ghost_neumann(K_base, p, vec, L, bc_types, normals, spatial_order=2)
        K_g_csr = K_g_prod.tocsr()

        n_g_replay = 0
        for st in stars:
            i = st["i"]
            nx, ny = float(normals[i, 0]), float(normals[i, 1])
            if nx == 0.0 and ny == 0.0:
                continue
            L_n = np.array([nx, ny, 0.0, 0.0, 0.0], dtype=np.float64)
            px, py = float(p[i, 0]), float(p[i, 1])
            accepted = False
            for s_name, s_key, h_key in [
                ("S_bal", "S_bal", "h_base"),
                ("S_int", "S_int", "h_base"),
                ("S_loc", "S_loc", "h_loc"),
            ]:
                nbrs = st[s_key]
                m_real = len(nbrs)
                if m_real < 5:
                    continue
                h_ref = st[h_key]
                dx_base = p[nbrs, 0] - px
                dy_base = p[nbrs, 1] - py
                for off_lbl, mult in [("1.0", 1.0), ("0.65", 0.65)]:
                    d_val = mult * h_ref
                    for deg in (3, 2):
                        k_need = 9 if deg == 3 else 5
                        k_target = 14 if deg == 3 else 9
                        k_comp = min(m_real, k_target)
                        sizes = [k_comp] if k_comp == m_real else [k_comp, m_real]
                        for k_use in sizes:
                            if k_use < k_need:
                                continue
                            dx_s = np.concatenate([[d_val * nx], dx_base[:k_use]])
                            dy_s = np.concatenate([[d_val * ny], dy_base[:k_use]])
                            g_c, ok_g = Stencils._solve_taylor_stencil_jit(dx_s, dy_s, L, deg)
                            if not ok_g:
                                continue
                            a_c, ok_a = Stencils._solve_taylor_stencil_jit(dx_s, dy_s, L_n, deg)
                            if not ok_a:
                                continue
                            a_g = float(a_c[0])
                            g_g = float(g_c[0])
                            if a_g <= 1e-12 or g_g <= 1e-12:
                                continue
                            ratio = g_g / a_g
                            w0_diff = float(-np.sum(g_c) + ratio * np.sum(a_c))
                            if w0_diff >= -1e-12:
                                continue
                            w_real = g_c[1:] - ratio * a_c[1:]
                            abs_w0 = abs(w0_diff)
                            abs_sum = float(np.sum(np.abs(w_real)))
                            neu_mask = bc_types[nbrs[:k_use]] == 2
                            neu_sum = float(np.sum(np.abs(w_real[neu_mask]))) if np.any(neu_mask) else 0.0
                            if abs_sum / abs_w0 > 2.5:
                                continue
                            if neu_sum > 0.0 and (neu_sum / abs_w0 > 0.85):
                                continue
                            accepted = True
                            n_g_replay += 1
                            by_deg[str(deg)] += 1
                            by_star[s_name] += 1
                            by_off[off_lbl] += 1
                            d_astars.append(abs(d_val * a_g))
                            d_mus.append(d_val * abs(ratio))
                            rel_L, sr_g = _rel_moment_defect(dx_s, dy_s, L, g_c, deg)
                            rel_B, _ = _rel_moment_defect(dx_s, dy_s, L_n, a_c, deg)
                            gk = f"ghost_deg{deg}"
                            bnd_audit[gk]["n"] += 1
                            bnd_audit[gk]["max_rel_L"] = max(bnd_audit[gk]["max_rel_L"], rel_L)
                            bnd_audit[gk]["max_rel_B"] = max(bnd_audit[gk]["max_rel_B"], rel_B)
                            bnd_audit[gk]["min_sigma_ratio"] = min(bnd_audit[gk]["min_sigma_ratio"], sr_g)
                            break
                        if accepted:
                            break
                    if accepted:
                        break
                if accepted:
                    break
            if not accepted:
                s0, s1 = K_g_csr.indptr[i], K_g_csr.indptr[i + 1]
                cols_f = K_g_csr.indices[s0:s1]
                vals_f = K_g_csr.data[s0:s1]
                mask_nb = cols_f != i
                nb_c = cols_f[mask_nb]
                nb_v = vals_f[mask_nb]
                if len(nb_c) == 1:
                    bnd_audit["fb_ray"]["n"] += 1
                else:
                    dx_f = p[nb_c, 0] - px
                    dy_f = p[nb_c, 1] - py
                    rel2, sr2 = _rel_moment_defect(dx_f, dy_f, L_n, nb_v, 2) if len(nb_c) >= 5 else (1.0, 0.0)
                    if rel2 < 1e-10:
                        bnd_audit["fb_deg2"]["n"] += 1
                        bnd_audit["fb_deg2"]["max_rel_B"] = max(bnd_audit["fb_deg2"]["max_rel_B"], rel2)
                        bnd_audit["fb_deg2"]["min_sigma_ratio"] = min(bnd_audit["fb_deg2"]["min_sigma_ratio"], sr2)
                    else:
                        rel1, sr1 = _rel_moment_defect(dx_f, dy_f, L_n, nb_v, 1)
                        bnd_audit["fb_deg1"]["n"] += 1
                        bnd_audit["fb_deg1"]["max_rel_B"] = max(bnd_audit["fb_deg1"]["max_rel_B"], rel1)
                        bnd_audit["fb_deg1"]["min_sigma_ratio"] = min(bnd_audit["fb_deg1"]["min_sigma_ratio"], sr1)
        assert n_g_replay == int(np.sum(is_g_prod)), (
            f"Replay mismatch on {lake}: {n_g_replay} vs {int(np.sum(is_g_prod))}"
        )
        tot_ghost += n_g_replay
        tot_fb += len(neu_idx) - n_g_replay

        # Audit all three interior stencil populations on the 20 S5 lakes
        is_fb_prod = (bc_types == 2) & (~is_g_prod)
        inner = np.where(p[:, 2] == 0)[0]
        tot_int_nodes += len(inner)
        for i in inner:
            nbs = vec[i][vec[i] >= 0]
            dx = p[nbs, 0] - p[i, 0]
            dy = p[nbs, 1] - p[i, 1]
            yy3, ok_s = Stencils._solve_taylor_stencil_jit(dx, dy, L, 3) if len(nbs) >= 10 else (None, False)
            cap_base = Stencils.ORDER2_DEG3_LEBESGUE_MAX
            cap_ghost = Stencils.ORDER4_NEUMANN_LEBESGUE_MAX if np.any(is_fb_prod[nbs]) else cap_base
            cap_alg = Stencils.ORDER4_NEUMANN_LEBESGUE_MAX if np.any(bc_types[nbs] == 2) else cap_base

            flags = [
                ("frozen_base", bool(ok_s and Stencils._passes_lebesgue_jit(yy3, -1.0, cap_base))),
                ("guarded_ghost", bool(ok_s and Stencils._passes_lebesgue_jit(yy3, -1.0, cap_ghost))),
                ("algebraic_flux_control", bool(ok_s and Stencils._passes_lebesgue_jit(yy3, -1.0, cap_alg))),
            ]
            if all(ok_c for _, ok_c in flags):
                for key_c, _ in flags:
                    int_census[key_c]["n_cubic"] += 1
                continue

            yy2, ok2 = Stencils._solve_taylor_stencil_jit(dx, dy, L, 2)
            rel_res = 0.0
            s5_s1 = 0.0
            if ok2:
                R = float(np.max(np.hypot(dx, dy)))
                xh, yh = dx / R, dy / R
                M5 = np.vstack([xh, yh, xh**2, xh * yh, yh**2])
                sv5 = np.linalg.svd(M5, compute_uv=False)
                s5_s1 = float(sv5[-1] / sv5[0]) if sv5[0] > 0.0 else 0.0
                beta = np.array([0.0, 0.0, 2.0 / R**2, 0.0, 2.0 / R**2], dtype=np.float64)
                rel_res = float(np.max(np.abs(M5 @ yy2 - beta)) / np.max(np.abs(beta)))
            for key_c, ok_c in flags:
                entry = int_census[key_c]
                if ok_c:
                    entry["n_cubic"] += 1
                else:
                    entry["n_quad"] += 1
                    if not ok2:
                        entry["s0_failures"] += 1
                    else:
                        entry["min_s5_s1"] = min(entry["min_s5_s1"], s5_s1)
                        entry["max_rel_res"] = max(entry["max_rel_res"], rel_res)
                    if "quad_nodes" in entry:
                        entry["quad_nodes"].append(
                            {"lake": lake, "index": int(i), "sigma5_over_sigma1": s5_s1, "rel_res": rel_res}
                        )

    da = np.asarray(d_astars, dtype=np.float64)
    dm = np.asarray(d_mus, dtype=np.float64)
    gg = int_census["guarded_ghost"]
    for key_c, entry in int_census.items():
        entry["total"] = tot_int_nodes
        entry["max_cond2"] = float(1.0 / entry["min_s5_s1"]) if entry["min_s5_s1"] < 1e200 else 0.0
    out = {
        "total_neumann": tot_neu,
        "total_ghost": tot_ghost,
        "total_fallback": tot_fb,
        "ghost_pct": 100.0 * tot_ghost / tot_neu,
        "by_degree": by_deg,
        "by_star": by_star,
        "by_offset": by_off,
        "d_astar": {
            "min": float(np.min(da)),
            "p01": float(np.percentile(da, 1)),
            "med": float(np.median(da)),
            "max": float(np.max(da)),
        },
        "d_abs_mu": {
            "min": float(np.min(dm)),
            "med": float(np.median(dm)),
            "p99": float(np.percentile(dm, 99)),
            "max": float(np.max(dm)),
        },
        "deg2_interior_fallbacks_checked": gg["n_quad"],
        "deg2_interior_s0_failures": gg["s0_failures"],
        "deg2_interior_min_sigma5_over_sigma1": float(gg["min_s5_s1"]),
        "deg2_interior_max_cond2": float(gg["max_cond2"]),
        "deg2_interior_max_rel_moment_residual": float(gg["max_rel_res"]),
        "interior_stencil_census": int_census,
        "boundary_moment_audit": bnd_audit,
    }
    ac = int_census["algebraic_flux_control"]
    print(f"  Boundary moment audit: {json.dumps(bnd_audit)}")
    print(
        f"  Exact ghost census: {tot_ghost}/{tot_neu} ({out['ghost_pct']:.4f}%), "
        f"deg3={by_deg['3']}, deg2={by_deg['2']}, stars={by_star}, offsets={by_off}"
    )
    print(
        f"  d|a_*|: min={out['d_astar']['min']:.4f}, med={out['d_astar']['med']:.4f} | "
        f"d|mu|: med={out['d_abs_mu']['med']:.3f}, p99={out['d_abs_mu']['p99']:.3f}, max={out['d_abs_mu']['max']:.3f}"
    )
    print(
        f"  Interior census ({tot_int_nodes} rows): "
        f"base_quad={int_census['frozen_base']['n_quad']}, "
        f"ghost_quad={gg['n_quad']} (min s5/s1={gg['min_s5_s1']:.4f}, max cond={gg['max_cond2']:.2f}, res={gg['max_rel_res']:.3e}), "
        f"alg_quad={ac['n_quad']} (min s5/s1={ac['min_s5_s1']:.4f}, max cond={ac['max_cond2']:.2f}, res={ac['max_rel_res']:.3e})"
    )
    return out


def run_exp5_catemaco_causal() -> Dict[str, Any]:
    """
    Hold Catemaco S5 cloud and y_med split fixed and replace RHS of fallback/ray rows.

    Returns
    -------
    result : dict
        Original RMSE, exact-RHS fallback/ray RMSEs, boundary RMSEs, and max errors.
    """
    print("[5/8] Lake Catemaco S5 RHS-replacement causal diagnostic...")
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    p = _load_fresh_cloud("Catemaco", 5).p
    normals = Normals.estimate_cloud_normals(p)
    bc_types, u_ex, f_src, g_n, y_med = _mixed_poisson_setup(p, normals)
    K, vec = Gammas.assemble_operator_matrix(p, L, _NVEC, symmetric=False, spatial_order=2)
    K, c_neu, is_g = Ghost.apply_ghost_neumann(K, p, vec, L, bc_types, normals, spatial_order=2)
    is_neu = bc_types == 2
    is_fb = is_neu & (~is_g)
    # Two-point ray rows have exactly 2 nonzeros in CSR
    row_nnz = np.diff(K.indptr)
    is_ray = is_fb & (row_nnz == 2)

    rhs_orig = np.zeros(len(p), dtype=np.float64)
    rhs_orig[bc_types == 0] = f_src[bc_types == 0]
    rhs_orig[bc_types == 1] = u_ex[bc_types == 1]
    rhs_orig[is_g] = f_src[is_g] - c_neu[is_g] * g_n[is_g]
    rhs_orig[is_fb] = g_n[is_fb]

    K_ex = K.dot(u_ex)
    K_csc = K.tocsc()
    lu = splu(K_csc)

    def _eval(rhs_v: np.ndarray) -> Dict[str, float]:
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

    out = {
        "m": int(len(p)),
        "y_med": y_med,
        "n_neumann": int(np.sum(is_neu)),
        "n_fallback": int(np.sum(is_fb)),
        "n_ray_2pt": int(np.sum(is_ray)),
        "original": _eval(rhs_orig),
        "exact_rhs_all_10_fallbacks": _eval(rhs_no_fb),
        "exact_rhs_5_rays_only": _eval(rhs_no_ray),
    }
    print(
        f"  Original RMSE={out['original']['rmse']:.3e} (max={out['original']['max_abs']:.3f}) | "
        f"No 10 fb defects: RMSE={out['exact_rhs_all_10_fallbacks']['rmse']:.3e} "
        f"(max={out['exact_rhs_all_10_fallbacks']['max_abs']:.3e}) | "
        f"No 5 ray defects: RMSE={out['exact_rhs_5_rays_only']['rmse']:.3e} "
        f"(max={out['exact_rhs_5_rays_only']['max_abs']:.3e})"
    )
    return out


def run_exp6_pure_neumann_extended() -> Dict[str, Any]:
    """
    Recompute pure Neumann Lake Zirahuen audit with raw residuals for both pins.

    Attempts a certified left-null compatibility ratio at Scale 3 using ``svds``.

    Returns
    -------
    result : dict
        Per-scale residuals, mean-centered RMSEs, inter-pin difference, and compatibility ratios.
    """
    print("[6/8] Extended pure Neumann pinning audit (Lake Zirahuen S1..S5)...")
    L = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    for sc in range(1, 6):
        p = _load_fresh_cloud("Zirahuen", sc).p
        normals = Normals.estimate_cloud_normals(p)
        bc_types = np.where(p[:, 2] != 0, 2, 0).astype(np.int32)
        u_ex = np.cos(math.pi * p[:, 0]) * np.cos(math.pi * p[:, 1])
        f_src = -2.0 * (math.pi**2) * u_ex
        g_n = -math.pi * (
            normals[:, 0] * np.sin(math.pi * p[:, 0]) * np.cos(math.pi * p[:, 1])
            + normals[:, 1] * np.cos(math.pi * p[:, 0]) * np.sin(math.pi * p[:, 1])
        )
        K, vec = Gammas.assemble_operator_matrix(p, L, _NVEC, symmetric=False, spatial_order=2)
        K, c_neu, is_ghost = Ghost.apply_ghost_neumann(K, p, vec, L, bc_types, normals, spatial_order=2)
        is_fb = (bc_types == 2) & (~is_ghost)
        b = np.zeros(len(p), dtype=np.float64)
        b[bc_types == 0] = f_src[bc_types == 0]
        b[is_ghost] = f_src[is_ghost] - c_neu[is_ghost] * g_n[is_ghost]
        b[is_fb] = g_n[is_fb]

        inner = np.where(p[:, 2] == 0)[0]
        cx, cy = float(np.mean(p[inner, 0])), float(np.mean(p[inner, 1]))
        pin_c = int(inner[np.argmin(np.hypot(p[inner, 0] - cx, p[inner, 1] - cy))])

        def _solve_pin(r_pin: int) -> Tuple[np.ndarray, float, float, float]:
            Kp = K.tolil()
            Kp[r_pin, :] = 0.0
            Kp[r_pin, r_pin] = 1.0
            bp = b.copy()
            bp[r_pin] = 0.0
            u = spsolve(Kp.tocsc(), bp)
            err = u - u_ex
            err_c = err - float(np.mean(err))
            res = K.dot(u) - b
            raw_r = float(abs(res[r_pin]))
            k_rr = float(abs(K[r_pin, r_pin]))
            return u, float(np.sqrt(np.mean(err_c**2))), raw_r, raw_r / k_rr

        u0, rmse0, r0_raw, r0_norm = _solve_pin(0)
        uc, rmsec, rc_raw, rc_norm = _solve_pin(pin_c)
        diff_c = (u0 - float(np.mean(u0))) - (uc - float(np.mean(uc)))
        pin_diff_rms = float(np.sqrt(np.mean(diff_c**2)))

        # Sparse left nullspace vector ell = e_0 - A^{-T} k_0 (valid for all scales)
        K_csr = K.tocsr()
        k0 = K_csr.getrow(0).toarray().ravel()
        A_pin0 = K_csr.tolil()
        A_pin0[0, :] = 0.0
        A_pin0[0, 0] = 1.0
        luT = splu(A_pin0.tocsc().T.tocsc())
        ell = np.zeros(len(p), dtype=np.float64)
        ell[0] = 1.0
        ell -= luT.solve(k0)
        kt_fro_res = float(np.linalg.norm(K_csr.T.dot(ell)) / (spnorm(K_csr, "fro") * np.linalg.norm(ell)))
        compat_ratio = float(abs(np.dot(ell, b)) / (np.linalg.norm(ell) * np.linalg.norm(b)))
        compat: Dict[str, Any] = {
            "method": "sparse_pin0_transpose",
            "kt_rel_res_fro": kt_fro_res,
            "compat_ratio": compat_ratio,
        }
        if sc <= 2:
            _, sv, vt = np.linalg.svd(K.toarray().T)
            ell_svd = vt[-1]
            compat["svd_sigma_min_over_max"] = float(sv[-1] / sv[0])
            compat["svd_sigma_2nd_last_over_max"] = float(sv[-2] / sv[0])
            compat["svd_kt_rel_res"] = float(np.linalg.norm(K.T.dot(ell_svd)) / (sv[0] * np.linalg.norm(ell_svd)))
            compat["svd_compat_ratio"] = float(abs(np.dot(ell_svd, b)) / (np.linalg.norm(ell_svd) * np.linalg.norm(b)))

        rows.append(
            {
                "scale": sc,
                "m": int(len(p)),
                "pin_c_idx": pin_c,
                "pin0_rmse": rmse0,
                "pin0_raw_res": r0_raw,
                "pin0_norm_res": r0_norm,
                "cent_rmse": rmsec,
                "cent_raw_res": rc_raw,
                "cent_norm_res": rc_norm,
                "pin_diff_rms": pin_diff_rms,
                "compat": compat,
            }
        )
        c_str = f"compat={compat['compat_ratio']:.2e} (kt_fro={compat['kt_rel_res_fro']:.2e})"
        print(
            f"  S{sc}: pin0={rmse0:.2e} (|r0|={r0_raw:.2f}, norm={r0_norm:.2e}), "
            f"cent={rmsec:.2e} (|rc|={rc_raw:.2f}, norm={rc_norm:.2e}), "
            f"diff={pin_diff_rms:.2e}, {c_str}"
        )
    return {"lake": "Zirahuen", "scales": rows}


def run_exp7_transient_and_backends() -> Dict[str, Any]:
    """
    Summarize transient grids, late-scale spreads, S1 fallbacks, dt-halving, and backend diffs.

    Returns
    -------
    result : dict
        Grid stats, slope spreads, fallback counts, dt-halving check, and pointwise norms.
    """
    print("[7/8] Transient grids, p_{3-5} spreads, S1 fallbacks, dt-halving, backend diffs...")
    df3 = pd.read_csv(_HIST_V0133)
    df3_o2 = df3[(df3["spatial_order"] == 2) & (df3["problem"] != "Perturbation")].copy()
    df_p = pd.read_csv(_PERT_CORR)
    df_m = pd.concat([df3_o2, df_p], ignore_index=True, sort=False)
    cd = df_m[(df_m["config_id"] == "o2_spsolve") & (df_m["device"] == "cpu")]

    # 1. Transient step counts & dt at Scales 1 and 5
    trans_grids: Dict[str, Any] = {}
    for prob in ["Heat", "Heat_Neumann", "Advection_Diffusion", "Advection_Reaction_Diffusion"]:
        gp = cd[cd["problem"] == prob]
        trans_grids[prob] = {}
        for sc in [1, 5]:
            gs = gp[gp["scale"] == sc]
            trans_grids[prob][f"S{sc}"] = {
                "t_steps_min": int(gs["t_steps"].min()),
                "t_steps_med": float(gs["t_steps"].median()),
                "t_steps_max": int(gs["t_steps"].max()),
                "dt_min": float(gs["dt"].min()),
                "dt_med": float(gs["dt"].median()),
                "dt_max": float(gs["dt"].max()),
            }
        print(
            f"  Grid {prob:28s}: S1 steps={trans_grids[prob]['S1']['t_steps_min']}-"
            f"{trans_grids[prob]['S1']['t_steps_max']} (med {trans_grids[prob]['S1']['t_steps_med']:.0f}), "
            f"S5 steps={trans_grids[prob]['S5']['t_steps_min']}-"
            f"{trans_grids[prob]['S5']['t_steps_max']} (med {trans_grids[prob]['S5']['t_steps_med']:.0f})"
        )

    # 2. Late-scale p_{3-5} spread for all 7 non-wave families
    p35_spreads: Dict[str, Any] = {}
    for prob in [
        "Poisson", "Poisson_Neumann", "Perturbation", "Heat",
        "Heat_Neumann", "Advection_Diffusion", "Advection_Reaction_Diffusion",
    ]:
        gp = cd[cd["problem"] == prob]
        vals = []
        for _, lg in gp.groupby("lake"):
            l3 = lg[lg["scale"].isin([3, 4, 5])].sort_values("scale")
            vals.append(float(np.polyfit(np.log(l3["empirical_h"]), np.log(l3["rmse"]), 1)[0]))
        arr = np.asarray(vals, dtype=np.float64)
        p35_spreads[prob] = {
            "min": float(np.min(arr)),
            "q25": float(np.percentile(arr, 25)),
            "med": float(np.median(arr)),
            "q75": float(np.percentile(arr, 75)),
            "max": float(np.max(arr)),
        }
    print(
        f"  p_{{3-5}} Poisson_Neumann: min={p35_spreads['Poisson_Neumann']['min']:.2f}, "
        f"IQR=[{p35_spreads['Poisson_Neumann']['q25']:.2f}, {p35_spreads['Poisson_Neumann']['q75']:.2f}], "
        f"max={p35_spreads['Poisson_Neumann']['max']:.2f}"
    )
    print(
        f"  p_{{3-5}} Heat_Neumann:    min={p35_spreads['Heat_Neumann']['min']:.2f}, "
        f"IQR=[{p35_spreads['Heat_Neumann']['q25']:.2f}, {p35_spreads['Heat_Neumann']['q75']:.2f}], "
        f"max={p35_spreads['Heat_Neumann']['max']:.2f}"
    )

    # 3. Scale 1 fallback counts across all 20 lakes for Poisson_Neumann and Heat_Neumann
    s1_fb: Dict[str, Any] = {}
    L_p = np.array([0.0, 0.0, 2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    L_h = np.array([0.0, 0.0, 0.4, 0.0, 0.4, 0.0], dtype=np.float64)
    for prob, L_op in [("Poisson_Neumann", L_p), ("Heat_Neumann", L_h)]:
        tot_n = tot_f = max_f = n_lakes_with_fb = 0
        for lake in sorted(_MANIFEST["lakes"].keys()):
            p = _load_fresh_cloud(lake, 1).p
            normals = Normals.estimate_cloud_normals(p)
            bc_types, _, _, _, _ = _mixed_poisson_setup(p, normals)
            K, vec = Gammas.assemble_operator_matrix(p, L_op, _NVEC, symmetric=False, spatial_order=2)
            _, _, is_g = Ghost.apply_ghost_neumann(K, p, vec, L_op, bc_types, normals, spatial_order=2)
            nn = int(np.sum(bc_types == 2))
            nf = int(np.sum((bc_types == 2) & (~is_g)))
            tot_n += nn
            tot_f += nf
            max_f = max(max_f, nf)
            if nf > 0:
                n_lakes_with_fb += 1
        s1_fb[prob] = {
            "total_neumann": tot_n,
            "total_fallback": tot_f,
            "fallback_pct": 100.0 * tot_f / tot_n,
            "lakes_with_fallback": n_lakes_with_fb,
            "max_per_lake": max_f,
        }
        print(f"  S1 fallbacks {prob:16s}: {tot_f}/{tot_n} ({100*tot_f/tot_n:.2f}%), lakes={n_lakes_with_fb}/20, max={max_f}")

    # 4. Mixed Heat dt-halving control on Lake Zirahuen Scales 3, 4, 5
    dt_half_rows = []
    for sc in [3, 4, 5]:
        cl1 = _load_fresh_cloud("Zirahuen", sc)
        pr1 = build_problem("Heat_Neumann", cl1)
        _, h_avg = compute_node_spacing(cl1.p)
        r1 = Solver(
            pr1.domain, pr1.pde, implicit=True, lam=0.5, spatial_order=2, nvec=_NVEC,
            cfl=0.5, linear_solver="spsolve", verbose=False,
        ).solve(t_span=pr1.t_span)
        T1 = np.linspace(pr1.t_span[0], pr1.t_span[1], r1.solution.shape[1])
        dt1 = float(T1[1] - T1[0])
        u_ex1 = pr1.exact_fn(cl1.p, T1)
        rmse1 = float(compute_error_metrics(cl1.p, r1.neighbors, r1.solution, u_ex1)["rmse"])

        cl2 = _load_fresh_cloud("Zirahuen", sc)
        pr2 = build_problem("Heat_Neumann", cl2)
        r2 = Solver(
            pr2.domain, pr2.pde, implicit=True, lam=0.5, spatial_order=2, nvec=_NVEC,
            cfl=0.5, linear_solver="spsolve", verbose=False,
        ).solve(t_span=pr2.t_span, dt=0.5 * dt1)
        # Evaluate halved run at the exact same physical time levels as r1
        u2_sub = r2.solution[:, ::2]
        assert u2_sub.shape == r1.solution.shape
        rmse2 = float(compute_error_metrics(cl2.p, r2.neighbors, u2_sub, u_ex1)["rmse"])
        diff_rms = float(np.sqrt(np.mean((r1.solution - u2_sub) ** 2)))
        dt_half_rows.append(
            {
                "scale": sc,
                "h_avg": float(h_avg),
                "dt_default": dt1,
                "t_steps_default": int(r1.solution.shape[1]),
                "rmse_default": rmse1,
                "rmse_half_dt_common_times": rmse2,
                "rms_diff_solutions": diff_rms,
                "ratio_half_over_default": rmse2 / rmse1,
            }
        )
    hs_d = [r["h_avg"] for r in dt_half_rows]
    slope_def = float(np.polyfit(np.log(hs_d), np.log([r["rmse_default"] for r in dt_half_rows]), 1)[0])
    slope_hlf = float(np.polyfit(np.log(hs_d), np.log([r["rmse_half_dt_common_times"] for r in dt_half_rows]), 1)[0])
    print(f"  Mixed Heat Zirahuen S3-S5 dt-halving: slope_default={slope_def:.3f}, slope_half_dt={slope_hlf:.3f}")

    # 5. Direct pointwise field differences on max-RMSE-gap backend pairs
    bw_out: Dict[str, Any] = {}
    for key, lake, sc, dev_b in [
        ("alchichica_s1_cpu_amg", "Alchichica", 1, "cpu"),
        ("ladoga_s4_cuda_amg", "Ladoga", 4, "cuda"),
    ]:
        cl_a = _load_fresh_cloud(lake, sc)
        pr_a = build_problem("Poisson_Neumann", cl_a)
        ra = Solver(
            pr_a.domain, pr_a.pde, device="cpu", nvec=_NVEC, spatial_order=2,
            linear_solver="spsolve", tol=1e-9, verbose=False,
        ).solve()
        cl_b = _load_fresh_cloud(lake, sc)
        pr_b = build_problem("Poisson_Neumann", cl_b)
        rb = Solver(
            pr_b.domain, pr_b.pde, device=dev_b, nvec=_NVEC, spatial_order=2,
            linear_solver="amg", tol=1e-9, verbose=False,
        ).solve()
        u_ex = pr_a.exact_fn(cl_a.p, None)
        rmse_a = float(np.sqrt(np.mean((ra.solution - u_ex) ** 2)))
        rmse_b = float(np.sqrt(np.mean((rb.solution - u_ex) ** 2)))
        diff = ra.solution - rb.solution
        bw_out[key] = {
            "rmse_lu": rmse_a,
            "rmse_amg": rmse_b,
            "abs_rmse_gap": abs(rmse_a - rmse_b),
            "field_rms_diff": float(np.sqrt(np.mean(diff**2))),
            "field_max_abs_diff": float(np.max(np.abs(diff))),
            "amg_converged": bool(rb.converged),
            "amg_iterations": int(rb.iterations) if rb.iterations is not None else 0,
        }
        print(
            f"  Backend diff {key:24s}: |dRMSE|={bw_out[key]['abs_rmse_gap']:.3e}, "
            f"rms_diff={bw_out[key]['field_rms_diff']:.3e}, linf_diff={bw_out[key]['field_max_abs_diff']:.3e}"
        )

    return {
        "transient_grids": trans_grids,
        "p35_spreads": p35_spreads,
        "scale1_fallbacks": s1_fb,
        "mixed_heat_dt_halving": {
            "lake": "Zirahuen",
            "rows": dt_half_rows,
            "slope_s35_default": slope_def,
            "slope_s35_half_dt": slope_hlf,
        },
        "max_gap_backend_pointwise": bw_out,
    }


def run_exp8_perturbation_separate_moments() -> Dict[str, Any]:
    """
    Verify x^2 and y^2 operator moments separately for the singular perturbation operator.

    Returns
    -------
    result : dict
        Max absolute errors on interior nodes for diffusion-only and upwind-split operators.
    """
    print("[8/8] Separate x^2 and y^2 moment checks (Singular Perturbation, D=1e-5)...")
    D = 1e-5
    p = _load_fresh_cloud("Zirahuen", 3).p
    inn = np.where(p[:, 2] == 0)[0]
    x, y = p[:, 0], p[:, 1]
    L_full = np.array([1.0, 0.0, -2.0 * D, 0.0, -2.0 * D, 0.0], dtype=np.float64)
    L_diff = np.array([0.0, 0.0, -2.0 * D, 0.0, -2.0 * D, 0.0], dtype=np.float64)
    K_diff, _ = Gammas.assemble_operator_matrix(p, L_diff, _NVEC, upwind=False, spatial_order=2)
    K_split, _ = Gammas.assemble_operator_matrix(p, L_full, _NVEC, upwind=True, vel_sign=1.0, spatial_order=2)
    out = {
        "eps": D,
        "lake": "Zirahuen",
        "scale": 3,
        "n_int": int(len(inn)),
        "diff_only_x2_max_err": float(np.max(np.abs(K_diff.dot(x**2)[inn] - (-2.0 * D)))),
        "diff_only_y2_max_err": float(np.max(np.abs(K_diff.dot(y**2)[inn] - (-2.0 * D)))),
        "split_x_max_err": float(np.max(np.abs(K_split.dot(x)[inn] - 1.0))),
        "split_y_max_err": float(np.max(np.abs(K_split.dot(y)[inn] - 0.0))),
        "split_x2_max_err": float(np.max(np.abs(K_split.dot(x**2)[inn] - (2.0 * x[inn] - 2.0 * D)))),
        "split_y2_max_err": float(np.max(np.abs(K_split.dot(y**2)[inn] - (-2.0 * D)))),
    }
    print(f"  Moments: {out}")
    return out


def run_perturbation_corrected_o2() -> pd.DataFrame:
    """
    Rerun the 255 second-order singular perturbation cases with the verified ``-2*D`` operator.

    Executes ``o2_spsolve`` (CPU) and ``o2_amg`` (CPU) on all 20 lakes x 5 scales,
    plus CUDA ``o2_amg`` on the 5 showcase lakes at Scales 1-3 and all 20 lakes at
    Scales 4-5 when CUDA is available, writing ``results/metrics/perturbation_corrected_o2.csv``.

    Returns
    -------
    df : pandas.DataFrame
        Table matching the schema of ``results/metrics/perturbation_corrected_o2.csv``.
    """
    print("[perturbation] Running corrected (-2*D) second-order singular perturbation suite...")
    has_cuda = False
    try:
        import cupy as cp

        has_cuda = bool(cp.cuda.is_available())
    except Exception:
        has_cuda = False

    showcase_lakes = set(_MANIFEST.get("showcase_lakes", []))
    rows: List[Dict[str, Any]] = []
    for lake in sorted(_MANIFEST["lakes"].keys()):
        is_showcase = lake in showcase_lakes
        for sc in range(1, 6):
            configs: List[Tuple[str, str, str]] = [
                ("o2_spsolve", "spsolve", "cpu"),
                ("o2_amg", "amg", "cpu"),
            ]
            if has_cuda and (is_showcase or sc >= 4):
                configs.append(("o2_amg", "amg", "cuda"))
            for cfg_id, lin_solver, dev in configs:
                cl = _load_fresh_cloud(lake, sc)
                pr = build_problem("Perturbation", cl)
                _, h_avg = compute_node_spacing(cl.p)
                t0 = time.perf_counter()
                res = Solver(
                    pr.domain,
                    pr.pde,
                    spatial_order=2,
                    nvec=_NVEC,
                    linear_solver=lin_solver,
                    device=dev,
                    upwind=True,
                    tol=1e-9,
                    verbose=False,
                ).solve()
                dt_s = time.perf_counter() - t0
                u_ex = pr.exact_fn(cl.p, None)
                m_err = compute_error_metrics(cl.p, res.neighbors, res.solution, u_ex)
                rows.append(
                    {
                        "problem": "Perturbation",
                        "lake": lake,
                        "showcase": is_showcase,
                        "scale": sc,
                        "num_nodes": int(cl.p.shape[0]),
                        "empirical_h": round(float(h_avg), 6),
                        "config_id": cfg_id,
                        "spatial_order": 2,
                        "nvec": _NVEC,
                        "linear_solver": lin_solver,
                        "device": dev,
                        "upwind": True,
                        "converged": bool(res.converged),
                        "compute_time_s": float(dt_s),
                        "iterations": int(res.iterations) if res.iterations is not None else 1,
                        "rmse": float(m_err["rmse"]),
                        "area_rmse": float(m_err["area_rmse"]),
                        "max_abs_error": float(m_err["max_abs_error"]),
                        "rel_l2_error": float(m_err["rel_l2_error"]),
                        "status": "ok" if res.converged else "not_converged",
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(_PERT_CORR, index=False)
    s5_med = float(
        df[(df["config_id"] == "o2_spsolve") & (df["device"] == "cpu") & (df["scale"] == 5)][
            "rmse"
        ].median()
    )
    print(f"  Wrote {len(df)} rows to {_PERT_CORR} (S5 CPU LU median RMSE={s5_med:.3e})")
    return df


def main() -> None:
    """Parse CLI arguments, execute selected boundary studies, and save JSON summary."""
    exp_map = {
        "exp1": ("exp1_fixed_vs_guarded_ghost", run_exp1_fixed_vs_guarded_ghost),
        "exp1b": ("exp1b_unguarded_parabolic_amg", run_exp1b_unguarded_parabolic_amg),
        "exp2": ("exp2_frozen_interior_factorial", run_exp2_frozen_interior_factorial),
        "exp3": ("exp3_pooled_vs_separated_trees", run_exp3_pooled_vs_separated_trees),
        "exp4": ("exp4_full_ghost_census", run_exp4_full_ghost_census_and_deg2_residual),
        "exp5": ("exp5_catemaco_causal", run_exp5_catemaco_causal),
        "exp6": ("exp6_pure_neumann_extended", run_exp6_pure_neumann_extended),
        "exp7": ("exp7_transient_and_backends", run_exp7_transient_and_backends),
        "exp8": ("exp8_perturbation_moments", run_exp8_perturbation_separate_moments),
    }
    parser = argparse.ArgumentParser(
        description="Run boundary discretization, normal-estimation, and diagnostic studies."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(exp_map.keys()),
        default=None,
        help="Run only the listed experiments and merge into study_boundary_ablation.json.",
    )
    parser.add_argument(
        "--rerun-perturbation-o2",
        action="store_true",
        help="Rerun the 255 second-order Perturbation (-2*D) cases into perturbation_corrected_o2.csv.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.rerun_perturbation_o2:
        run_perturbation_corrected_o2()
        if args.only is None:
            return

    if args.only is not None:
        res = json.loads(_OUT_JSON.read_text(encoding="utf-8")) if _OUT_JSON.exists() else {}
        for key in args.only:
            json_key, fn = exp_map[key]
            res[json_key] = fn()
        res["runtime_s"] = time.perf_counter() - t0
        _OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nUPDATED {_OUT_JSON} ({', '.join(args.only)}) in {res['runtime_s']:.1f}s")
        return

    res = {json_key: fn() for json_key, fn in exp_map.values()}
    res["runtime_s"] = time.perf_counter() - t0
    _OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nALL BOUNDARY STUDIES SAVED to {_OUT_JSON} in {res['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
