"""
codes.metrics - Standardized Accuracy and Convergence Metrics for mGFD Research

Overview:
    Computes uniform and area-weighted error metrics for stationary and transient
    meshless PDE solutions alongside empirical log-log spatial convergence orders.

Public API:
    compute_local_areas         Estimate local polygon areas around each node from vec.
    compute_error_metrics       Compute RMSE, area-weighted RMSE, L_inf, and relative L_2.
    compute_convergence_order   Fit empirical convergence rate p from (h, error) pairs.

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

from typing import Dict, Sequence

import numpy as np
from mGFD.utils import poly_area


def compute_local_areas(p: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """
    Compute local polygon area weights around each cloud node.

    Each node's valid neighbor indices are sorted angularly around the node before
    applying the shoelace polygon area formula. These overlapping neighbor-ring
    polygons provide heuristic local area weights around scattered nodes; normalizing
    by ``sum(area)`` makes constant errors exact (without claiming constant overlap
    near boundaries).

    Parameters
    ----------
    p : ndarray of float64, shape (m, 3)
        Point cloud array with columns ``[x, y, flag]``.
    vec : ndarray of int64, shape (m, nvec)
        Neighbor index table per node, with unused slots padded by ``-1``.

    Returns
    -------
    areas : ndarray of float64, shape (m,)
        Estimated local polygon area around each node.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    vec_arr = np.asarray(vec, dtype=np.int64)
    m = p_arr.shape[0]
    areas = np.zeros(m, dtype=np.float64)

    for i in range(m):
        nbrs = vec_arr[i][vec_arr[i] >= 0]
        if len(nbrs) < 3:
            continue
        dx = p_arr[nbrs, 0] - p_arr[i, 0]
        dy = p_arr[nbrs, 1] - p_arr[i, 1]
        order = np.argsort(np.arctan2(dy, dx))
        ring = nbrs[order]
        areas[i] = poly_area(p_arr[ring, 0], p_arr[ring, 1])

    return areas


def compute_error_metrics(
    p: np.ndarray, vec: np.ndarray, u_ap: np.ndarray, u_ex: np.ndarray
) -> Dict[str, float]:
    """
    Compute unweighted RMSE, area-weighted RMSE, ``L_inf``, and relative ``L_2`` errors.

    Supports both 1D stationary fields and 2D transient solution arrays. The current
    implementation normalizes ``area_rmse`` by ``sum(area)``; historical archived CSVs
    in ``results/metrics/`` retain the earlier ``1 / N`` normalization.

    Parameters
    ----------
    p : ndarray of float64, shape (m, 3)
        Point cloud array with columns ``[x, y, flag]``.
    vec : ndarray of int64, shape (m, nvec)
        Neighbor index table per node, with unused slots padded by ``-1``.
    u_ap : ndarray of float64, shape (m,) or (m, nt)
        Numerical solution evaluated on cloud nodes.
    u_ex : ndarray of float64, shape (m,) or (m, nt)
        Exact analytical solution matching the shape of ``u_ap``.

    Returns
    -------
    metrics : dict of str to float
        Dictionary containing ``"rmse"``, ``"area_rmse"``, ``"final_rmse"``,
        ``"max_abs_error"``, and ``"rel_l2_error"``.
    """
    # 1. Normalize solution arrays, compute residuals, and evaluate local areas
    ap = np.squeeze(np.asarray(u_ap, dtype=np.float64))
    ex = np.squeeze(np.asarray(u_ex, dtype=np.float64))
    diff = ap - ex
    area = compute_local_areas(p, vec)

    # 2. Compute stationary error metrics for 1D fields
    total_area = float(np.sum(area))
    if ap.ndim == 1:
        rmse = float(np.sqrt(np.mean(diff**2)))
        area_rmse = (
            float(np.sqrt(np.sum((diff**2) * area) / total_area)) if total_area > 0.0 else 0.0
        )
        max_abs = float(np.max(np.abs(diff)))
        ex_norm = float(np.linalg.norm(ex))
        rel_l2 = float(np.linalg.norm(diff) / ex_norm) if ex_norm > 0.0 else 0.0
        return {
            "rmse": rmse,
            "area_rmse": area_rmse,
            "final_rmse": rmse,
            "max_abs_error": max_abs,
            "rel_l2_error": rel_l2,
        }

    # 3. Compute time-averaged and final-step error metrics for transient fields
    per_step_rmse = np.sqrt(np.mean(diff**2, axis=0))
    per_step_area_rmse = (
        np.sqrt(np.sum((diff**2) * area[:, None], axis=0) / total_area)
        if total_area > 0.0
        else np.zeros(diff.shape[1], dtype=np.float64)
    )
    ex_norm = float(np.linalg.norm(ex))
    rel_l2 = float(np.linalg.norm(diff) / ex_norm) if ex_norm > 0.0 else 0.0

    return {
        "rmse": float(np.mean(per_step_rmse)),
        "area_rmse": float(np.mean(per_step_area_rmse)),
        "final_rmse": float(per_step_rmse[-1]),
        "max_abs_error": float(np.max(np.abs(diff))),
        "rel_l2_error": rel_l2,
    }


def compute_convergence_order(h_values: Sequence[float], errors: Sequence[float]) -> float:
    """
    Estimate empirical spatial convergence order ``p`` via log-log linear regression.

    Fits ``log(error) = p * log(h) + c`` over all positive finite ``(h, error)`` pairs.

    Parameters
    ----------
    h_values : sequence of float
        Characteristic nodal spacings ``h`` across refinement scales.
    errors : sequence of float
        Corresponding scalar error values measured at each scale.

    Returns
    -------
    order : float
        Estimated convergence slope ``p``, or ``nan`` when fewer than two valid pairs exist.
    """
    h_arr = np.asarray(h_values, dtype=np.float64)
    e_arr = np.asarray(errors, dtype=np.float64)
    valid = (h_arr > 0.0) & (e_arr > 0.0) & np.isfinite(h_arr) & np.isfinite(e_arr)
    if int(np.sum(valid)) < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(h_arr[valid]), np.log(e_arr[valid]), 1)
    return float(slope)
