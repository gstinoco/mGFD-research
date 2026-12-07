"""
metrics - Standardized Accuracy and Convergence Metrics for mGFD Research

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
from typing import Dict, Sequence                                                                                                       # Type hinting.
import numpy as np                                                                                                                      # Numerical operations.

from mGFD.utils import poly_area                                                                                                        # Shoelace polygon area helper.

def compute_local_areas(p: np.ndarray, vec: np.ndarray) -> np.ndarray:                                                                  # Angularly sorted star areas.
    """
    compute_local_areas
    Compute local polygon area weights around each node by angularly sorting its valid
    neighbor ring before applying the shoelace formula.
    """
    p_arr   = np.asarray(p, dtype=np.float64)                                                                                           # Coordinate array (m, 2/3).
    vec_arr = np.asarray(vec, dtype=np.int64)                                                                                           # Neighbor matrix (m, nvec).
    m       = p_arr.shape[0]                                                                                                            # Node count.
    areas   = np.zeros(m, dtype=np.float64)                                                                                             # Per-node area weights.

    for i in range(m):                                                                                                                  # Evaluate each star polygon.
        nbrs = vec_arr[i][vec_arr[i] >= 0]                                                                                              # Strip -1 padding slots.
        if len(nbrs) < 3:                                                                                                               # Require at least 3 neighbors.
            continue                                                                                                                    # Leave area at 0.
        dx    = p_arr[nbrs, 0] - p_arr[i, 0]                                                                                            # Relative X offsets.
        dy    = p_arr[nbrs, 1] - p_arr[i, 1]                                                                                            # Relative Y offsets.
        order = np.argsort(np.arctan2(dy, dx))                                                                                          # Counter-clockwise angular sort.
        ring  = nbrs[order]                                                                                                             # Ordered perimeter indices.
        areas[i] = poly_area(p_arr[ring, 0], p_arr[ring, 1])                                                                            # Compute local star area.

    return areas                                                                                                                        # Return per-node area vector.

def compute_error_metrics(p: np.ndarray, vec: np.ndarray, u_ap: np.ndarray,                                                             # Unified stationary/transient errors.
                          u_ex: np.ndarray) -> Dict[str, float]:                                                                        # Return error metrics dict.
    """
    compute_error_metrics
    Compute standardized unweighted RMSE, area-weighted RMSE, L_inf max absolute error,
    and relative L_2 error for 1D stationary or 2D transient solutions.
    """
    ap   = np.squeeze(np.asarray(u_ap, dtype=np.float64))                                                                               # Approximate solution array.
    ex   = np.squeeze(np.asarray(u_ex, dtype=np.float64))                                                                               # Analytical reference array.
    diff = ap - ex                                                                                                                      # Pointwise error field.
    area = compute_local_areas(p, vec)                                                                                                  # Local polygon area weights.

    if ap.ndim == 1:                                                                                                                    # Stationary snapshot branch.
        rmse      = float(np.sqrt(np.mean(diff**2)))                                                                                    # Standard unweighted RMSE.
        area_rmse = float(np.sqrt(np.mean((diff**2) * area)))                                                                           # Area-weighted RMSE.
        max_abs   = float(np.max(np.abs(diff)))                                                                                         # L_inf error norm.
        ex_norm   = float(np.linalg.norm(ex))                                                                                           # Reference L_2 norm.
        rel_l2    = float(np.linalg.norm(diff) / ex_norm) if ex_norm > 0.0 else 0.0                                                     # Relative L_2 error.
        return {                                                                                                                        # Stationary metrics payload.
            "rmse": rmse,                                                                                                               # Unweighted RMSE.
            "area_rmse": area_rmse,                                                                                                     # Area-weighted RMSE.
            "final_rmse": rmse,                                                                                                         # Final-state RMSE alias.
            "max_abs_error": max_abs,                                                                                                   # Peak absolute error.
            "rel_l2_error": rel_l2,                                                                                                     # Relative L_2 error.
        }                                                                                                                               # End stationary metrics.

    per_step_rmse      = np.sqrt(np.mean(diff**2, axis=0))                                                                              # Per-step unweighted RMSE.
    per_step_area_rmse = np.sqrt(np.mean((diff**2) * area[:, None], axis=0))                                                            # Per-step area-weighted RMSE.
    ex_norm            = float(np.linalg.norm(ex))                                                                                      # Global space-time reference norm.
    rel_l2             = float(np.linalg.norm(diff) / ex_norm) if ex_norm > 0.0 else 0.0                                                # Global space-time relative L_2.

    return {                                                                                                                            # Transient metrics payload.
        "rmse": float(np.mean(per_step_rmse)),                                                                                          # Time-averaged unweighted RMSE.
        "area_rmse": float(np.mean(per_step_area_rmse)),                                                                                # Time-averaged area RMSE.
        "final_rmse": float(per_step_rmse[-1]),                                                                                         # Final time-step RMSE.
        "max_abs_error": float(np.max(np.abs(diff))),                                                                                   # Peak space-time absolute error.
        "rel_l2_error": rel_l2,                                                                                                         # Space-time relative L_2 error.
    }                                                                                                                                   # End transient metrics.

def compute_convergence_order(h_values: Sequence[float], errors: Sequence[float]) -> float:                                             # Empirical log-log convergence slope.
    """
    compute_convergence_order
    Estimate empirical spatial convergence order p via least-squares fit of
    log(error) = p * log(h) + c over positive finite error entries.
    """
    h_arr = np.asarray(h_values, dtype=np.float64)                                                                                      # Spacing vector.
    e_arr = np.asarray(errors, dtype=np.float64)                                                                                        # Error vector.
    valid = (h_arr > 0.0) & (e_arr > 0.0) & np.isfinite(h_arr) & np.isfinite(e_arr)                                                     # Valid positive entries mask.
    if int(np.sum(valid)) < 2:                                                                                                          # Require at least two scales.
        return float("nan")                                                                                                             # Insufficient points for slope.
    slope, _ = np.polyfit(np.log(h_arr[valid]), np.log(e_arr[valid]), 1)                                                                # Linear fit in log-log space.
    return float(slope)                                                                                                                 # Return empirical order p.
