"""
codes.plot_results - Publication-Quality Figures and Summary Tables for mGFD Research

Overview:
    Consumes the structured CSV datasets in results/metrics/ and renders clean,
    colorblind-safe figures in results/figures/ covering:
      1. Log-log spatial convergence (O(h^2) vs O(h^4))
      2. 20-lake x 9-PDE accuracy improvement factor heatmap
      3. 4th-order Biharmonic operator accuracy and coupled BVP convergence
      4. Meshless h-adaptivity efficiency (error vs total node count N)
      5. Linear solver & NativeAMG scaling across Scales 1..5 (CPU vs CUDA GPU)
      6. Scale 5 runtime & speedup comparison across all 9 PDEs

Public API:
    plot_convergence_grid       Plot 3x3 log-log RMSE vs h convergence across all 9 PDEs.
    plot_accuracy_gain_heatmap  Plot log10 accuracy improvement factor of O(h^4) over O(h^2).
    plot_biharmonic             Plot 4th-order Biharmonic operator and coupled BVP convergence.
    plot_adaptivity             Plot error vs node count for adaptive vs uniform refinement.
    plot_amg_scaling            Plot linear solver and NativeAMG runtime scaling across scales.
    plot_scale4_runtime_speedup Plot finest-scale median runtime speedup across all 9 PDEs.
    generate_all_figures        Render all available figures from results/metrics/.
    main                        CLI entry point for figure rendering.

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

import logging
import os
import sys
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
if _CODES_DIR not in sys.path:
    sys.path.insert(0, _CODES_DIR)

from metrics import compute_convergence_order  # noqa: E402

logger = logging.getLogger(__name__)

_PALETTE: Dict[str, str] = {
    "o2": "#0072B2",
    "o4": "#D55E00",
    "cpu_spsolve": "#56B4E9",
    "cpu_ilu": "#CC79A7",
    "cpu_amg": "#009E73",
    "cuda_amg": "#E69F00",
}

_SHORT_PDE: Dict[str, str] = {
    "Poisson": "Poisson (Dir)",
    "Poisson_Neumann": "Poisson (Mix)",
    "Perturbation": "Perturbation",
    "Heat": "Heat (Dir)",
    "Heat_Neumann": "Heat (Mix)",
    "Advection_Diffusion": "Adv-Dif",
    "Advection_Reaction_Diffusion": "Adv-Reac-Dif",
    "Wave": "Wave (Dir)",
    "Wave_Neumann": "Wave (Mix)",
}


def _configure_style() -> None:
    """
    Configure consistent Matplotlib font, grid, and spine styling.
    """
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _filter_converged(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with status=='ok' and converged==True (when present)."""
    mask = df["status"] == "ok"
    if "converged" in df.columns:
        mask = mask & (df["converged"].astype(str).str.lower() == "true")
    return df[mask].copy()


def plot_convergence_grid(df: pd.DataFrame, fig_dir: str) -> None:
    """
    Plot 3x3 log-log RMSE vs h convergence across all 9 PDEs.

    Aggregates median RMSE and interquartile ranges across the 20 lakes at
    each refinement scale for both second-order and fourth-order stencils.

    Parameters
    ----------
    df : pandas.DataFrame
        Master benchmark results table containing ``status``, ``device``,
        ``problem``, ``config_id``, ``scale``, ``empirical_h``, and ``rmse``.
    fig_dir : str
        Destination directory where ``fig1_convergence_o2_vs_o4.png`` is saved.
    """
    # 1. Filter valid converged CPU runs and define plot series
    ok = _filter_converged(df)
    ok = ok[ok["device"] == "cpu"].copy()
    pdes = list(_SHORT_PDE.keys())
    cfgs = [
        ("o2_spsolve", "O2", _PALETTE["o2"], "s", "--"),
        ("o4_spsolve", "O4", _PALETTE["o4"], "^", "-"),
    ]

    # 2. Aggregate per-scale medians and render 3x3 convergence panels
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), dpi=260)
    for ax, prob in zip(axes.ravel(), pdes):
        sub_p = ok[ok["problem"] == prob]
        for cfg_id, label, color, marker, ls in cfgs:
            sub_c = sub_p[sub_p["config_id"] == cfg_id]
            if sub_c.empty:
                continue
            agg = (
                sub_c.groupby("scale")
                .agg(
                    h=("empirical_h", "median"),
                    med=("rmse", "median"),
                    q25=("rmse", lambda s: float(np.percentile(s, 25))),
                    q75=("rmse", lambda s: float(np.percentile(s, 75))),
                )
                .sort_values("h", ascending=False)
            )
            lake_slopes = []
            for _, ldf in sub_c.groupby("lake"):
                ldf_s = ldf.sort_values("empirical_h", ascending=False)
                if len(ldf_s) >= 2:
                    sl = compute_convergence_order(
                        ldf_s["empirical_h"].tolist(), ldf_s["rmse"].tolist()
                    )
                    if np.isfinite(sl):
                        lake_slopes.append(sl)
            slope = float(np.median(lake_slopes)) if lake_slopes else float("nan")
            tag = f"{label} (p={slope:.2f})" if np.isfinite(slope) else label
            ax.loglog(
                agg["h"],
                agg["med"],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=5.5,
                label=tag,
            )
            ax.fill_between(agg["h"], agg["q25"], agg["q75"], color=color, alpha=0.12)
        ax.set_title(_SHORT_PDE[prob], fontweight="bold")
        ax.set_xlabel("Mean node spacing h")
        ax.set_ylabel("RMSE")
        ax.invert_xaxis()
        ax.legend(frameon=False, loc="best")

    # 3. Title layout and figure export
    fig.suptitle(
        "Spatial Error Convergence Across 20 Real Lakes (Median + IQR)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_convergence_o2_vs_o4.png"), bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_gain_heatmap(df: pd.DataFrame, fig_dir: str) -> None:
    """
    Plot log10 accuracy improvement factor of O(h^4) over O(h^2) at finest scale.

    Parameters
    ----------
    df : pandas.DataFrame
        Master benchmark results table containing ``status``, ``device``,
        ``scale``, ``config_id``, ``lake``, ``problem``, and ``rmse``.
    fig_dir : str
        Destination directory where ``fig2_accuracy_gain_heatmap.png`` is saved.
    """
    # 1. Extract finest-scale RMSE pivots and compute log10 ratios
    cpu_ok = _filter_converged(df)
    cpu_ok = cpu_ok[cpu_ok["device"] == "cpu"]
    finest_scale = int(cpu_ok["scale"].max())
    ok = cpu_ok[cpu_ok["scale"] == finest_scale].copy()
    b2 = ok[ok["config_id"] == "o2_spsolve"].pivot(index="lake", columns="problem", values="rmse")
    b4 = ok[ok["config_id"] == "o4_spsolve"].pivot(index="lake", columns="problem", values="rmse")
    if b2.empty or b4.empty:
        return

    pdes = [p for p in _SHORT_PDE.keys() if p in b2.columns and p in b4.columns]
    ratio = (b2[pdes] / b4[pdes]).replace([np.inf, -np.inf], np.nan)
    log_r = np.log10(np.clip(ratio.to_numpy(dtype=float), 1e-2, 1e6))

    # 2. Render heatmap grid and cell annotations
    fig, ax = plt.subplots(figsize=(12.5, 8.2), dpi=260)
    im = ax.imshow(
        log_r,
        cmap="YlGnBu",
        aspect="auto",
        vmin=0.0,
        vmax=max(3.5, float(np.nanpercentile(log_r, 95))),
    )
    ax.set_xticks(range(len(pdes)))
    ax.set_xticklabels([_SHORT_PDE[p] for p in pdes], rotation=28, ha="right")
    ax.set_yticks(range(len(ratio.index)))
    ax.set_yticklabels(list(ratio.index))

    for i in range(log_r.shape[0]):
        for j in range(log_r.shape[1]):
            val = float(ratio.iloc[i, j])
            if np.isfinite(val):
                if val >= 1e6:
                    txt = f"{val / 1e6:.2f}Mx"
                elif val >= 1e4:
                    txt = f"{val / 1e3:.0f}kx"
                elif val >= 10.0:
                    txt = f"{val:.0f}x"
                else:
                    txt = f"{val:.1f}x"
                col = "white" if log_r[i, j] > 2.0 else "#1a1a1a"
                ax.text(
                    j, i, txt, ha="center", va="center", fontsize=7.5, color=col, fontweight="bold"
                )

    # 3. Colorbar, title, and figure export
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("log10(RMSE_O2 / RMSE_O4)")
    ax.set_title(
        f"Scale {finest_scale} Accuracy Improvement Factor: O(h^4) vs O(h^2) mGFD (20 Lakes)",
        fontweight="bold",
    )
    ax.grid(False)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_accuracy_gain_heatmap.png"), bbox_inches="tight")
    plt.close(fig)


def plot_biharmonic(metrics_dir: str, fig_dir: str) -> None:
    """
    Plot direct Biharmonic operator accuracy and coupled BVP convergence.

    Compares direct 14-term and 15-term fourth-order Biharmonic operator
    evaluations alongside coupled simply-supported BVP solutions at O(h^2)
    and O(h^4).

    Parameters
    ----------
    metrics_dir : str
        Directory containing ``study_biharmonic.csv``.
    fig_dir : str
        Destination directory where ``fig3_biharmonic_convergence.png`` is saved.
    """
    # 1. Load Biharmonic study dataset
    csv_path = os.path.join(metrics_dir, "study_biharmonic.csv")
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=260)

    # 2. Panel A: direct 14-term and 15-term operator accuracy
    ax0 = axes[0]
    for mode, label, color, marker in (
        ("direct_operator_14", "Direct nabla^4 u (14-term)", _PALETTE["o4"], "^"),
        ("direct_operator_15_reaction", "Direct nabla^4 u + 3u (15-term)", _PALETTE["o2"], "s"),
    ):
        sub_raw = df[df["mode"] == mode]
        sub = (
            sub_raw.groupby("scale")
            .agg(h=("empirical_h", "median"), e=("rel_l2_error", "median"))
            .sort_values("h", ascending=False)
        )
        if not sub.empty:
            lslopes = []
            for _, ldf in sub_raw.groupby("lake"):
                ldf_s = ldf.sort_values("empirical_h", ascending=False)
                if len(ldf_s) >= 2:
                    sl = compute_convergence_order(
                        ldf_s["empirical_h"].tolist(), ldf_s["rel_l2_error"].tolist()
                    )
                    if np.isfinite(sl):
                        lslopes.append(sl)
            p_ord = float(np.median(lslopes)) if lslopes else float("nan")
            ax0.loglog(
                sub["h"],
                sub["e"],
                color=color,
                marker=marker,
                linewidth=2.0,
                label=f"{label} (p={p_ord:.2f})",
            )
    ax0.invert_xaxis()
    ax0.set_title("Direct 4th-Order Operator Evaluation", fontweight="bold")
    ax0.set_xlabel("Mean node spacing h")
    ax0.set_ylabel("Relative L2 Error (median, 5 lakes)")
    ax0.legend(frameon=False)

    # 3. Panel B: coupled simply-supported Biharmonic BVP convergence
    ax1 = axes[1]
    for order, label, color, marker in (
        (2, "Coupled BVP O(h^2)", _PALETTE["o2"], "s"),
        (4, "Coupled BVP O(h^4)", _PALETTE["o4"], "^"),
    ):
        sub_raw = df[(df["mode"] == "coupled_bvp") & (df["spatial_order"] == order)]
        sub = (
            sub_raw.groupby("scale")
            .agg(
                h=("empirical_h", "median"),
                e=("rmse", "median"),
            )
            .sort_values("h", ascending=False)
        )
        if not sub.empty:
            lslopes = []
            for _, ldf in sub_raw.groupby("lake"):
                ldf_s = ldf.sort_values("empirical_h", ascending=False)
                if len(ldf_s) >= 2:
                    sl = compute_convergence_order(
                        ldf_s["empirical_h"].tolist(), ldf_s["rmse"].tolist()
                    )
                    if np.isfinite(sl):
                        lslopes.append(sl)
            p_ord = float(np.median(lslopes)) if lslopes else float("nan")
            ax1.loglog(
                sub["h"],
                sub["e"],
                color=color,
                marker=marker,
                linewidth=2.0,
                label=f"{label} (p={p_ord:.2f})",
            )
    ax1.invert_xaxis()
    ax1.set_title("Coupled Simply-Supported Biharmonic BVP", fontweight="bold")
    ax1.set_xlabel("Mean node spacing h")
    ax1.set_ylabel("Solution RMSE (median, 5 lakes)")
    ax1.legend(frameon=False)

    # 4. Title layout and figure export
    fig.suptitle(
        "Fourth-Order Biharmonic Study Across 5 Representative Lakes",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_biharmonic_convergence.png"), bbox_inches="tight")
    plt.close(fig)


def plot_adaptivity(metrics_dir: str, fig_dir: str) -> None:
    """
    Plot error vs node count comparing ``solve_adaptive`` against uniform refinement.

    Parameters
    ----------
    metrics_dir : str
        Directory containing ``study_adaptivity.csv``.
    fig_dir : str
        Destination directory where ``fig4_h_adaptivity_efficiency.png`` is saved.
    """
    # 1. Load h-adaptivity metrics and define curve styles
    csv_path = os.path.join(metrics_dir, "study_adaptivity.csv")
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    lakes = list(df["lake"].unique())
    fig, axes = plt.subplots(1, len(lakes), figsize=(16.0, 3.9), dpi=260)

    specs = [
        ("uniform", 2, "Uniform O(h^2)", _PALETTE["o2"], "o", "--"),
        ("adaptive_dorfler", 2, "Adaptive O(h^2)", _PALETTE["cpu_amg"], "s", "-"),
        ("uniform", 4, "Uniform O(h^4)", _PALETTE["o4"], "^", "--"),
        ("adaptive_dorfler", 4, "Adaptive O(h^4)", _PALETTE["cpu_ilu"], "D", "-"),
    ]

    # 2. Plot RMSE vs node count for each representative lake
    for ax, lake in zip(axes, lakes):
        sl = df[df["lake"] == lake]
        for strat, order, label, color, marker, ls in specs:
            sc = sl[(sl["strategy"] == strat) & (sl["spatial_order"] == order)].sort_values(
                "num_nodes"
            )
            if not sc.empty:
                ax.loglog(
                    sc["num_nodes"],
                    sc["rmse"],
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.8,
                    markersize=5,
                    label=label,
                )
        ax.set_title(lake, fontweight="bold")
        ax.set_xlabel("Total nodes N")
        if ax is axes[0]:
            ax.set_ylabel("RMSE (alpha=80 localized peak)")
            ax.legend(frameon=False, fontsize=7.5)

    # 3. Title layout and figure export
    fig.suptitle(
        "Meshless h-Adaptivity vs Uniform Refinement (Error vs Node Count N)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_h_adaptivity_efficiency.png"), bbox_inches="tight")
    plt.close(fig)


def plot_amg_scaling(metrics_dir: str, fig_dir: str) -> None:
    """
    Plot runtime scaling across Scales 1..5 for direct, Krylov+ILU, and AMG solvers.

    Parameters
    ----------
    metrics_dir : str
        Directory containing ``study_amg_scaling.csv``.
    fig_dir : str
        Destination directory where ``fig5_amg_scaling_cpu_vs_gpu.png`` is saved.
    """
    # 1. Load scaling metrics and compute per-step runtime
    csv_path = os.path.join(metrics_dir, "study_amg_scaling.csv")
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    ok = _filter_converged(df)
    ok["t_step_s"] = ok["compute_time_s"] / (ok["t_steps"] - 1).clip(lower=1)
    pdes = ["Poisson", "Poisson_Neumann", "Perturbation", "Heat", "Wave"]

    # 2. Plot 2x5 scaling curves across spatial orders and PDEs
    fig, axes = plt.subplots(2, len(pdes), figsize=(16.5, 6.8), dpi=260)
    specs = [
        ("spsolve", "none", "cpu", "CPU spsolve", _PALETTE["cpu_spsolve"], "o", "--"),
        ("cg", "ilu", "cpu", "CPU Krylov+ILU", _PALETTE["cpu_ilu"], "v", ":"),
        ("bicgstab", "ilu", "cpu", "CPU Krylov+ILU", _PALETTE["cpu_ilu"], "v", ":"),
        ("amg", "amg", "cpu", "CPU NativeAMG", _PALETTE["cpu_amg"], "s", "-"),
        ("amg", "amg", "cuda", "CUDA NativeAMG", _PALETTE["cuda_amg"], "^", "-"),
    ]

    for r_idx, order in enumerate((2, 4)):
        for c_idx, prob in enumerate(pdes):
            ax = axes[r_idx, c_idx]
            sub = ok[(ok["spatial_order"] == order) & (ok["problem"] == prob)]
            plotted_labels: List[str] = []
            for lin_s, pre, dev, label, color, marker, ls in specs:
                sc = sub[
                    (sub["linear_solver"] == lin_s)
                    & (sub["preconditioner"] == pre)
                    & (sub["device"] == dev)
                ]
                if sc.empty:
                    continue
                agg = (
                    sc.groupby("scale")
                    .agg(n=("num_nodes", "median"), t=("t_step_s", "median"))
                    .sort_values("n")
                )
                lbl = label if label not in plotted_labels else "_nolegend_"
                plotted_labels.append(label)
                ax.loglog(
                    agg["n"],
                    agg["t"],
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.9,
                    markersize=5,
                    label=lbl,
                )
            if r_idx == 0:
                ax.set_title(_SHORT_PDE.get(prob, prob), fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"O{order} Time / step or solve (s)")
            if r_idx == 1:
                ax.set_xlabel("Nodes N (Scales 1-5)")
            if r_idx == 0 and c_idx == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    # 3. Title layout and figure export
    fig.suptitle(
        "Linear Solver & NativeAMG Scaling Across Scales 1 to 5 "
        "(Median over 5 Representative Lakes)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_amg_scaling_cpu_vs_gpu.png"), bbox_inches="tight")
    plt.close(fig)


def plot_scale4_runtime_speedup(df: pd.DataFrame, fig_dir: str) -> None:
    """
    Plot finest-scale median runtime speedup of CPU and CUDA AMG vs CPU spsolve.

    Parameters
    ----------
    df : pandas.DataFrame
        Master benchmark results table containing ``status``, ``scale``,
        ``problem``, ``config_id``, ``device``, and ``compute_time_s``.
    fig_dir : str
        Destination directory where ``fig6_cpu_vs_cuda_speedup.png`` is saved.
    """
    # 1. Select finest-scale converged runs and initialize subplots
    all_ok = _filter_converged(df)
    finest_scale = int(all_ok["scale"].max())
    ok = all_ok[all_ok["scale"] == finest_scale].copy()
    pdes = list(_SHORT_PDE.keys())

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=260)
    x_pos = np.arange(len(pdes))
    width = 0.36

    # 2. Compute matched-lake median speedups and draw grouped bar charts
    for ax, (order, base_cfg, amg_cfg) in zip(
        axes,
        [
            (2, "o2_spsolve", "o2_amg"),
            (4, "o4_spsolve", "o4_amg"),
        ],
    ):
        sp_cpu_amg: List[float] = []
        sp_cuda_amg: List[float] = []
        n_cpu_ok: List[int] = []
        n_cuda_ok: List[int] = []
        for prob in pdes:
            s_base = ok[
                (ok["problem"] == prob)
                & (ok["config_id"] == base_cfg)
                & (ok["device"] == "cpu")
            ].set_index("lake")["compute_time_s"]
            s_camg = ok[
                (ok["problem"] == prob)
                & (ok["config_id"] == amg_cfg)
                & (ok["device"] == "cpu")
            ].set_index("lake")["compute_time_s"]
            s_gamg = ok[
                (ok["problem"] == prob)
                & (ok["config_id"] == amg_cfg)
                & (ok["device"] == "cuda")
            ].set_index("lake")["compute_time_s"]

            m_cpu = s_base.index.intersection(s_camg.index)
            m_cuda = s_base.index.intersection(s_gamg.index)
            n_cpu_ok.append(len(m_cpu))
            n_cuda_ok.append(len(m_cuda))
            t_b_c = float(s_base.loc[m_cpu].median()) if len(m_cpu) else np.nan
            t_c = float(s_camg.loc[m_cpu].median()) if len(m_cpu) else np.nan
            t_b_g = float(s_base.loc[m_cuda].median()) if len(m_cuda) else np.nan
            t_g = float(s_gamg.loc[m_cuda].median()) if len(m_cuda) else np.nan
            sp_cpu_amg.append(t_b_c / t_c if (np.isfinite(t_b_c) and np.isfinite(t_c) and t_c > 0) else 0.0)
            sp_cuda_amg.append(t_b_g / t_g if (np.isfinite(t_b_g) and np.isfinite(t_g) and t_g > 0) else 0.0)

        bars_c = ax.bar(
            x_pos - width / 2,
            sp_cpu_amg,
            width=width,
            color=_PALETTE["cpu_amg"],
            label="CPU NativeAMG",
        )
        bars_g = ax.bar(
            x_pos + width / 2,
            sp_cuda_amg,
            width=width,
            color=_PALETTE["cuda_amg"],
            label="CUDA NativeAMG",
        )
        for bc, nc in zip(bars_c, n_cpu_ok):
            if nc < 20:
                ax.text(bc.get_x() + bc.get_width() / 2, bc.get_height() + 0.12, f"{nc}/20", ha="center", va="bottom", fontsize=6.5, color="#333333")
        for bg, ng in zip(bars_g, n_cuda_ok):
            if ng < 20:
                ax.text(bg.get_x() + bg.get_width() / 2, bg.get_height() + 0.12, f"{ng}/20", ha="center", va="bottom", fontsize=6.5, color="#333333")
        ax.axhline(
            1.0, color="#333333", linestyle="--", linewidth=1.2, label="CPU spsolve baseline (1.0x)"
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([_SHORT_PDE[p] for p in pdes], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel("Speedup vs CPU spsolve (higher is faster)")
        ax.set_title(
            f"Scale {finest_scale} Speedup (matched converged lakes) - O{order} mGFD",
            fontweight="bold",
        )
        ax.legend(frameon=False, loc="best")

    # 3. Title layout and figure export
    fig.suptitle(
        f"NativeAMG Speedup vs Direct SuperLU (spsolve) at Scale {finest_scale} "
        "Across All 9 PDE Families",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig6_cpu_vs_cuda_speedup.png"), bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(verbose: bool = True) -> None:
    """
    Render all publication figures from CSV files present in ``results/metrics/``.

    Parameters
    ----------
    verbose : bool, default=True
        Log progress and output figure counts when ``True``.
    """
    _configure_style()
    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")
    fig_dir = os.path.join(_RESEARCH_DIR, "results", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    bench_csv = os.path.join(metrics_dir, "benchmark_results.csv")
    if os.path.exists(bench_csv):
        df_b = pd.read_csv(bench_csv)
        plot_convergence_grid(df_b, fig_dir)
        plot_accuracy_gain_heatmap(df_b, fig_dir)
        plot_scale4_runtime_speedup(df_b, fig_dir)
        if verbose:
            logger.info("Generated benchmark figures (fig1, fig2, fig6).")

    plot_biharmonic(metrics_dir, fig_dir)
    plot_adaptivity(metrics_dir, fig_dir)
    plot_amg_scaling(metrics_dir, fig_dir)

    if verbose:
        pngs = sorted(f for f in os.listdir(fig_dir) if f.endswith(".png"))
        logger.info(f"Finished rendering {len(pngs)} figures in {fig_dir}: {pngs}")


def main() -> None:
    """
    Launch figure rendering from the command line.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    generate_all_figures(verbose=True)


if __name__ == "__main__":
    main()
