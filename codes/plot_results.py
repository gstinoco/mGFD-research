"""
plot_results - Publication-Quality Figures and Summary Tables for mGFD Research

Overview:
    Consumes the structured CSV datasets in research/results/metrics/ and renders clean,
    colorblind-safe figures in research/results/figures/ covering:
      1. Log-log spatial convergence (O(h^2) unweighted vs O(h^2) Wendland C4 vs O(h^4) Wendland C4)
      2. 20-lake x 9-PDE accuracy improvement factor heatmap
      3. 6-kernel radial weight ablation (O(h^2) and O(h^4))
      4. 4th-order Biharmonic operator accuracy and coupled BVP convergence
      5. Meshless h-adaptivity efficiency (error vs total node count N)
      6. Linear solver & NativeAMG scaling across Scales 1..5 (CPU vs CUDA GPU)
      7. Scale 4 runtime & speedup comparison across all 9 PDEs

Public API:
    generate_all_figures    Render all available figures from research/results/metrics/.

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
import logging                                                                                                                          # Structured logging.
import os                                                                                                                               # Filesystem path utilities.
import sys                                                                                                                              # Local search pathing.
from typing import Dict, List                                                                                                           # Type hinting.

import matplotlib                                                                                                                       # Non-interactive backend setup.
matplotlib.use("Agg")                                                                                                                   # Headless plotting.
import matplotlib.pyplot as plt                                                                                                         # Plotting engine.
import numpy as np                                                                                                                      # Numerical aggregations.
import pandas as pd                                                                                                                     # Tabular metric ingestion.

_CODES_DIR    = os.path.dirname(os.path.abspath(__file__))                                                                              # research/codes directory.
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)                                                                                             # research/ directory.
if _CODES_DIR not in sys.path:                                                                                                          # Ensure metrics import resolves.
    sys.path.insert(0, _CODES_DIR)                                                                                                      # Prepend codes directory.

from metrics import compute_convergence_order                                                                                           # Log-log slope helper.

logger = logging.getLogger(__name__)                                                                                                    # Module logger.

_PALETTE: Dict[str, str] = {                                                                                                            # Colorblind-safe Okabe-Ito palette.
    "o2_unweighted": "#7f7f7f",                                                                                                         # Neutral slate gray.
    "o2_wendland": "#0072B2",                                                                                                           # Deep blue.
    "o4_wendland": "#D55E00",                                                                                                           # Vermilion orange.
    "cpu_spsolve": "#56B4E9",                                                                                                           # Sky blue.
    "cpu_ilu": "#CC79A7",                                                                                                               # Reddish purple.
    "cpu_amg": "#009E73",                                                                                                               # Bluish green.
    "cuda_amg": "#E69F00",                                                                                                              # Amber gold.
}                                                                                                                                       # End color palette.

_SHORT_PDE: Dict[str, str] = {                                                                                                          # Compact axis labels for 9 PDEs.
    "Poisson": "Poisson (Dir)",                                                                                                         # Short label.
    "Poisson_Neumann": "Poisson (Mix)",                                                                                                 # Short label.
    "Perturbation": "Perturbation",                                                                                                     # Short label.
    "Heat": "Heat (Dir)",                                                                                                               # Short label.
    "Heat_Neumann": "Heat (Mix)",                                                                                                       # Short label.
    "Advection_Diffusion": "Adv-Dif",                                                                                                   # Short label.
    "Advection_Reaction_Diffusion": "Adv-Reac-Dif",                                                                                     # Short label.
    "Wave": "Wave (Dir)",                                                                                                               # Short label.
    "Wave_Neumann": "Wave (Mix)",                                                                                                       # Short label.
}                                                                                                                                       # End short labels.

def _configure_style() -> None:                                                                                                         # Apply clean publication typography.
    """Configure consistent Matplotlib font, grid, and spine styling."""
    plt.rcParams.update({                                                                                                               # Global rcParams overrides.
        "font.size": 10,                                                                                                                # Base font size.
        "axes.titlesize": 11,                                                                                                           # Subplot title size.
        "axes.labelsize": 10,                                                                                                           # Axis label size.
        "legend.fontsize": 8.5,                                                                                                         # Legend font size.
        "axes.grid": True,                                                                                                              # Subtle grid enabled.
        "grid.alpha": 0.3,                                                                                                              # Soft grid opacity.
        "grid.linestyle": "--",                                                                                                         # Dashed grid style.
        "axes.spines.top": False,                                                                                                       # Clean top spine.
        "axes.spines.right": False,                                                                                                     # Clean right spine.
    })                                                                                                                                  # End rcParams update.

def plot_convergence_grid(df: pd.DataFrame, fig_dir: str) -> None:                                                                      # Fig 1: 3x3 log-log convergence.
    """Plot 3x3 log-log RMSE vs h convergence across all 9 PDEs (median across 20 lakes)."""
    ok   = df[(df["status"] == "ok") & (df["device"] == "cpu")].copy()                                                                  # Use CPU reference curves.
    pdes = list(_SHORT_PDE.keys())                                                                                                      # Ordered 9 PDE families.
    cfgs = [                                                                                                                            # Three headline accuracy tiers.
        ("o2_unweighted_spsolve", "O(h^2) Unweighted", _PALETTE["o2_unweighted"], "o", ":"),                                            # Historical baseline.
        ("o2_wendland_c4_spsolve", "O(h^2) Wendland C4", _PALETTE["o2_wendland"], "s", "--"),                                           # Smooth kernel O(h^2).
        ("o4_wendland_c4_spsolve", "O(h^4) Wendland C4", _PALETTE["o4_wendland"], "^", "-"),                                            # High-order O(h^4).
    ]                                                                                                                                   # End tier definitions.

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), dpi=260)                                                                       # 3x3 panel layout.
    for ax, prob in zip(axes.ravel(), pdes):                                                                                            # Populate each PDE subplot.
        sub_p = ok[ok["problem"] == prob]                                                                                               # Slice active PDE.
        for cfg_id, label, color, marker, ls in cfgs:                                                                                   # Plot each accuracy tier.
            sub_c = sub_p[sub_p["config_id"] == cfg_id]                                                                                 # Slice active configuration.
            if sub_c.empty:                                                                                                             # Skip missing configs.
                continue                                                                                                                # Next config.
            agg = sub_c.groupby("scale").agg(                                                                                           # Median + IQR across 20 lakes.
                h=("empirical_h", "median"),                                                                                            # Median spacing.
                med=("rmse", "median"),                                                                                                 # Median RMSE.
                q25=("rmse", lambda s: float(np.percentile(s, 25))),                                                                    # 25th percentile.
                q75=("rmse", lambda s: float(np.percentile(s, 75))),                                                                    # 75th percentile.
            ).sort_values("h", ascending=False)                                                                                         # Coarse to fine order.
            slope = compute_convergence_order(agg["h"].tolist(), agg["med"].tolist())                                                   # Empirical order p.
            tag   = f"{label} (p={slope:.2f})" if np.isfinite(slope) else label                                                         # Legend label with slope.
            ax.loglog(agg["h"], agg["med"], color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5, label=tag)         # Plot median curve.
            ax.fill_between(agg["h"], agg["q25"], agg["q75"], color=color, alpha=0.12)                                                  # Shaded interquartile band.
        ax.set_title(_SHORT_PDE[prob], fontweight="bold")                                                                               # Subplot title.
        ax.set_xlabel("Mean node spacing h")                                                                                            # X-axis label.
        ax.set_ylabel("RMSE")                                                                                                           # Y-axis label.
        ax.invert_xaxis()                                                                                                               # Refinement goes left to right.
        ax.legend(frameon=False, loc="best")                                                                                            # Clean subplot legend.

    fig.suptitle("Spatial Error Convergence Across 20 Real Lakes (Median + IQR)", fontsize=14, fontweight="bold", y=0.995)              # Master figure title.
    plt.tight_layout()                                                                                                                  # Adjust panel spacing.
    fig.savefig(os.path.join(fig_dir, "fig1_convergence_o2_vs_o4.png"), bbox_inches="tight")                                            # Save figure.
    plt.close(fig)                                                                                                                      # Free figure memory.

def plot_accuracy_gain_heatmap(df: pd.DataFrame, fig_dir: str) -> None:                                                                 # Fig 2: 20-lake x 9-PDE gain map.
    """Plot log10 accuracy improvement factor of O(h^4) Wendland C4 over O(h^2) Unweighted at finest scale."""
    cpu_ok       = df[(df["status"] == "ok") & (df["device"] == "cpu")]                                                                 # Successful CPU runs.
    finest_scale = int(cpu_ok["scale"].max())                                                                                           # Finest completed scale (4 or 5).
    ok           = cpu_ok[cpu_ok["scale"] == finest_scale].copy()                                                                       # Finest scale CPU runs.
    b2 = ok[ok["config_id"] == "o2_unweighted_spsolve"].pivot(index="lake", columns="problem", values="rmse")                           # Baseline O(h^2) RMSE table.
    b4 = ok[ok["config_id"] == "o4_wendland_c4_spsolve"].pivot(index="lake", columns="problem", values="rmse")                          # O(h^4) Wendland C4 RMSE table.
    if b2.empty or b4.empty:                                                                                                            # Guard incomplete data.
        return                                                                                                                          # Skip figure.

    pdes  = [p for p in _SHORT_PDE.keys() if p in b2.columns and p in b4.columns]                                                       # Ordered PDE columns.
    ratio = (b2[pdes] / b4[pdes]).replace([np.inf, -np.inf], np.nan)                                                                    # Accuracy gain factor (>1 better).
    log_r = np.log10(np.clip(ratio.to_numpy(dtype=float), 1e-2, 1e6))                                                                   # Log10 gain matrix for colormap.

    fig, ax = plt.subplots(figsize=(12.5, 8.2), dpi=260)                                                                                # Heatmap canvas.
    im      = ax.imshow(log_r, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(3.5, float(np.nanpercentile(log_r, 95))))               # Render log10 heatmap.
    ax.set_xticks(range(len(pdes)))                                                                                                     # X ticks.
    ax.set_xticklabels([_SHORT_PDE[p] for p in pdes], rotation=28, ha="right")                                                          # Short PDE names.
    ax.set_yticks(range(len(ratio.index)))                                                                                              # Y ticks.
    ax.set_yticklabels(list(ratio.index))                                                                                               # All 20 lake names.

    for i in range(log_r.shape[0]):                                                                                                     # Annotate exact gain factors.
        for j in range(log_r.shape[1]):                                                                                                 # Each lake-PDE cell.
            val = float(ratio.iloc[i, j])                                                                                               # Raw gain ratio.
            if np.isfinite(val):                                                                                                        # Skip NaNs.
                if val >= 1e6:                                                                                                          # Compact million-fold label.
                    txt = f"{val / 1e6:.2f}Mx"                                                                                          # Millions string.
                elif val >= 1e4:                                                                                                        # Compact thousand-fold label.
                    txt = f"{val / 1e3:.0f}kx"                                                                                          # Thousands string.
                elif val >= 10.0:                                                                                                       # Compact integer gain.
                    txt = f"{val:.0f}x"                                                                                                 # Integer string.
                else:                                                                                                                   # Sub-10x decimal gain.
                    txt = f"{val:.1f}x"                                                                                                 # One-decimal string.
                col = "white" if log_r[i, j] > 2.0 else "#1a1a1a"                                                                       # High-contrast text color.
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col, fontweight="bold")                                # Cell annotation.

    cbar = fig.colorbar(im, ax=ax, pad=0.02)                                                                                            # Add colorbar.
    cbar.set_label("log10(RMSE_O2_unweighted / RMSE_O4_wendland_c4)")                                                                   # Colorbar label.
    ax.set_title(f"Scale {finest_scale} Accuracy Improvement Factor: O(h^4) Wendland C4 vs O(h^2) Unweighted (20 Lakes)", fontweight="bold")  # Title.
    ax.grid(False)                                                                                                                      # Disable dashed lines on heatmap.
    plt.tight_layout()                                                                                                                  # Tighten figure layout.
    fig.savefig(os.path.join(fig_dir, "fig2_accuracy_gain_heatmap.png"), bbox_inches="tight")                                           # Save figure.
    plt.close(fig)                                                                                                                      # Release figure.

def plot_kernel_ablation(metrics_dir: str, fig_dir: str) -> None:                                                                       # Fig 3: 6-kernel ablation chart.
    """Plot median RMSE across all 6 radial weight kernels at O(h^2) and O(h^4) (Scale 3)."""
    csv_path = os.path.join(metrics_dir, "study_weight_kernels.csv")                                                                    # Study 1 CSV path.
    if not os.path.exists(csv_path):                                                                                                    # Guard missing study file.
        return                                                                                                                          # Skip figure.

    df      = pd.read_csv(csv_path)                                                                                                     # Load kernel ablation data.
    sub     = df[df["scale"] == df["scale"].max()]                                                                                      # Finest study scale (Scale 3).
    pdes    = list(sub["problem"].unique())                                                                                             # Evaluated PDEs.
    kernels = ["unweighted", "inverse_distance", "wendland_c2", "wendland_c4", "cubic_spline", "quartic_spline"]                        # Canonical kernel order.
    k_short = ["Unw.", "InvDist", "Wend C2", "Wend C4", "Cubic", "Quartic"]                                                             # Compact X labels.

    fig, axes = plt.subplots(1, len(pdes), figsize=(15.5, 4.2), dpi=260)                                                                # Horizontal 5-panel row.
    x_pos     = np.arange(len(kernels))                                                                                                 # Bar X positions.
    width     = 0.36                                                                                                                    # Paired bar width.

    for ax, prob in zip(axes, pdes):                                                                                                    # Plot each PDE panel.
        sp = sub[sub["problem"] == prob]                                                                                                # Slice PDE data.
        v2 = [float(sp[(sp["spatial_order"] == 2) & (sp["weight_kernel"] == k)]["rmse"].median()) for k in kernels]                     # O(h^2) medians.
        v4 = [float(sp[(sp["spatial_order"] == 4) & (sp["weight_kernel"] == k)]["rmse"].median()) for k in kernels]                     # O(h^4) medians.
        ax.bar(x_pos - width / 2, v2, width=width, color=_PALETTE["o2_wendland"], label="O(h^2)")                                       # O(h^2) bars.
        ax.bar(x_pos + width / 2, v4, width=width, color=_PALETTE["o4_wendland"], label="O(h^4)")                                       # O(h^4) bars.
        ax.set_yscale("log")                                                                                                            # Log error scale.
        ax.set_xticks(x_pos)                                                                                                            # Kernel tick positions.
        ax.set_xticklabels(k_short, rotation=32, ha="right", fontsize=8)                                                                # Kernel names.
        ax.set_title(_SHORT_PDE.get(prob, prob), fontweight="bold")                                                                     # Panel title.
        if ax is axes[0]:                                                                                                               # Label leftmost Y axis.
            ax.set_ylabel("Median RMSE (5 representative lakes)")                                                                       # Y-axis label.
            y_lo, y_hi = ax.get_ylim()                                                                                                  # Current log axis bounds.
            ax.set_ylim(y_lo, y_hi * 4.5)                                                                                               # Top headroom for legend.
            ax.legend(frameon=False, loc="upper right")                                                                                 # Non-overlapping legend.

    fig.suptitle("Radial Weight Kernel Ablation at Scale 3: O(h^2) vs O(h^4)", fontsize=13, fontweight="bold")                          # Main title.
    plt.tight_layout()                                                                                                                  # Clean layout.
    fig.savefig(os.path.join(fig_dir, "fig3_weight_kernel_ablation.png"), bbox_inches="tight")                                          # Save figure.
    plt.close(fig)                                                                                                                      # Release figure.

def plot_biharmonic(metrics_dir: str, fig_dir: str) -> None:                                                                            # Fig 4: Biharmonic convergence.
    """Plot direct 14/15-term Biharmonic operator accuracy and coupled BVP O(h^2) vs O(h^4) convergence."""
    csv_path = os.path.join(metrics_dir, "study_biharmonic.csv")                                                                        # Study 2 CSV path.
    if not os.path.exists(csv_path):                                                                                                    # Guard missing file.
        return                                                                                                                          # Skip figure.

    df        = pd.read_csv(csv_path)                                                                                                   # Load Biharmonic study CSV.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=260)                                                                        # 2-panel side-by-side figure.

    # Panel A: Direct 14-term & 15-term operator accuracy
    ax0 = axes[0]                                                                                                                       # Left subplot.
    for mode, label, color, marker in (                                                                                                 # Direct operator curves.
        ("direct_operator_14", "Direct nabla^4 u (14-term)", _PALETTE["o4_wendland"], "^"),                                             # Pure Biharmonic.
        ("direct_operator_15_reaction", "Direct nabla^4 u + 3u (15-term)", _PALETTE["o2_wendland"], "s"),                               # Reaction Biharmonic.
    ):                                                                                                                                  # Loop direct modes.
        sub = df[df["mode"] == mode].groupby("scale").agg(h=("empirical_h", "median"), e=("rel_l2_error", "median")).sort_values("h", ascending=False)  # Median rel L2.
        if not sub.empty:                                                                                                               # Guard non-empty slice.
            p_ord = compute_convergence_order(sub["h"].tolist(), sub["e"].tolist())                                                     # Fitted slope.
            ax0.loglog(sub["h"], sub["e"], color=color, marker=marker, linewidth=2.0, label=f"{label} (p={p_ord:.2f})")                 # Plot convergence line.
    ax0.invert_xaxis()                                                                                                                  # Coarse to fine left-to-right.
    ax0.set_title("Direct 4th-Order Operator Evaluation", fontweight="bold")                                                            # Left title.
    ax0.set_xlabel("Mean node spacing h")                                                                                               # X label.
    ax0.set_ylabel("Relative L2 Error (median, 5 lakes)")                                                                               # Y label.
    ax0.legend(frameon=False)                                                                                                           # Legend.

    # Panel B: Coupled simply-supported Biharmonic BVP
    ax1 = axes[1]                                                                                                                       # Right subplot.
    for order, label, color, marker in (                                                                                                # O(h^2) vs O(h^4) BVP curves.
        (2, "Coupled BVP O(h^2) Wendland C4", _PALETTE["o2_wendland"], "s"),                                                            # 2nd-order coupled BVP.
        (4, "Coupled BVP O(h^4) Wendland C4", _PALETTE["o4_wendland"], "^"),                                                            # 4th-order coupled BVP.
    ):                                                                                                                                  # Loop orders.
        sub = df[(df["mode"] == "coupled_bvp") & (df["spatial_order"] == order)].groupby("scale").agg(                                  # Median RMSE per scale.
            h=("empirical_h", "median"), e=("rmse", "median"),                                                                          # Spacing & RMSE.
        ).sort_values("h", ascending=False)                                                                                             # Coarse to fine.
        if not sub.empty:                                                                                                               # Guard non-empty slice.
            p_ord = compute_convergence_order(sub["h"].tolist(), sub["e"].tolist())                                                     # Fitted slope.
            ax1.loglog(sub["h"], sub["e"], color=color, marker=marker, linewidth=2.0, label=f"{label} (p={p_ord:.2f})")                 # Plot BVP convergence.
    ax1.invert_xaxis()                                                                                                                  # Coarse to fine left-to-right.
    ax1.set_title("Coupled Simply-Supported Biharmonic BVP", fontweight="bold")                                                         # Right title.
    ax1.set_xlabel("Mean node spacing h")                                                                                               # X label.
    ax1.set_ylabel("Solution RMSE (median, 5 lakes)")                                                                                   # Y label.
    ax1.legend(frameon=False)                                                                                                           # Legend.

    fig.suptitle("Fourth-Order Biharmonic Study Across 5 Representative Lakes", fontsize=13, fontweight="bold")                         # Master title.
    plt.tight_layout()                                                                                                                  # Clean layout.
    fig.savefig(os.path.join(fig_dir, "fig4_biharmonic_convergence.png"), bbox_inches="tight")                                          # Save figure.
    plt.close(fig)                                                                                                                      # Release figure.

def plot_adaptivity(metrics_dir: str, fig_dir: str) -> None:                                                                            # Fig 5: h-adaptivity efficiency.
    """Plot error vs total node count N comparing solve_adaptive against uniform refinement."""
    csv_path = os.path.join(metrics_dir, "study_adaptivity.csv")                                                                        # Study 3 CSV path.
    if not os.path.exists(csv_path):                                                                                                    # Guard missing file.
        return                                                                                                                          # Skip figure.

    df    = pd.read_csv(csv_path)                                                                                                       # Load adaptivity results.
    lakes = list(df["lake"].unique())                                                                                                   # 5 representative lakes.
    fig, axes = plt.subplots(1, len(lakes), figsize=(16.0, 3.9), dpi=260)                                                               # 5-lake horizontal row.

    specs = [                                                                                                                           # Four plotted strategies.
        ("uniform", 2, "Uniform O(h^2)", _PALETTE["o2_wendland"], "o", "--"),                                                           # Uniform order 2.
        ("adaptive_dorfler", 2, "Adaptive O(h^2)", _PALETTE["cpu_amg"], "s", "-"),                                                      # Adaptive order 2.
        ("uniform", 4, "Uniform O(h^4)", _PALETTE["o4_wendland"], "^", "--"),                                                           # Uniform order 4.
        ("adaptive_dorfler", 4, "Adaptive O(h^4)", _PALETTE["cpu_ilu"], "D", "-"),                                                      # Adaptive order 4.
    ]                                                                                                                                   # End specs.

    for ax, lake in zip(axes, lakes):                                                                                                   # Plot each representative lake.
        sl = df[df["lake"] == lake]                                                                                                     # Slice lake data.
        for strat, order, label, color, marker, ls in specs:                                                                            # Plot all 4 curves.
            sc = sl[(sl["strategy"] == strat) & (sl["spatial_order"] == order)].sort_values("num_nodes")                                # Sort by node count.
            if not sc.empty:                                                                                                            # Guard non-empty slice.
                ax.loglog(sc["num_nodes"], sc["rmse"], color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5, label=label)  # Error vs N curve.
        ax.set_title(lake, fontweight="bold")                                                                                           # Lake title.
        ax.set_xlabel("Total nodes N")                                                                                                  # X label.
        if ax is axes[0]:                                                                                                               # Leftmost Y label & legend.
            ax.set_ylabel("RMSE (alpha=80 localized peak)")                                                                             # Y label.
            ax.legend(frameon=False, fontsize=7.5)                                                                                      # Compact legend.

    fig.suptitle("Meshless h-Adaptivity vs Uniform Refinement (Error vs Node Count N)", fontsize=13, fontweight="bold")                 # Master title.
    plt.tight_layout()                                                                                                                  # Clean spacing.
    fig.savefig(os.path.join(fig_dir, "fig5_h_adaptivity_efficiency.png"), bbox_inches="tight")                                         # Save figure.
    plt.close(fig)                                                                                                                      # Release figure.

def plot_amg_scaling(metrics_dir: str, fig_dir: str) -> None:                                                                           # Fig 6: Scales 1..5 solver scaling.
    """Plot runtime scaling (Scales 1..5) comparing spsolve, Krylov+ILU, CPU AMG, and CUDA AMG."""
    csv_path = os.path.join(metrics_dir, "study_amg_scaling.csv")                                                                       # Study 4 CSV path.
    if not os.path.exists(csv_path):                                                                                                    # Guard missing file.
        return                                                                                                                          # Skip figure.

    df              = pd.read_csv(csv_path)                                                                                             # Load scaling data.
    ok              = df[df["status"] == "ok"].copy()                                                                                   # Successful runs only.
    ok["t_step_s"]  = ok["compute_time_s"] / ok["t_steps"].clip(lower=1)                                                                # Amortized time per step (s).
    pdes            = ["Poisson", "Poisson_Neumann", "Perturbation", "Heat", "Wave"]                                                    # 5 scaling PDEs.

    fig, axes = plt.subplots(2, len(pdes), figsize=(16.5, 6.8), dpi=260)                                                                # 2 rows (O2/O4) x 5 PDEs.
    specs     = [                                                                                                                       # Solver lines to plot.
        ("spsolve", "none", "cpu", "CPU spsolve", _PALETTE["cpu_spsolve"], "o", "--"),                                                  # Direct CPU baseline.
        ("cg", "ilu", "cpu", "CPU Krylov+ILU", _PALETTE["cpu_ilu"], "v", ":"),                                                          # Krylov + ILU CPU.
        ("bicgstab", "ilu", "cpu", "CPU Krylov+ILU", _PALETTE["cpu_ilu"], "v", ":"),                                                    # BiCGSTAB + ILU for Perturb.
        ("amg", "amg", "cpu", "CPU NativeAMG", _PALETTE["cpu_amg"], "s", "-"),                                                          # NativeAMG CPU.
        ("amg", "amg", "cuda", "CUDA NativeAMG", _PALETTE["cuda_amg"], "^", "-"),                                                       # NativeAMG CUDA GPU.
    ]                                                                                                                                   # End solver lines.

    for r_idx, order in enumerate((2, 4)):                                                                                              # Row 0 = O(h^2), Row 1 = O(h^4).
        for c_idx, prob in enumerate(pdes):                                                                                             # Columns = 5 PDEs.
            ax  = axes[r_idx, c_idx]                                                                                                    # Target subplot.
            sub = ok[(ok["spatial_order"] == order) & (ok["problem"] == prob)]                                                          # Slice order & PDE.
            plotted_labels: List[str] = []                                                                                              # Avoid duplicate ILU legend entries.
            for lin_s, pre, dev, label, color, marker, ls in specs:                                                                     # Plot matching solvers.
                sc = sub[(sub["linear_solver"] == lin_s) & (sub["preconditioner"] == pre) & (sub["device"] == dev)]                     # Filter solver.
                if sc.empty:                                                                                                            # Skip missing solver rows.
                    continue                                                                                                            # Next solver.
                agg = sc.groupby("scale").agg(n=("num_nodes", "median"), t=("t_step_s", "median")).sort_values("n")                     # Median per-step scaling curve.
                lbl = label if label not in plotted_labels else "_nolegend_"                                                            # Deduplicate legend label.
                plotted_labels.append(label)                                                                                            # Track used label.
                ax.loglog(agg["n"], agg["t"], color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=5, label=lbl)         # Runtime vs N line.
            if r_idx == 0:                                                                                                              # Column header on top row.
                ax.set_title(_SHORT_PDE.get(prob, prob), fontweight="bold")                                                             # PDE title.
            if c_idx == 0:                                                                                                              # Row label on left column.
                ax.set_ylabel(f"O(h^{order}) Time / Step (s)")                                                                          # Y-axis label.
            if r_idx == 1:                                                                                                              # X label on bottom row.
                ax.set_xlabel("Nodes N (Scales 1-5)")                                                                                   # X-axis label.
            if r_idx == 0 and c_idx == 0:                                                                                               # Legend on top-left panel.
                ax.legend(frameon=False, fontsize=7.5, loc="upper left")                                                                # Compact legend.

    fig.suptitle("Linear Solver & NativeAMG Scaling Across Scales 1 to 5 (Median over 5 Representative Lakes)", fontsize=13, fontweight="bold")  # Main title.
    plt.tight_layout()                                                                                                                  # Clean spacing.
    fig.savefig(os.path.join(fig_dir, "fig6_amg_scaling_cpu_vs_gpu.png"), bbox_inches="tight")                                          # Save figure.
    plt.close(fig)                                                                                                                      # Release figure.

def plot_scale4_runtime_speedup(df: pd.DataFrame, fig_dir: str) -> None:                                                                # Fig 7: Finest-scale speedup.
    """Plot finest-scale median runtime speedup of CPU AMG and CUDA AMG vs CPU spsolve across all 9 PDEs."""
    all_ok       = df[df["status"] == "ok"]                                                                                             # Successful runs.
    finest_scale = int(all_ok["scale"].max())                                                                                           # Finest completed scale (4 or 5).
    ok           = all_ok[all_ok["scale"] == finest_scale].copy()                                                                       # Finest-scale runs.
    pdes         = list(_SHORT_PDE.keys())                                                                                              # All 9 PDE families.

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=260)                                                                        # O(h^2) and O(h^4) side-by-side.
    x_pos     = np.arange(len(pdes))                                                                                                    # Bar X positions.
    width     = 0.36                                                                                                                    # Paired bar width.

    for ax, (order, base_cfg, amg_cfg) in zip(                                                                                          # Left = O(h^2), Right = O(h^4).
        axes,
        [
            (2, "o2_wendland_c4_spsolve", "o2_wendland_c4_amg"),                                                                        # Order 2 direct vs AMG.
            (4, "o4_wendland_c4_spsolve", "o4_wendland_c4_amg"),                                                                        # Order 4 direct vs AMG.
        ],
    ):                                                                                                                                  # Loop orders.
        sp_cpu_amg: List[float]  = []                                                                                                   # Speedup CPU AMG / spsolve.
        sp_cuda_amg: List[float] = []                                                                                                   # Speedup CUDA AMG / spsolve.
        for prob in pdes:                                                                                                               # Compute median speedups per PDE.
            t_base = float(ok[(ok["problem"] == prob) & (ok["config_id"] == base_cfg) & (ok["device"] == "cpu")]["compute_time_s"].median())   # Direct CPU median.
            t_camg = float(ok[(ok["problem"] == prob) & (ok["config_id"] == amg_cfg) & (ok["device"] == "cpu")]["compute_time_s"].median())    # CPU AMG median.
            t_gamg = float(ok[(ok["problem"] == prob) & (ok["config_id"] == amg_cfg) & (ok["device"] == "cuda")]["compute_time_s"].median())   # CUDA AMG median.
            sp_cpu_amg.append(t_base / t_camg if (np.isfinite(t_base) and np.isfinite(t_camg) and t_camg > 0) else 0.0)                 # CPU AMG speedup ratio.
            sp_cuda_amg.append(t_base / t_gamg if (np.isfinite(t_base) and np.isfinite(t_gamg) and t_gamg > 0) else 0.0)                # CUDA AMG speedup ratio.

        ax.bar(x_pos - width / 2, sp_cpu_amg, width=width, color=_PALETTE["cpu_amg"], label="CPU NativeAMG")                            # CPU AMG bars.
        ax.bar(x_pos + width / 2, sp_cuda_amg, width=width, color=_PALETTE["cuda_amg"], label="CUDA NativeAMG")                         # CUDA AMG bars.
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label="CPU spsolve baseline (1.0x)")                            # Break-even line.
        ax.set_xticks(x_pos)                                                                                                            # X ticks.
        ax.set_xticklabels([_SHORT_PDE[p] for p in pdes], rotation=28, ha="right", fontsize=8.5)                                        # Short PDE names.
        ax.set_ylabel("Speedup vs CPU spsolve (higher is faster)")                                                                      # Y-axis label.
        ax.set_title(f"Scale {finest_scale} Speedup across 20 Lakes - O(h^{order}) Wendland C4", fontweight="bold")                     # Panel title.
        ax.legend(frameon=False, loc="best")                                                                                            # Clean legend.

    fig.suptitle(f"NativeAMG Speedup vs Direct SuperLU (spsolve) at Scale {finest_scale} Across All 9 PDE Families", fontsize=13, fontweight="bold")  # Master title.
    plt.tight_layout()                                                                                                                  # Clean spacing.
    fig.savefig(os.path.join(fig_dir, "fig7_cpu_vs_cuda_speedup.png"), bbox_inches="tight")                                             # Save figure.
    plt.close(fig)                                                                                                                      # Release figure.

def generate_all_figures(verbose: bool = True) -> None:                                                                                 # Generate full figure suite.
    """Render all publication figures from CSV files present in research/results/metrics/."""
    _configure_style()                                                                                                                  # Set publication typography.
    metrics_dir = os.path.join(_RESEARCH_DIR, "results", "metrics")                                                                     # Input metrics directory.
    fig_dir     = os.path.join(_RESEARCH_DIR, "results", "figures")                                                                     # Output figures directory.
    os.makedirs(fig_dir, exist_ok=True)                                                                                                 # Ensure figures folder exists.

    bench_csv = os.path.join(metrics_dir, "benchmark_results.csv")                                                                      # Master benchmark CSV path.
    if os.path.exists(bench_csv):                                                                                                       # Render benchmark figures.
        df_b = pd.read_csv(bench_csv)                                                                                                   # Load benchmark results.
        plot_convergence_grid(df_b, fig_dir)                                                                                            # Fig 1: 3x3 convergence.
        plot_accuracy_gain_heatmap(df_b, fig_dir)                                                                                       # Fig 2: 20x9 gain heatmap.
        plot_scale4_runtime_speedup(df_b, fig_dir)                                                                                      # Fig 7: Scale 4 speedups.
        if verbose:                                                                                                                     # Log generated benchmark figs.
            logger.info("Generated benchmark figures (fig1, fig2, fig7).")                                                              # Progress message.

    plot_kernel_ablation(metrics_dir, fig_dir)                                                                                          # Fig 3: 6-kernel ablation.
    plot_biharmonic(metrics_dir, fig_dir)                                                                                               # Fig 4: Biharmonic study.
    plot_adaptivity(metrics_dir, fig_dir)                                                                                               # Fig 5: h-adaptivity study.
    plot_amg_scaling(metrics_dir, fig_dir)                                                                                              # Fig 6: AMG scaling study.

    if verbose:                                                                                                                         # Final completion summary.
        pngs = sorted(f for f in os.listdir(fig_dir) if f.endswith(".png"))                                                             # List generated PNG figures.
        logger.info(f"Finished rendering {len(pngs)} figures in {fig_dir}: {pngs}")                                                     # Log figure roster.

def main() -> None:                                                                                                                     # CLI entrypoint.
    """Launch figure rendering from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")                                                                       # Configure info logger.
    generate_all_figures(verbose=True)                                                                                                  # Render all figures.

if __name__ == "__main__":                                                                                                              # Script execution guard.
    main()                                                                                                                              # Execute CLI.
