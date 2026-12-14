"""
compare_versions - Cross-Version Accuracy and Performance Comparator for mGFD Research

Overview:
    Loads any two archived metric snapshots under ``results/history/<tag>/`` (or the
    active ``results/metrics/`` folder via ``latest``) and prints structured Markdown
    comparison tables for median RMSE, empirical convergence order, accuracy improvement
    factor, compute time speedup, and execution reliability across all 9 PDE families
    and the 3 focused scientific studies. Optionally renders a colorblind-safe comparison
    figure under ``results/figures/``.

Public API:
    compare_snapshots       Compare two metric directories and return a Markdown report.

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
import os
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)

_PROBLEM_ORDER: Tuple[str, ...] = (
    "Poisson",
    "Poisson_Neumann",
    "Perturbation",
    "Heat",
    "Heat_Neumann",
    "Advection_Diffusion",
    "Advection_Reaction_Diffusion",
    "Wave",
    "Wave_Neumann",
)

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


def _resolve_snapshot_dir(label: str) -> str:
    """Resolve a version tag (or ``latest`` / explicit directory path) to a metrics folder."""
    if label == "latest":
        return os.path.join(_RESEARCH_DIR, "results", "metrics")
    if os.path.isdir(label):
        return label
    hist_dir = os.path.join(_RESEARCH_DIR, "results", "history", label)
    if os.path.isdir(hist_dir):
        return hist_dir
    raise FileNotFoundError(
        f"Snapshot '{label}' not found under results/history/ or as an existing directory."
    )


def _load_meta(snap_dir: str, fallback_label: str) -> Dict[str, Any]:
    """Load ``metadata.json`` if present, otherwise return a minimal fallback dict."""
    meta_path = os.path.join(snap_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            return dict(json.load(fh))
    return {"tag": fallback_label, "mgfd_version": fallback_label}


def _fmt_ratio(val: float) -> str:
    """Format an accuracy or speed ratio cleanly."""
    if not np.isfinite(val):
        return "n/a"
    if val >= 1.0e6:
        return f"{val:.1e}x"
    if val >= 1000.0:
        return f"{val:,.0f}x"
    if val >= 100.0:
        return f"{val:.0f}x"
    if val >= 10.0:
        return f"{val:.1f}x"
    return f"{val:.2f}x"


def _render_comparison_figure(
    old_label: str,
    new_label: str,
    old_sum: pd.DataFrame,
    new_sum: pd.DataFrame,
    scale: int,
    out_path: str,
) -> None:
    """Render a side-by-side log-scale accuracy gain bar chart across all 9 PDEs."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    probs = [p for p in _PROBLEM_ORDER if p in set(new_sum["problem"])]
    ratios_o2: List[float] = []
    ratios_o4: List[float] = []

    for prob in probs:
        for cfg_id, bucket in (("o2_spsolve", ratios_o2), ("o4_spsolve", ratios_o4)):
            s_old = old_sum[
                (old_sum["problem"] == prob)
                & (old_sum["config_id"] == cfg_id)
                & (old_sum["device"] == "cpu")
                & (old_sum["scale"] == scale)
            ]
            s_new = new_sum[
                (new_sum["problem"] == prob)
                & (new_sum["config_id"] == cfg_id)
                & (new_sum["device"] == "cpu")
                & (new_sum["scale"] == scale)
            ]
            if len(s_old) and len(s_new):
                r = float(s_old["median_rmse"].iloc[0]) / max(
                    float(s_new["median_rmse"].iloc[0]), 1e-30
                )
                bucket.append(r)
            else:
                bucket.append(1.0)

    # Cap extreme blowup-to-converged bars on the visual axis so all 9 PDEs remain legible.
    all_ratios = ratios_o2 + ratios_o4
    finite_non_blowup = [r for r in all_ratios if np.isfinite(r) and r <= 1.0e7]
    raw_max = max(all_ratios, default=1.0)
    plot_cap = max(2.0e6, max(finite_non_blowup, default=1.0) * 3.0) if raw_max > 1.0e7 else raw_max

    plotted_o2 = [min(r, plot_cap) for r in ratios_o2]
    plotted_o4 = [min(r, plot_cap) for r in ratios_o4]

    y = np.arange(len(probs))
    height = 0.36
    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=180)
    bars_o2 = ax.barh(
        y + height / 2,
        plotted_o2,
        height=height,
        color="#0072B2",
        label=f"O(h^2) ({old_label} / {new_label})",
    )
    bars_o4 = ax.barh(
        y - height / 2,
        plotted_o4,
        height=height,
        color="#D55E00",
        label=f"O(h^4) ({old_label} / {new_label})",
    )
    ax.axvline(1.0, color="#333333", linewidth=1.0, linestyle="-")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([_SHORT_PDE.get(p, p) for p in probs])
    ax.invert_yaxis()
    ax.set_xlabel(f"Median RMSE improvement factor ({old_label} / {new_label}, Scale {scale})")
    ax.set_title(f"mGFD accuracy comparison: {old_label} vs {new_label} (20 lakes, Scale {scale})")

    for bars, raw_vals in ((bars_o2, ratios_o2), (bars_o4, ratios_o4)):
        for bar, raw_w in zip(bars, raw_vals):
            w = float(bar.get_width())
            label_txt = _fmt_ratio(raw_w)
            if raw_w > plot_cap:
                bar.set_hatch("//")
                bar.set_edgecolor("white")
                label_txt = f"{label_txt} ({old_label} diverged)"
            ax.text(
                w * 1.12,
                bar.get_y() + bar.get_height() / 2.0,
                label_txt,
                va="center",
                ha="left",
                fontsize=8,
            )

    min_r = min(all_ratios, default=1.0)
    right_pad = 120.0 if raw_max > 1.0e7 else 6.0
    ax.set_xlim(min(0.5, min_r * 0.7), max(2.0, min(raw_max, plot_cap) * right_pad))
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compare_snapshots(
    old_label: str,
    new_label: str,
    scale: int = 5,
    render_plot: bool = False,
) -> str:
    """Compare two benchmark snapshots and build a Markdown summary report.

    Parameters
    ----------
    old_label : str
        Baseline archive tag (e.g. ``"v0.13.1"``) or directory path.
    new_label : str
        Target archive tag (e.g. ``"v0.13.2"`` or ``"latest"``) or directory path.
    scale : int, default=5
        Refinement scale highlighted in the primary accuracy and timing tables.
    render_plot : bool, default=False
        When ``True``, save ``results/figures/fig_compare_<old>_vs_<new>.png``.

    Returns
    -------
    str
        Formatted Markdown comparison report.
    """
    old_dir = _resolve_snapshot_dir(old_label)
    new_dir = _resolve_snapshot_dir(new_label)
    old_meta = _load_meta(old_dir, old_label)
    new_meta = _load_meta(new_dir, new_label)

    old_res = pd.read_csv(os.path.join(old_dir, "benchmark_results.csv"))
    new_res = pd.read_csv(os.path.join(new_dir, "benchmark_results.csv"))
    old_sum = pd.read_csv(os.path.join(old_dir, "benchmark_summary_by_problem.csv"))
    new_sum = pd.read_csv(os.path.join(new_dir, "benchmark_summary_by_problem.csv"))
    old_ord = pd.read_csv(os.path.join(old_dir, "convergence_orders.csv"))
    new_ord = pd.read_csv(os.path.join(new_dir, "convergence_orders.csv"))

    lines: List[str] = []
    lines.append(f"# Comparison: {old_label} vs {new_label}")
    lines.append("")
    old_ok = int((old_res["status"] == "ok").sum())
    new_ok = int((new_res["status"] == "ok").sum())
    lines.append(
        f"- Baseline `{old_label}`: commit `{old_meta.get('mgfd_commit', 'n/a')}`, "
        f"recorded `{old_meta.get('recorded_at', 'n/a')}`, {old_ok}/{len(old_res)} ok rows."
    )
    lines.append(
        f"- Target `{new_label}`: commit `{new_meta.get('mgfd_commit', 'n/a')}`, "
        f"recorded `{new_meta.get('recorded_at', 'n/a')}`, {new_ok}/{len(new_res)} ok rows."
    )
    lines.append("")

    for cfg_id, title in (
        ("o2_spsolve", f"Second-order accuracy and convergence (`O2`, Scale {scale}, CPU)"),
        ("o4_spsolve", f"Fourth-order accuracy and convergence (`O4`, Scale {scale}, CPU)"),
        ("o4_amg", f"Fourth-order NativeAMG (`O4`, Scale {scale}, CUDA)"),
    ):
        dev = "cuda" if cfg_id == "o4_amg" else "cpu"
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"| Problem | {old_label} RMSE | {new_label} RMSE | Gain | "
            f"{old_label} order | {new_label} order | {old_label} time (s) | {new_label} time (s) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        for prob in _PROBLEM_ORDER:
            so = old_sum[
                (old_sum["problem"] == prob)
                & (old_sum["config_id"] == cfg_id)
                & (old_sum["device"] == dev)
                & (old_sum["scale"] == scale)
            ]
            sn = new_sum[
                (new_sum["problem"] == prob)
                & (new_sum["config_id"] == cfg_id)
                & (new_sum["device"] == dev)
                & (new_sum["scale"] == scale)
            ]
            if so.empty or sn.empty:
                continue
            eo = float(so["median_rmse"].iloc[0])
            en = float(sn["median_rmse"].iloc[0])
            to = float(so["median_time_s"].iloc[0])
            tn = float(sn["median_time_s"].iloc[0])
            gain = eo / max(en, 1e-30)

            oo = old_ord[
                (old_ord["problem"] == prob)
                & (old_ord["config_id"] == cfg_id)
                & (old_ord["device"] == dev)
            ]["order_rmse"]
            on = new_ord[
                (new_ord["problem"] == prob)
                & (new_ord["config_id"] == cfg_id)
                & (new_ord["device"] == dev)
            ]["order_rmse"]
            po = f"{float(oo.median()):.2f}" if len(oo) else "n/a"
            pn = f"{float(on.median()):.2f}" if len(on) else "n/a"

            lines.append(
                f"| `{prob}` | {eo:.2e} | {en:.2e} | {_fmt_ratio(gain)} | "
                f"{po} | {pn} | {to:.3f} | {tn:.3f} |"
            )
        lines.append("")

    if render_plot:
        out_fig = os.path.join(
            _RESEARCH_DIR, "results", "figures", f"fig_compare_{old_label}_vs_{new_label}.png"
        )
        _render_comparison_figure(old_label, new_label, old_sum, new_sum, scale, out_fig)
        lines.append(f"Saved comparison figure -> `{out_fig}`")

    return "\n".join(lines)


def main() -> None:
    """Parse CLI arguments and print a cross-version comparison report."""
    parser = argparse.ArgumentParser(
        description="Compare two archived mGFD-research metric snapshots."
    )
    parser.add_argument("old_version", help="Baseline version tag (e.g. v0.13.1).")
    parser.add_argument("new_version", help="Target version tag (e.g. v0.13.2 or latest).")
    parser.add_argument("--scale", type=int, default=5, help="Primary refinement scale (1..5).")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also save results/figures/fig_compare_<old>_vs_<new>.png.",
    )
    parser.add_argument("--out-md", default=None, help="Optional Markdown file path to write.")
    args = parser.parse_args()

    report = compare_snapshots(
        args.old_version, args.new_version, scale=args.scale, render_plot=args.plot
    )
    print(report)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")


if __name__ == "__main__":
    main()
