"""
codes.compare_versions - Cross-Version Accuracy and Performance Comparator

Overview:
    Loads any two archived metric snapshots under ``results/history/<tag>/`` (or the
    active ``results/metrics/`` folder via ``latest``) and prints structured Markdown
    comparison tables for median RMSE, empirical convergence order, accuracy improvement
    factor, compute time speedup, and execution reliability across all 9 PDE families
    and the 3 focused scientific studies. Optionally renders a colorblind-safe comparison
    figure under ``results/figures/``.

Public API:
    compare_snapshots       Compare two metric directories and return a Markdown report.
    main                    Parse CLI arguments and print a cross-version comparison report.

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
    """
    Resolve a version tag, ``latest``, or directory path to a metrics folder.

    Parameters
    ----------
    label : str
        Archive tag under ``results/history/``, ``"latest"``, or an explicit directory path.

    Returns
    -------
    snap_dir : str
        Resolved path to the snapshot directory.
    """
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
    """
    Load ``metadata.json`` from a snapshot directory or build a fallback mapping.

    Parameters
    ----------
    snap_dir : str
        Path to the snapshot directory.
    fallback_label : str
        Label stored as ``tag`` and ``mgfd_version`` when ``metadata.json`` is absent.

    Returns
    -------
    meta : dict of str to any
        Snapshot provenance metadata dictionary.
    """
    meta_path = os.path.join(snap_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            return dict(json.load(fh))
    return {"tag": fallback_label, "mgfd_version": fallback_label}


def _fmt_ratio(val: float) -> str:
    """
    Format an accuracy or speed ratio for table cells and plot annotations.

    Parameters
    ----------
    val : float
        Non-negative ratio value to format.

    Returns
    -------
    formatted : str
        Human-readable multiplier string ending in ``"x"``, or ``"n/a"`` if non-finite.
    """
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


def _render_speedup_figure(
    old_label: str,
    new_label: str,
    old_sum: pd.DataFrame,
    new_sum: pd.DataFrame,
    scale: int,
    out_path: str,
) -> None:
    """
    Render a side-by-side linear-scale wall-clock speedup bar chart across all 9 PDEs.

    Parameters
    ----------
    old_label : str
        Display label for the baseline snapshot.
    new_label : str
        Display label for the target snapshot.
    old_sum : pandas.DataFrame
        Baseline ``benchmark_summary_by_problem.csv`` table.
    new_sum : pandas.DataFrame
        Target ``benchmark_summary_by_problem.csv`` table.
    scale : int
        Refinement scale evaluated in the speedup bars.
    out_path : str
        Destination image file path.
    """
    # 1. Configure figure typography and axis styling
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

    # 2. Collect wall-clock speedup ratios across PDEs and solver series
    probs = [p for p in _PROBLEM_ORDER if p in set(new_sum["problem"])]
    series = [
        ("o4_spsolve", "cpu", "O(h^4) CPU spsolve", "#56B4E9"),
        ("o4_amg", "cpu", "O(h^4) CPU NativeAMG", "#0072B2"),
        ("o4_amg", "cuda", "O(h^4) CUDA NativeAMG", "#D55E00"),
    ]
    data: List[List[float]] = [[] for _ in series]

    for prob in probs:
        for idx, (cfg_id, dev, _lbl, _col) in enumerate(series):
            s_old = old_sum[
                (old_sum["problem"] == prob)
                & (old_sum["config_id"] == cfg_id)
                & (old_sum["device"] == dev)
                & (old_sum["scale"] == scale)
            ]
            s_new = new_sum[
                (new_sum["problem"] == prob)
                & (new_sum["config_id"] == cfg_id)
                & (new_sum["device"] == dev)
                & (new_sum["scale"] == scale)
            ]
            if len(s_old) and len(s_new):
                r = float(s_old["median_time_s"].iloc[0]) / max(
                    float(s_new["median_time_s"].iloc[0]), 1e-12
                )
                data[idx].append(r)
            else:
                data[idx].append(1.0)

    # 3. Plot horizontal grouped speedup bars and parity reference line
    y = np.arange(len(probs))
    height = 0.26
    offsets = (-height, 0.0, height)
    fig, ax = plt.subplots(figsize=(10.2, 6.0), dpi=180)
    bar_groups = []
    for idx, ((_cfg, _dev, label, color), offset) in enumerate(zip(series, offsets)):
        bars = ax.barh(
            y + offset,
            data[idx],
            height=height,
            color=color,
            label=label,
        )
        bar_groups.append((bars, data[idx]))

    ax.axvline(1.0, color="#333333", linewidth=1.1, linestyle="--", label="1.0x parity")
    ax.set_yticks(y)
    ax.set_yticklabels([_SHORT_PDE.get(p, p) for p in probs])
    ax.invert_yaxis()
    ax.set_xlabel(
        f"Median wall-clock speedup factor ({old_label} / {new_label}, "
        f"Scale {scale}, higher is faster)"
    )
    ax.set_title(
        f"mGFD compute speedup: {old_label} vs {new_label} "
        f"(20 lakes, Scale {scale}, matched accuracy)",
        pad=28,
    )

    # 4. Annotate bar labels, configure legend, and save figure
    max_val = max((v for vals in data for v in vals), default=1.0)
    for bars, vals in bar_groups:
        for bar, val in zip(bars, vals):
            ax.text(
                val + max_val * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_ratio(val),
                va="center",
                ha="left",
                fontsize=8,
            )

    ax.set_xlim(0.0, max(1.5, max_val * 1.15))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_comparison_figure(
    old_label: str,
    new_label: str,
    old_sum: pd.DataFrame,
    new_sum: pd.DataFrame,
    scale: int,
    out_path: str,
    metric: str = "auto",
) -> str:
    """
    Render either an accuracy-gain or wall-clock-speedup comparison bar chart.

    When ``metric="auto"``, picks ``"speedup"`` if all Scale-``scale`` CPU ``O2``/``O4``
    median RMSE ratios stay within ``[0.85, 1.18]`` (accuracy-parity performance release),
    and ``"accuracy"`` otherwise.

    Parameters
    ----------
    old_label : str
        Display label for the baseline snapshot.
    new_label : str
        Display label for the target snapshot.
    old_sum : pandas.DataFrame
        Baseline ``benchmark_summary_by_problem.csv`` table.
    new_sum : pandas.DataFrame
        Target ``benchmark_summary_by_problem.csv`` table.
    scale : int
        Refinement scale displayed in the chart.
    out_path : str
        Destination image file path.
    metric : str, default="auto"
        Plot mode selector: ``"auto"``, ``"accuracy"``, or ``"speedup"``.

    Returns
    -------
    resolved_metric : str
        Actual chart mode rendered (``"accuracy"`` or ``"speedup"``).
    """
    # 1. Compute CPU second- and fourth-order median RMSE improvement ratios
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

    # 2. Resolve plot metric and dispatch to speedup chart when accuracy matches
    resolved_metric = metric
    if metric == "auto":
        all_acc = ratios_o2 + ratios_o4
        if all_acc and all(0.85 <= r <= 1.18 for r in all_acc):
            resolved_metric = "speedup"
        else:
            resolved_metric = "accuracy"

    if resolved_metric == "speedup":
        _render_speedup_figure(old_label, new_label, old_sum, new_sum, scale, out_path)
        return "speedup"

    # 3. Configure figure styling and cap extreme blowup bars for legibility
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

    all_ratios = ratios_o2 + ratios_o4
    finite_non_blowup = [r for r in all_ratios if np.isfinite(r) and r <= 1.0e7]
    raw_max = max(all_ratios, default=1.0)
    plot_cap = max(2.0e6, max(finite_non_blowup, default=1.0) * 3.0) if raw_max > 1.0e7 else raw_max

    plotted_o2 = [min(r, plot_cap) for r in ratios_o2]
    plotted_o4 = [min(r, plot_cap) for r in ratios_o4]

    # 4. Render log-scale accuracy comparison bars and annotations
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

    # 5. Set axis limits, draw legend, and write output figure
    min_r = min(all_ratios, default=1.0)
    right_pad = 120.0 if raw_max > 1.0e7 else 6.0
    ax.set_xlim(min(0.5, min_r * 0.7), max(2.0, min(raw_max, plot_cap) * right_pad))
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return "accuracy"


def compare_snapshots(
    old_label: str,
    new_label: str,
    scale: int = 5,
    render_plot: bool = False,
    metric: str = "auto",
) -> str:
    """
    Compare two benchmark snapshots and build a Markdown summary report.

    Parameters
    ----------
    old_label : str
        Baseline archive tag (e.g. ``"v0.13.1"``) or directory path.
    new_label : str
        Target archive tag (e.g. ``"v0.13.3"`` or ``"latest"``) or directory path.
    scale : int, default=5
        Refinement scale highlighted in the primary accuracy and timing tables.
    render_plot : bool, default=False
        When ``True``, save ``results/figures/fig_compare_<old>_vs_<new>.png``.
    metric : str, default="auto"
        Plot mode: ``"auto"``, ``"accuracy"``, or ``"speedup"``.

    Returns
    -------
    report : str
        Formatted Markdown comparison report.
    """
    # 1. Resolve snapshot directories and load metadata and CSV tables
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

    # 2. Build report header and execution reliability summary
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

    # 3. Assemble per-configuration accuracy, convergence, and timing tables
    for cfg_id, dev, title in (
        ("o2_spsolve", "cpu", f"Second-order accuracy and timing (`O2`, Scale {scale}, CPU)"),
        ("o4_spsolve", "cpu", f"Fourth-order accuracy and timing (`O4`, Scale {scale}, CPU)"),
        ("o4_amg", "cpu", f"Fourth-order NativeAMG (`O4`, Scale {scale}, CPU)"),
        ("o4_amg", "cuda", f"Fourth-order NativeAMG (`O4`, Scale {scale}, CUDA)"),
    ):
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"| Problem | {old_label} RMSE | {new_label} RMSE | Gain | "
            f"{old_label} order | {new_label} order | "
            f"{old_label} time (s) | {new_label} time (s) | Speedup |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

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
            speedup = to / max(tn, 1e-12)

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
                f"{po} | {pn} | {to:.3f} | {tn:.3f} | {_fmt_ratio(speedup)} |"
            )
        lines.append("")

    # 4. Optionally render the cross-version comparison chart
    if render_plot:
        out_fig = os.path.join(
            _RESEARCH_DIR, "results", "figures", f"fig_compare_{old_label}_vs_{new_label}.png"
        )
        mode = _render_comparison_figure(
            old_label, new_label, old_sum, new_sum, scale, out_fig, metric=metric
        )
        lines.append(f"Saved {mode} comparison figure -> `{out_fig}`")

    return "\n".join(lines)


def main() -> None:
    """
    Parse CLI arguments and print a cross-version comparison report.
    """
    # 1. Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Compare two archived mGFD-research metric snapshots."
    )
    parser.add_argument("old_version", help="Baseline version tag (e.g. v0.13.2).")
    parser.add_argument("new_version", help="Target version tag (e.g. v0.13.3 or latest).")
    parser.add_argument("--scale", type=int, default=5, help="Primary refinement scale (1..5).")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also save results/figures/fig_compare_<old>_vs_<new>.png.",
    )
    parser.add_argument(
        "--metric",
        choices=("auto", "accuracy", "speedup"),
        default="auto",
        help="Comparison chart metric (default: auto).",
    )
    parser.add_argument("--out-md", default=None, help="Optional Markdown file path to write.")
    args = parser.parse_args()

    # 2. Generate comparison report and write optional Markdown output
    report = compare_snapshots(
        args.old_version,
        args.new_version,
        scale=args.scale,
        render_plot=args.plot,
        metric=args.metric,
    )
    print(report)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")


if __name__ == "__main__":
    main()
