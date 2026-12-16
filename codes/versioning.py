"""
codes.versioning - Snapshot Archiving and Provenance Metadata for mGFD Research

Overview:
    Archives CSV metric snapshots from ``results/metrics/`` into versioned directories
    under ``results/history/<tag>/`` together with a structured ``metadata.json`` file
    capturing the exact ``mGFD`` version, git commit hash, timestamp, hardware profile,
    and core numerical library versions for reproducible cross-version comparisons.

Public API:
    collect_run_metadata    Inspect active mGFD version, git commit, hardware, and libraries.
    archive_metrics         Copy current metric CSVs and write metadata.json under history/.
    list_archived_versions  List archived version tags sorted lexicographically.
    main                    CLI entry point for archiving active metric snapshots.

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
import datetime
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)

logger = logging.getLogger(__name__)


def _detect_cpu_model() -> str:
    """
    Return a concise host CPU model name.

    Returns
    -------
    cpu_model : str
        CPU model string parsed from ``/proc/cpuinfo`` or platform fallback.
    """
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _detect_gpu_model() -> Optional[str]:
    """
    Return the active NVIDIA GPU model name if ``nvidia-smi`` is available.

    Returns
    -------
    gpu_model : str or None
        First reported GPU model and memory string, or ``None`` if unavailable.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def _detect_git_commit(repo_path: str) -> Optional[str]:
    """
    Return the short HEAD commit SHA for a git repository directory.

    Parameters
    ----------
    repo_path : str
        Filesystem path to a git working tree.

    Returns
    -------
    commit : str or None
        Abbreviated HEAD commit hash, or ``None`` if git lookup fails.
    """
    try:
        return (
            subprocess.check_output(
                ["git", "-C", repo_path, "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            or None
        )
    except Exception:
        return None


def _package_version(name: str) -> Optional[str]:
    """
    Return the installed version string for a Python package.

    Parameters
    ----------
    name : str
        Distribution or module name to query.

    Returns
    -------
    version : str or None
        Installed version string, or ``None`` when the package is absent.
    """
    try:
        import importlib.metadata as importlib_metadata

        return importlib_metadata.version(name)
    except Exception:
        try:
            mod = __import__(name)
            return str(getattr(mod, "__version__", "")) or None
        except Exception:
            return None


def collect_run_metadata(
    mgfd_version: Optional[str] = None,
    mgfd_commit: Optional[str] = None,
    recorded_at: Optional[str] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """
    Collect provenance metadata for the current benchmark execution environment.

    Parameters
    ----------
    mgfd_version : str, optional
        Override version string for ``mGFD`` (defaults to ``mGFD.__version__``).
    mgfd_commit : str, optional
        Override short git commit SHA for ``mGFD`` (auto-detected when editable).
    recorded_at : str, optional
        Override ISO-8601 timestamp string (defaults to current UTC time).
    notes : str, default=""
        Free-text description of the archived run.

    Returns
    -------
    metadata : dict
        JSON-serializable provenance dictionary.
    """
    # 1. Version, commit, and timestamp resolution
    import mGFD

    ver = mgfd_version or str(getattr(mGFD, "__version__", "unknown"))
    commit = mgfd_commit
    if commit is None:
        pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mGFD.__file__))))
        commit = _detect_git_commit(pkg_root)

    ts = recorded_at or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    # 2. Installed numerical package inspection
    packages: Dict[str, Optional[str]] = {
        "python": sys.version.split()[0],
        "mGFD": ver,
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "numba": _package_version("numba"),
        "pandas": _package_version("pandas"),
        "matplotlib": _package_version("matplotlib"),
        "cupy": _package_version("cupy") or _package_version("cupy-cuda12x"),
    }

    # 3. Provenance payload assembly
    return {
        "mgfd_version": ver,
        "mgfd_commit": commit,
        "research_commit": _detect_git_commit(_RESEARCH_DIR),
        "recorded_at": ts,
        "notes": notes,
        "hardware": {
            "platform": platform.platform(),
            "cpu_model": _detect_cpu_model(),
            "cpu_count": os.cpu_count(),
            "gpu_model": _detect_gpu_model(),
        },
        "packages": packages,
    }


def archive_metrics(
    tag: Optional[str] = None,
    metrics_dir: Optional[str] = None,
    history_root: Optional[str] = None,
    mgfd_version: Optional[str] = None,
    mgfd_commit: Optional[str] = None,
    recorded_at: Optional[str] = None,
    notes: str = "",
) -> str:
    """
    Copy all CSV files in ``results/metrics/`` into ``results/history/<tag>/``.

    Parameters
    ----------
    tag : str, optional
        Archive directory name (defaults to ``f"v{mgfd_version}"``).
    metrics_dir : str, optional
        Source metrics directory (defaults to ``<research>/results/metrics``).
    history_root : str, optional
        Parent history directory (defaults to ``<research>/results/history``).
    mgfd_version : str, optional
        Override ``mGFD`` version written to ``metadata.json``.
    mgfd_commit : str, optional
        Override ``mGFD`` commit SHA written to ``metadata.json``.
    recorded_at : str, optional
        Override ISO-8601 timestamp written to ``metadata.json``.
    notes : str, default=""
        Optional annotation stored inside ``metadata.json``.

    Returns
    -------
    dest_dir : str
        Absolute path to the created archive directory.
    """
    # 1. Directory resolution and validation
    src_dir = metrics_dir or os.path.join(_RESEARCH_DIR, "results", "metrics")
    hist_dir = history_root or os.path.join(_RESEARCH_DIR, "results", "history")
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Metrics directory not found: {src_dir}")

    # 2. Metadata collection and snapshot destination creation
    meta = collect_run_metadata(
        mgfd_version=mgfd_version,
        mgfd_commit=mgfd_commit,
        recorded_at=recorded_at,
        notes=notes,
    )
    resolved_tag = tag or f"v{meta['mgfd_version']}"
    dest_dir = os.path.join(hist_dir, resolved_tag)
    os.makedirs(dest_dir, exist_ok=True)

    # 3. Metric CSV archiving and metadata serialization
    copied: List[str] = []
    for fname in sorted(os.listdir(src_dir)):
        if fname.endswith(".csv"):
            shutil.copy2(os.path.join(src_dir, fname), os.path.join(dest_dir, fname))
            copied.append(fname)

    meta["tag"] = resolved_tag
    meta["files"] = copied

    meta_path = os.path.join(dest_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    logger.info(f"Archived {len(copied)} metric CSV(s) + metadata.json -> {dest_dir}")
    return dest_dir


def list_archived_versions(history_root: Optional[str] = None) -> List[str]:
    """
    Return sorted version tag names present in ``results/history/``.

    Parameters
    ----------
    history_root : str, optional
        Parent history directory (defaults to ``<research>/results/history``).

    Returns
    -------
    tags : list of str
        Sorted directory names containing ``benchmark_results.csv``.
    """
    hist_dir = history_root or os.path.join(_RESEARCH_DIR, "results", "history")
    if not os.path.isdir(hist_dir):
        return []
    return sorted(
        entry
        for entry in os.listdir(hist_dir)
        if os.path.isdir(os.path.join(hist_dir, entry))
        and os.path.exists(os.path.join(hist_dir, entry, "benchmark_results.csv"))
    )


def main() -> None:
    """
    Parse CLI arguments and archive the active ``results/metrics/`` snapshot.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Archive current results/metrics/ CSVs into results/history/<tag>/."
    )
    parser.add_argument("--tag", default=None, help="Archive tag (default: v<mGFD.__version__>).")
    parser.add_argument("--mgfd-version", default=None, help="Override mGFD version in metadata.")
    parser.add_argument("--mgfd-commit", default=None, help="Override mGFD commit SHA in metadata.")
    parser.add_argument("--recorded-at", default=None, help="Override ISO-8601 timestamp.")
    parser.add_argument("--notes", default="", help="Optional release notes for metadata.json.")
    args = parser.parse_args()
    archive_metrics(
        tag=args.tag,
        mgfd_version=args.mgfd_version,
        mgfd_commit=args.mgfd_commit,
        recorded_at=args.recorded_at,
        notes=args.notes,
    )


if __name__ == "__main__":
    main()
