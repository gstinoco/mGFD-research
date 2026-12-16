"""
codes.generate_datasets - Reproducible Point Cloud Dataset Builder for mGFD Research

Overview:
    Generates calibrated multi-scale natural (Poisson-disk + Lloyd relaxation) point clouds
    for all 20 geographic lake contours under data/ using the v0.13.1 CloudGenerator,
    persisting .csv and .png assets per scale (omitting heavy .svg files) and writing a
    machine-readable data/manifest.json catalog.

Public API:
    compute_lake_area           Compute net polygon area (exterior minus holes) for a lake.
    generate_single_cloud       Generate one (lake, scale) cloud and return its metadata.
    generate_all_datasets       Regenerate all configured datasets and write manifest.json.
    main                        Parse CLI arguments and run reproducible dataset generation.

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
import concurrent.futures
import glob
import json
import logging
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")

_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)
_REPO_ROOT = os.path.dirname(_RESEARCH_DIR)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mGFD.cloud_generator import generate_cloud_natural  # noqa: E402
from mGFD.cloud_generator.geometry import create_closed_contour, make_valid_polygon  # noqa: E402
from mGFD.cloud_generator.io import load_regions  # noqa: E402
from mGFD.io import load_points  # noqa: E402
from mGFD.spatial.neighbors import compute_node_spacing  # noqa: E402

logger = logging.getLogger(__name__)


def _slugify(name: str) -> str:
    """
    Convert a lake directory name into an ASCII, space-free filename prefix.

    Parameters
    ----------
    name : str
        Geographic lake directory name.

    Returns
    -------
    slug : str
        ASCII-normalized filename prefix with spaces replaced by underscores.
    """
    ascii_str = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return ascii_str.replace(" ", "_")


def compute_lake_area(contour_csv: str) -> Tuple[float, int, float]:
    """
    Compute net domain area, interior hole count, and bounding-box aspect ratio.

    Subtracts all interior island polygons (regions ``1..``) from the exterior shoreline
    polygon (region ``0``).

    Parameters
    ----------
    contour_csv : str
        Path to the lake boundary contour CSV file.

    Returns
    -------
    area : float
        Net polygon area (exterior minus holes).
    n_holes : int
        Number of interior island holes subtracted from the outer contour.
    aspect : float
        Bounding-box aspect ratio ``max(sx, sy) / max(min(sx, sy), 1e-12)``.
    """
    regions = load_regions(contour_csv)
    outer_pts = np.asarray(regions[0], dtype=np.float64)
    sx = float(np.ptp(outer_pts[:, 0]))
    sy = float(np.ptp(outer_pts[:, 1]))
    aspect = max(sx, sy) / max(min(sx, sy), 1e-12)

    poly = make_valid_polygon(create_closed_contour(regions[0]))
    for hole in regions[1:]:
        poly = poly.difference(make_valid_polygon(create_closed_contour(hole)))

    return float(poly.area), max(0, len(regions) - 1), float(aspect)


def generate_single_cloud(task: Tuple[str, str, str, str, float, bool]) -> Dict[str, Any]:
    """
    Generate a single natural point cloud (``.csv`` and ``.png``) and compute its census.

    Parameters
    ----------
    task : tuple of (str, str, str, str, float, bool)
        Worker payload ``(lake, scale, contour_csv, out_dir, cloud_size, keep_svg)``.

    Returns
    -------
    record : dict of str to any
        Per-cloud metadata dictionary with spacing, node counts, timing, and output paths.
    """
    # 1. Unpack task parameters and run natural point cloud generation
    lake, scale, contour_csv, out_dir, cloud_size, keep_svg = task
    os.makedirs(out_dir, exist_ok=True)

    slug = _slugify(lake)
    out_csv = os.path.join(out_dir, f"{slug}_cloud.csv")
    t0 = time.perf_counter()
    res = generate_cloud_natural(
        csv_file=contour_csv,
        output_file=out_csv,
        inside_regions=False,
        cloud_size=cloud_size,
        save=True,
        show=False,
    )
    elapsed = time.perf_counter() - t0

    if not res.get("success", False):
        raise RuntimeError(f"Failed generating {lake}/scale {scale}: {res.get('error')}")

    # 2. Remove heavy SVG artifact when not requested
    svg_path = res.get("visualization_svg_file", "")
    if not keep_svg and svg_path and os.path.exists(svg_path):
        os.remove(svg_path)

    # 3. Load generated cloud, compute spacing census, and assemble metadata
    p = load_points(out_csv)
    n_total = int(p.shape[0])
    n_inner = int(np.sum(p[:, 2] == 0))
    n_boun = int(np.sum(p[:, 2] != 0))
    h_min, h_emp = compute_node_spacing(p)
    rel_csv = os.path.relpath(out_csv, _RESEARCH_DIR)
    rel_png = os.path.relpath(res["visualization_file"], _RESEARCH_DIR)

    return {
        "lake": lake,
        "slug": slug,
        "scale": str(scale),
        "target_h": round(float(cloud_size), 6),
        "h_min": round(float(h_min), 6),
        "empirical_h": round(float(h_emp), 6),
        "total_nodes": n_total,
        "interior_nodes": n_inner,
        "boundary_nodes": n_boun,
        "generation_secs": round(elapsed, 2),
        "cloud_csv": rel_csv,
        "cloud_png": rel_png,
    }


def generate_all_datasets(
    config_path: Optional[str] = None,
    lakes_filter: Optional[List[str]] = None,
    workers: int = 4,
    clean: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Regenerate point clouds for all configured lakes and write ``data/manifest.json``.

    Parameters
    ----------
    config_path : str, optional
        Path to the JSON configuration file. Uses ``codes/config.json`` when ``None``.
    lakes_filter : list of str, optional
        Subset of lake directory names to process. Processes all lakes when ``None``.
    workers : int, default=4
        Maximum number of spawn worker processes for parallel generation.
    clean : bool, default=True
        Remove existing numeric scale subdirectories before generating new clouds.
    verbose : bool, default=True
        Emit progress messages through the module logger.

    Returns
    -------
    manifest : dict of str to any
        Complete dataset manifest written to ``data/manifest.json``.
    """
    # 1. Load generation configuration and optional previous manifest
    cfg_file = config_path or os.path.join(_CODES_DIR, "config.json")
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    data_root = os.path.join(_RESEARCH_DIR, "data")
    gen_cfg = cfg["dataset_generation"]
    ref_area = float(gen_cfg["reference_area"])
    f_min, f_max = gen_cfg["area_factor_bounds"]
    scales_base_h = gen_cfg["scales_base_h"]
    keep_svg = bool(gen_cfg.get("keep_svg", False))
    scale5_lakes = set(cfg.get("amg_scale5_lakes", []))
    showcase_lakes = set(cfg.get("showcase_lakes", []))

    manifest_path = os.path.join(data_root, "manifest.json")
    prev_manifest: Dict[str, Any] = {}
    if not clean and os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            prev_manifest = json.load(f)

    # 2. Discover lake contours and plan per-scale cloud generation tasks
    all_lakes = sorted(
        d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))
    )
    if lakes_filter:
        wanted = set(lakes_filter)
        all_lakes = [lk for lk in all_lakes if lk in wanted]

    lake_meta: Dict[str, Dict[str, Any]] = {}
    tasks: List[Tuple[str, str, str, str, float, bool]] = []
    reused_records: List[Dict[str, Any]] = []

    for lake in all_lakes:
        lake_dir = os.path.join(data_root, lake)
        contours = glob.glob(os.path.join(lake_dir, "*contours*.csv"))
        if not contours:
            logger.warning(f"Skipping '{lake}': no *_contours.csv found.")
            continue

        contour_csv = contours[0]
        area, n_holes, aspect = compute_lake_area(contour_csv)
        area_factor = max(f_min, min(f_max, math.sqrt(area / ref_area)))
        slug = _slugify(lake)

        lake_meta[lake] = {
            "slug": slug,
            "showcase": lake in showcase_lakes,
            "amg_scale5": lake in scale5_lakes,
            "area": round(area, 5),
            "holes": n_holes,
            "aspect_ratio": round(aspect, 3),
            "area_factor": round(area_factor, 4),
            "contour_csv": os.path.relpath(contour_csv, _RESEARCH_DIR),
            "scales": {},
        }

        if clean:
            for entry in os.listdir(lake_dir):
                entry_path = os.path.join(lake_dir, entry)
                if os.path.isdir(entry_path) and entry.isdigit():
                    shutil.rmtree(entry_path)

        prev_scales = prev_manifest.get("lakes", {}).get(lake, {}).get("scales", {})
        for scale_str, base_h in scales_base_h.items():
            s_key = str(scale_str)
            h_target = float(base_h) * area_factor
            out_dir = os.path.join(lake_dir, s_key)
            csv_file = os.path.join(out_dir, f"{slug}_cloud.csv")
            png_file = os.path.join(out_dir, f"{slug}_cloud.png")
            if (
                not clean
                and s_key in prev_scales
                and os.path.exists(csv_file)
                and os.path.exists(png_file)
            ):
                reused_records.append({"lake": lake, "scale": s_key, **prev_scales[s_key]})
                continue
            tasks.append((lake, s_key, contour_csv, out_dir, h_target, keep_svg))

    # 3. Execute cloud generation tasks sequentially or in parallel
    t_start = time.perf_counter()
    if verbose:
        logger.info(
            f"Generating {len(tasks)} point clouds across {len(lake_meta)} lakes "
            f"(workers={workers})..."
        )

    records: List[Dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            for rec in pool.map(generate_single_cloud, tasks):
                records.append(rec)
                if verbose:
                    logger.info(
                        f"  [{len(records):2d}/{len(tasks)}] {rec['lake']:<20} "
                        f"scale {rec['scale']}: N={rec['total_nodes']:>6} "
                        f"(h={rec['empirical_h']:.5f}) in {rec['generation_secs']:.1f}s"
                    )
    else:
        for task in tasks:
            rec = generate_single_cloud(task)
            records.append(rec)
            if verbose:
                logger.info(
                    f"  [{len(records):2d}/{len(tasks)}] {rec['lake']:<20} "
                    f"scale {rec['scale']}: N={rec['total_nodes']:>6} "
                    f"(h={rec['empirical_h']:.5f}) in {rec['generation_secs']:.1f}s"
                )

    # 4. Assemble and persist the dataset manifest
    all_records = sorted(reused_records + records, key=lambda r: (r["lake"], int(r["scale"])))
    for rec in all_records:
        lake_meta[rec["lake"]]["scales"][rec["scale"]] = {
            "target_h": rec["target_h"],
            "h_min": rec["h_min"],
            "empirical_h": rec["empirical_h"],
            "total_nodes": rec["total_nodes"],
            "interior_nodes": rec["interior_nodes"],
            "boundary_nodes": rec["boundary_nodes"],
            "generation_secs": rec["generation_secs"],
            "cloud_csv": rec["cloud_csv"],
            "cloud_png": rec["cloud_png"],
        }

    manifest: Dict[str, Any] = {
        "generator_version": "0.13.1",
        "method": "natural",
        "total_lakes": len(lake_meta),
        "total_clouds": len(all_records),
        "showcase_lakes": cfg["showcase_lakes"],
        "amg_scale5_lakes": cfg["amg_scale5_lakes"],
        "lakes": lake_meta,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    total_secs = time.perf_counter() - t_start
    if verbose:
        logger.info(
            f"Finished generating {len(records)} new clouds "
            f"({len(all_records)} total) in {total_secs:.1f}s -> {manifest_path}"
        )
    return manifest


def main() -> None:
    """
    Parse CLI arguments and run reproducible dataset generation.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Regenerate mGFD research point cloud datasets.")
    parser.add_argument(
        "--lakes", nargs="*", default=None, help="Optional subset of lake names to generate."
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel worker processes (default: 4)."
    )
    parser.add_argument(
        "--no-clean", action="store_true", help="Keep existing scale directories before generating."
    )
    args = parser.parse_args()
    generate_all_datasets(
        lakes_filter=args.lakes, workers=args.workers, clean=not args.no_clean, verbose=True
    )


if __name__ == "__main__":
    main()
