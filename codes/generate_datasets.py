"""
generate_datasets - Reproducible Point Cloud Dataset Builder for mGFD Research

Overview:
    Generates calibrated multi-scale natural (Poisson-disk + Lloyd relaxation) point clouds
    for all 20 geographic lake contours under research/data/ using the v0.13.0 CloudGenerator,
    persisting .csv and .png assets per scale (omitting heavy .svg files) and writing a
    machine-readable research/data/manifest.json catalog.

Public API:
    compute_lake_area           Compute net polygon area (exterior minus holes) for a lake.
    generate_single_cloud       Worker generating one (lake, scale) cloud and returning metadata.
    generate_all_datasets       Regenerate all configured datasets and write manifest.json.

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
import argparse                                                                                                                         # Command-line option parsing.
import concurrent.futures                                                                                                               # Spawn-safe parallel workers.
import glob                                                                                                                             # Contour file discovery.
import json                                                                                                                             # Configuration and manifest I/O.
import logging                                                                                                                          # Structured console logging.
import math                                                                                                                             # Area-scaling square root.
import multiprocessing as mp                                                                                                            # Spawn process context.
import os                                                                                                                               # Filesystem path operations.
import shutil                                                                                                                           # Clean regeneration of scale dirs.
import sys                                                                                                                              # Local src path setup.
import time                                                                                                                             # Wall-clock timing.
import unicodedata                                                                                                                      # ASCII slug normalization.
from typing import Any, Dict, List, Optional, Tuple                                                                                     # Type hinting.

import matplotlib                                                                                                                       # Non-interactive backend setup.
matplotlib.use("Agg")                                                                                                                   # Headless PNG rendering.
import numpy as np                                                                                                                      # Node count and spacing statistics.

_CODES_DIR    = os.path.dirname(os.path.abspath(__file__))                                                                              # research/codes directory.
_RESEARCH_DIR = os.path.dirname(_CODES_DIR)                                                                                             # research/ directory.
_REPO_ROOT    = os.path.dirname(_RESEARCH_DIR)                                                                                          # Repository root directory.
_SRC_DIR      = os.path.join(_REPO_ROOT, "src")                                                                                         # Core mGFD source tree.
if _SRC_DIR not in sys.path:                                                                                                            # Prefer local workspace source.
    sys.path.insert(0, _SRC_DIR)                                                                                                        # Prepend src/ to sys.path.

from mGFD.cloud_generator import generate_cloud_natural                                                                                 # Natural Poisson-disk generator.
from mGFD.cloud_generator.geometry import create_closed_contour, make_valid_polygon                                                     # Exact polygon construction.
from mGFD.cloud_generator.io import load_regions                                                                                        # Multi-region contour loader.
from mGFD.io import load_points                                                                                                         # Generated cloud reader.
from mGFD.spatial.neighbors import compute_node_spacing                                                                                 # Empirical mean node spacing.

logger = logging.getLogger(__name__)                                                                                                    # Module logger.

def _slugify(name: str) -> str:                                                                                                         # ASCII filename slug helper.
    """Convert lake directory name into an ASCII, space-free filename prefix."""
    ascii_str = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")                                           # Strip diacritics cleanly.
    return ascii_str.replace(" ", "_")                                                                                                  # Replace spaces with '_'.

def compute_lake_area(contour_csv: str) -> Tuple[float, int, float]:                                                                    # Compute net area, holes, aspect.
    """
    compute_lake_area
    Compute net domain area (exterior minus holes), hole count, and bounding-box aspect ratio.
    """
    regions   = load_regions(contour_csv)                                                                                               # Load exterior and hole contours.
    outer_pts = np.asarray(regions[0], dtype=np.float64)                                                                                # Exterior vertex array.
    sx        = float(np.ptp(outer_pts[:, 0]))                                                                                          # Bounding width in X.
    sy        = float(np.ptp(outer_pts[:, 1]))                                                                                          # Bounding height in Y.
    aspect    = max(sx, sy) / max(min(sx, sy), 1e-12)                                                                                   # Aspect ratio >= 1.

    poly = make_valid_polygon(create_closed_contour(regions[0]))                                                                        # Valid exterior polygon.
    for hole in regions[1:]:                                                                                                            # Subtract each interior island.
        poly = poly.difference(make_valid_polygon(create_closed_contour(hole)))                                                         # Perforate main polygon.

    return float(poly.area), max(0, len(regions) - 1), float(aspect)                                                                    # Return (area, n_holes, aspect).

def generate_single_cloud(task: Tuple[str, str, str, str, float, bool]) -> Dict[str, Any]:                                              # Generate one (lake, scale) cloud.
    """
    generate_single_cloud
    Top-level worker function generating a single natural point cloud (.csv + .png)
    and computing its empirical spacing and node census.
    """
    lake, scale, contour_csv, out_dir, cloud_size, keep_svg = task                                                                      # Unpack task payload.
    os.makedirs(out_dir, exist_ok=True)                                                                                                 # Ensure scale folder exists.

    slug     = _slugify(lake)                                                                                                           # Clean ASCII filename stem.
    out_csv  = os.path.join(out_dir, f"{slug}_cloud.csv")                                                                               # Target cloud CSV path.
    t0       = time.perf_counter()                                                                                                      # Start wall timer.
    res      = generate_cloud_natural(                                                                                                  # Run v0.13.0 natural generator.
        csv_file=contour_csv, output_file=out_csv, inside_regions=False,                                                                # Exclude island interiors.
        cloud_size=cloud_size, save=True, show=False,                                                                                   # Save PNG visualization.
    )                                                                                                                                   # End generation call.
    elapsed  = time.perf_counter() - t0                                                                                                 # Generation runtime in seconds.

    if not res.get("success", False):                                                                                                   # Guard generation failure.
        raise RuntimeError(f"Failed generating {lake}/scale {scale}: {res.get('error')}")                                               # Abort with clear message.

    svg_path = res.get("visualization_svg_file", "")                                                                                    # Optional SVG artifact path.
    if not keep_svg and svg_path and os.path.exists(svg_path):                                                                          # Remove heavy SVG when disabled.
        os.remove(svg_path)                                                                                                             # Keep only .csv and .png.

    p            = load_points(out_csv)                                                                                                 # Reload generated cloud for census.
    n_total      = int(p.shape[0])                                                                                                      # Total node count.
    n_inner      = int(np.sum(p[:, 2] == 0))                                                                                            # Interior node count.
    n_boun       = int(np.sum(p[:, 2] != 0))                                                                                            # Boundary node count.
    h_min, h_emp = compute_node_spacing(p)                                                                                              # Empirical (h_min, h_avg) spacing.
    rel_csv      = os.path.relpath(out_csv, _RESEARCH_DIR)                                                                              # Portable path relative to research/.
    rel_png      = os.path.relpath(res["visualization_file"], _RESEARCH_DIR)                                                            # Portable PNG path.

    return {                                                                                                                            # Return manifest entry dict.
        "lake": lake,                                                                                                                   # Region folder name.
        "slug": slug,                                                                                                                   # ASCII file slug.
        "scale": str(scale),                                                                                                            # Refinement scale label.
        "target_h": round(float(cloud_size), 6),                                                                                        # Target spacing input.
        "h_min": round(float(h_min), 6),                                                                                                # Minimum nearest-neighbor spacing.
        "empirical_h": round(float(h_emp), 6),                                                                                          # Mean nearest-neighbor spacing.
        "total_nodes": n_total,                                                                                                         # Total nodes.
        "interior_nodes": n_inner,                                                                                                      # Interior nodes.
        "boundary_nodes": n_boun,                                                                                                       # Boundary nodes.
        "generation_secs": round(elapsed, 2),                                                                                           # Generation wall time.
        "cloud_csv": rel_csv,                                                                                                           # Relative CSV path.
        "cloud_png": rel_png,                                                                                                           # Relative PNG path.
    }                                                                                                                                   # End manifest entry.

def generate_all_datasets(config_path: Optional[str] = None, lakes_filter: Optional[List[str]] = None,                                  # Main dataset builder entry point.
                          workers: int = 4, clean: bool = True, verbose: bool = True) -> Dict[str, Any]:                                # Parallel worker & cleanup options.
    """
    generate_all_datasets
    Regenerate point clouds for all configured geographic regions and write research/data/manifest.json.
    """
    cfg_file = config_path or os.path.join(_CODES_DIR, "config.json")                                                                   # Resolve config path.
    with open(cfg_file, "r", encoding="utf-8") as f:                                                                                    # Load laboratory config.
        cfg = json.load(f)                                                                                                              # Parse JSON config.

    data_root      = os.path.join(_RESEARCH_DIR, "data")                                                                                # Datasets root folder.
    gen_cfg        = cfg["dataset_generation"]                                                                                          # Dataset generation section.
    ref_area       = float(gen_cfg["reference_area"])                                                                                   # Reference area for scaling.
    f_min, f_max   = gen_cfg["area_factor_bounds"]                                                                                      # Clamped area-factor range.
    scales_base_h  = gen_cfg["scales_base_h"]                                                                                           # Uniform scales 1..5 base spacings.
    keep_svg       = bool(gen_cfg.get("keep_svg", False))                                                                               # Whether to keep .svg files.
    scale5_lakes   = set(cfg.get("amg_scale5_lakes", []))                                                                               # AMG scaling study lakes.
    showcase_lakes = set(cfg.get("showcase_lakes", []))                                                                                 # Selected representative lake set.

    manifest_path = os.path.join(data_root, "manifest.json")                                                                            # Target manifest file path.
    prev_manifest: Dict[str, Any] = {}                                                                                                  # Previous manifest when clean=False.
    if not clean and os.path.exists(manifest_path):                                                                                     # Reuse prior metadata safely.
        with open(manifest_path, "r", encoding="utf-8") as f:                                                                           # Read existing manifest.
            prev_manifest = json.load(f)                                                                                                # Parse previous manifest.

    all_lakes = sorted(d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)))                                   # Discover all lake folders.
    if lakes_filter:                                                                                                                    # Apply optional CLI filter.
        wanted    = set(lakes_filter)                                                                                                   # Filter set.
        all_lakes = [lk for lk in all_lakes if lk in wanted]                                                                            # Filtered lake list.

    lake_meta: Dict[str, Dict[str, Any]] = {}                                                                                           # Geometry metadata per lake.
    tasks: List[Tuple[str, str, str, str, float, bool]] = []                                                                            # Generation work queue.
    reused_records: List[Dict[str, Any]] = []                                                                                           # Preserved existing scale records.

    for lake in all_lakes:                                                                                                              # Assemble generation tasks.
        lake_dir = os.path.join(data_root, lake)                                                                                        # Lake directory path.
        contours = glob.glob(os.path.join(lake_dir, "*contours*.csv"))                                                                  # Locate base contour CSV.
        if not contours:                                                                                                                # Guard missing contour file.
            logger.warning(f"Skipping '{lake}': no *_contours.csv found.")                                                              # Warn and continue.
            continue                                                                                                                    # Advance to next lake.

        contour_csv           = contours[0]                                                                                             # Primary contour CSV path.
        area, n_holes, aspect = compute_lake_area(contour_csv)                                                                          # Compute geometry diagnostics.
        area_factor           = max(f_min, min(f_max, math.sqrt(area / ref_area)))                                                      # Clamped area scale factor.
        slug                  = _slugify(lake)                                                                                          # ASCII file stem.

        lake_meta[lake] = {                                                                                                             # Store region-level metadata.
            "slug": slug,                                                                                                               # ASCII slug.
            "showcase": lake in showcase_lakes,                                                                                         # Representative lake flag.
            "amg_scale5": lake in scale5_lakes,                                                                                         # AMG scaling study flag.
            "area": round(area, 5),                                                                                                     # Net polygon area.
            "holes": n_holes,                                                                                                           # Interior hole count.
            "aspect_ratio": round(aspect, 3),                                                                                           # Bounding aspect ratio.
            "area_factor": round(area_factor, 4),                                                                                       # Applied spacing factor.
            "contour_csv": os.path.relpath(contour_csv, _RESEARCH_DIR),                                                                 # Relative contour CSV path.
            "scales": {},                                                                                                               # Populated after generation.
        }                                                                                                                               # End lake metadata dict.

        if clean:                                                                                                                       # Wipe stale numeric scale dirs.
            for entry in os.listdir(lake_dir):                                                                                          # Inspect lake folder entries.
                entry_path = os.path.join(lake_dir, entry)                                                                              # Full child path.
                if os.path.isdir(entry_path) and entry.isdigit():                                                                       # Numeric scale folder (1..5).
                    shutil.rmtree(entry_path)                                                                                           # Remove stale cloud scale.

        prev_scales = prev_manifest.get("lakes", {}).get(lake, {}).get("scales", {})                                                    # Prior scale metadata map.
        for scale_str, base_h in scales_base_h.items():                                                                                 # Queue scales 1..5 uniformly.
            s_key    = str(scale_str)                                                                                                   # Scale string key.
            h_target = float(base_h) * area_factor                                                                                      # Area-calibrated target spacing.
            out_dir  = os.path.join(lake_dir, s_key)                                                                                    # Target scale directory.
            csv_file = os.path.join(out_dir, f"{slug}_cloud.csv")                                                                       # Expected cloud CSV path.
            png_file = os.path.join(out_dir, f"{slug}_cloud.png")                                                                       # Expected preview PNG path.
            if not clean and s_key in prev_scales and os.path.exists(csv_file) and os.path.exists(png_file):                            # Preserve existing cloud intact.
                reused_records.append({"lake": lake, "scale": s_key, **prev_scales[s_key]})                                             # Keep exact prior record.
                continue                                                                                                                # Skip regeneration.
            tasks.append((lake, s_key, contour_csv, out_dir, h_target, keep_svg))                                                       # Queue missing cloud generation.

    t_start = time.perf_counter()                                                                                                       # Total generation wall timer.
    if verbose:                                                                                                                         # Log batch start summary.
        logger.info(f"Generating {len(tasks)} point clouds across {len(lake_meta)} lakes (workers={workers})...")                       # Print task count.

    records: List[Dict[str, Any]] = []                                                                                                  # Completed cloud metadata list.
    if workers > 1 and len(tasks) > 1:                                                                                                  # Parallel spawn-safe execution.
        ctx = mp.get_context("spawn")                                                                                                   # Fork-safe context for Numba.
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:                                       # Spawn worker pool.
            for rec in pool.map(generate_single_cloud, tasks):                                                                          # Collect ordered results.
                records.append(rec)                                                                                                     # Store completed record.
                if verbose:                                                                                                             # Report progress per cloud.
                    logger.info(                                                                                                        # Structured progress line.
                        f"  [{len(records):2d}/{len(tasks)}] {rec['lake']:<20} scale {rec['scale']}: "                                  # Lake and scale label.
                        f"N={rec['total_nodes']:>6} (h={rec['empirical_h']:.5f}) in {rec['generation_secs']:.1f}s"                      # Node count and timing.
                    )                                                                                                                   # End progress log.
    else:                                                                                                                               # Sequential execution path.
        for task in tasks:                                                                                                              # Run tasks one by one.
            rec = generate_single_cloud(task)                                                                                           # Generate single cloud.
            records.append(rec)                                                                                                         # Store completed record.
            if verbose:                                                                                                                 # Report progress per cloud.
                logger.info(                                                                                                            # Structured progress line.
                    f"  [{len(records):2d}/{len(tasks)}] {rec['lake']:<20} scale {rec['scale']}: "                                      # Lake and scale label.
                    f"N={rec['total_nodes']:>6} (h={rec['empirical_h']:.5f}) in {rec['generation_secs']:.1f}s"                          # Node count and timing.
                )                                                                                                                       # End progress log.

    all_records = sorted(reused_records + records, key=lambda r: (r["lake"], int(r["scale"])))                                          # Merge preserved & new records.
    for rec in all_records:                                                                                                             # Attach scale records to lakes.
        lake_meta[rec["lake"]]["scales"][rec["scale"]] = {                                                                              # Compact per-scale entry.
            "target_h": rec["target_h"],                                                                                                # Configured target h.
            "h_min": rec["h_min"],                                                                                                      # Minimum spacing.
            "empirical_h": rec["empirical_h"],                                                                                          # Empirical mean spacing.
            "total_nodes": rec["total_nodes"],                                                                                          # Total node count.
            "interior_nodes": rec["interior_nodes"],                                                                                    # Interior node count.
            "boundary_nodes": rec["boundary_nodes"],                                                                                    # Boundary node count.
            "generation_secs": rec["generation_secs"],                                                                                  # Generation wall time.
            "cloud_csv": rec["cloud_csv"],                                                                                              # Relative CSV path.
            "cloud_png": rec["cloud_png"],                                                                                              # Relative PNG path.
        }                                                                                                                               # End per-scale entry.

    manifest: Dict[str, Any] = {                                                                                                        # Consolidated dataset manifest.
        "generator_version": "0.13.0",                                                                                                  # Library version tag.
        "method": "natural",                                                                                                            # Poisson-disk + Lloyd method.
        "total_lakes": len(lake_meta),                                                                                                  # Lake count.
        "total_clouds": len(all_records),                                                                                               # Cloud count.
        "showcase_lakes": cfg["showcase_lakes"],                                                                                        # Selected representative lake list.
        "amg_scale5_lakes": cfg["amg_scale5_lakes"],                                                                                    # Scale 5 AMG lake list.
        "lakes": lake_meta,                                                                                                             # Per-lake scale dictionary.
    }                                                                                                                                   # End manifest dictionary.

    with open(manifest_path, "w", encoding="utf-8") as f:                                                                               # Persist manifest JSON.
        json.dump(manifest, f, indent=2, ensure_ascii=False)                                                                            # Human-readable JSON output.

    total_secs = time.perf_counter() - t_start                                                                                          # Total elapsed wall seconds.
    if verbose:                                                                                                                         # Final completion banner.
        logger.info(f"Finished generating {len(records)} new clouds ({len(all_records)} total) in {total_secs:.1f}s -> {manifest_path}")  # Log completion summary.
    return manifest                                                                                                                     # Return manifest dictionary.

def main() -> None:                                                                                                                     # CLI entrypoint.
    """Parse CLI arguments and run reproducible dataset generation."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")                                                                       # Configure info logger.
    parser = argparse.ArgumentParser(description="Regenerate mGFD research point cloud datasets.")                                      # Argument parser.
    parser.add_argument("--lakes", nargs="*", default=None, help="Optional subset of lake names to generate.")                          # Optional lake filter.
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4).")                               # Worker count flag.
    parser.add_argument("--no-clean", action="store_true", help="Keep existing scale directories before generating.")                   # Cleanup toggle flag.
    args = parser.parse_args()                                                                                                          # Parse arguments.
    generate_all_datasets(lakes_filter=args.lakes, workers=args.workers, clean=not args.no_clean, verbose=True)                         # Launch builder.

if __name__ == "__main__":                                                                                                              # Script execution guard.
    main()                                                                                                                              # Execute CLI.
