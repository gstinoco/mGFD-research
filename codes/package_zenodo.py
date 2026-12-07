"""
package_zenodo - Build Zenodo Release Archives for mGFD Benchmark Datasets

Overview:
    Packages heavy generated benchmark artifacts (the 100 area-calibrated lake point clouds
    and the 196 curated Scale 2 showcase PNG/MP4/VTP files) into deterministic .tar.gz archives
    under dist/zenodo/ alongside SHA256SUMS.txt and README_ZENODO.md for Zenodo deposition.

Public API:
    build_zenodo_archives       Create dataset and showcase tarballs plus checksum manifest.

Credits:
    All the codes presented below were developed by:
        Dr. Gerardo Tinoco-Guerrero
        Dr. Francisco Javier Domínguez-Mota
        Dr. José Alberto Guzmán-Torres
        Universidad Michoacana de San Nicolás de Hidalgo
        gerardo.tinoco@umich.mx

Date:
    December, 2026.
Last Modification:
    December, 2026.
"""

## Library importation.
import argparse                                                                                                                         # Command-line argument parsing.
import hashlib                                                                                                                          # SHA-256 digest computation.
import os                                                                                                                               # Filesystem path helpers.
import tarfile                                                                                                                          # Gzipped tar archive creation.
from pathlib import Path                                                                                                                # Cross-platform path utilities.
from typing import Dict, List                                                                                                           # Static type annotations.

_CODES_DIR    = Path(__file__).resolve().parent                                                                                         # research/codes/ directory.
_RESEARCH_DIR = _CODES_DIR.parent                                                                                                       # research/ root directory.
_REPO_ROOT    = _RESEARCH_DIR.parent                                                                                                    # Repository root directory.


def _sha256_file(path: Path) -> str:                                                                                                    # Compute SHA-256 hex digest.
    """Return the lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()                                                                                                                # Streaming SHA-256 hasher.
    with path.open("rb") as f:                                                                                                          # Read file in fixed chunks.
        for chunk in iter(lambda: f.read(1 << 20), b""):                                                                                # 1 MiB read blocks.
            h.update(chunk)                                                                                                             # Accumulate digest state.
    return h.hexdigest()                                                                                                                # Return hex string.


def _write_deterministic_tar(archive_path: Path, base_dir: Path, files: List[Path]) -> int:                                             # Write sorted .tar.gz archive.
    """Write a deterministic gzipped tar archive of files relative to base_dir."""
    sorted_files = sorted(files, key=lambda p: p.relative_to(base_dir).as_posix())                                                      # Stable POSIX path order.
    with tarfile.open(archive_path, "w:gz") as tf:                                                                                      # Open compressed archive.
        for file_path in sorted_files:                                                                                                  # Add each target file.
            arcname = file_path.relative_to(base_dir).as_posix()                                                                        # Portable archive member name.
            tf.add(file_path, arcname=arcname, recursive=False)                                                                         # Store file cleanly.
    return len(sorted_files)                                                                                                            # Return archived file count.


def _build_zenodo_readme(version: str, counts: Dict[str, int], sizes_mb: Dict[str, float]) -> str:                                      # Compose Zenodo metadata card.
    """Build a concise README_ZENODO.md describing the uploaded benchmark archives."""
    lines = [
        f"# mGFD {version} Multi-Lake Benchmark Datasets and Showcase Media",
        "",
        "Open-access archive accompanying the `mGFD` Python library (https://github.com/gstinoco/mGFD)",
        "and the reproducible research repository (https://github.com/gstinoco/mGFD-research).",
        "",
        "## Included archives",
        "",
        f"1. `mGFD-{version}-lakes-clouds.tar.gz` ({sizes_mb['clouds']:.2f} MB, {counts['clouds']} files): "
        "20 real-world geographic lake contours, 100 area-calibrated natural point clouds across Scales 1 to 5 "
        "(418 to 46,229 nodes, CSV + PNG), and `data/manifest.json`.",
        f"2. `mGFD-{version}-showcase-media.tar.gz` ({sizes_mb['showcase']:.2f} MB, {counts['showcase']} files): "
        "curated Scale 2 PNG surfaces, MP4 transient animations, and ParaView `.vtp` exports across five "
        "representative lakes (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) and 9 PDE families.",
        "3. `SHA256SUMS.txt`: cryptographic integrity checksums for all archives.",
        "",
        "## Usage",
        "",
        "Clone `mGFD-research` and extract either archive at the repository root, or run:",
        "",
        "```bash",
        f"tar -xzf mGFD-{version}-lakes-clouds.tar.gz",
        f"tar -xzf mGFD-{version}-showcase-media.tar.gz",
        "```",
        "",
        "## Citation",
        "",
        "Tinoco-Guerrero, G., Domínguez-Mota, F. J., Guzmán-Torres, J. A., Pedraza-Jiménez, G., & Tinoco-Ruiz, J. G. (2025). "
        "mGFD: A meshless generalized finite difference method. Computers & Mathematics with Applications, 195, 396-418. "
        "https://doi.org/10.1016/j.camwa.2025.07.034",
        "",
    ]
    return "\n".join(lines)                                                                                                             # Join formatted lines.


def build_zenodo_archives(output_dir: Path, version: str = "v0.13.0", verbose: bool = True) -> Dict[str, Path]:                         # Build all Zenodo artifacts.
    """Package lake cloud datasets and showcase assets for Zenodo deposition."""
    output_dir.mkdir(parents=True, exist_ok=True)                                                                                       # Ensure output folder exists.
    data_dir     = _RESEARCH_DIR / "data"                                                                                               # Source datasets directory.
    showcase_dir = _RESEARCH_DIR / "results" / "showcase"                                                                               # Source showcase directory.

    cloud_files    = [p for p in data_dir.rglob("*") if p.is_file()]                                                                    # Collect all lake dataset files.
    showcase_files = [p for p in showcase_dir.rglob("*") if p.is_file()]                                                                # Collect all showcase files.

    if not cloud_files:                                                                                                                 # Guard empty dataset folder.
        raise FileNotFoundError(f"No dataset files found under {data_dir}")                                                             # Fail with explicit path.
    if not showcase_files:                                                                                                              # Guard empty showcase folder.
        raise FileNotFoundError(f"No showcase files found under {showcase_dir}")                                                        # Fail with explicit path.

    clouds_tar   = output_dir / f"mGFD-{version}-lakes-clouds.tar.gz"                                                                   # Clouds archive path.
    showcase_tar = output_dir / f"mGFD-{version}-showcase-media.tar.gz"                                                                 # Showcase archive path.

    n_clouds   = _write_deterministic_tar(clouds_tar, _RESEARCH_DIR, cloud_files)                                                       # Pack data/* archive.
    n_showcase = _write_deterministic_tar(showcase_tar, _RESEARCH_DIR, showcase_files)                                                  # Pack results/showcase/* archive.

    checksum_lines = [
        f"{_sha256_file(clouds_tar)}  {clouds_tar.name}",
        f"{_sha256_file(showcase_tar)}  {showcase_tar.name}",
    ]
    sums_path = output_dir / "SHA256SUMS.txt"                                                                                           # Checksums file path.
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")                                                            # Persist SHA-256 digests.

    sizes_mb = {
        "clouds": clouds_tar.stat().st_size / (1024.0 * 1024.0),
        "showcase": showcase_tar.stat().st_size / (1024.0 * 1024.0),
    }
    readme_path = output_dir / "README_ZENODO.md"                                                                                       # Zenodo record description path.
    readme_path.write_text(
        _build_zenodo_readme(version, {"clouds": n_clouds, "showcase": n_showcase}, sizes_mb),
        encoding="utf-8",
    )

    if verbose:                                                                                                                         # Print concise build summary.
        print(f"Built {clouds_tar} ({sizes_mb['clouds']:.2f} MB, {n_clouds} files)")                                                    # Report clouds tarball.
        print(f"Built {showcase_tar} ({sizes_mb['showcase']:.2f} MB, {n_showcase} files)")                                              # Report showcase tarball.
        print(f"Wrote {sums_path} and {readme_path}")                                                                                   # Report manifest files.

    return {
        "clouds_tar": clouds_tar,
        "showcase_tar": showcase_tar,
        "checksums": sums_path,
        "readme": readme_path,
    }


def main() -> None:                                                                                                                     # CLI entry point.
    """Parse CLI arguments and build Zenodo release tarballs."""
    default_out = _REPO_ROOT / "dist" / "zenodo" if (_REPO_ROOT / "src").is_dir() else _RESEARCH_DIR / "dist" / "zenodo"                # Default ignored dist folder.
    parser      = argparse.ArgumentParser(description="Package mGFD benchmark datasets and showcase media for Zenodo.")                 # CLI argument parser.
    parser.add_argument("--output-dir", type=Path, default=default_out, help="Destination directory for Zenodo archives.")              # Output directory option.
    parser.add_argument("--version", type=str, default="v0.13.0", help="Release tag embedded in archive filenames.")                    # Version tag option.
    parser.add_argument("--quiet", action="store_true", help="Suppress console progress output.")                                       # Quiet mode flag.
    args = parser.parse_args()                                                                                                          # Parse CLI flags.
    build_zenodo_archives(output_dir=args.output_dir, version=args.version, verbose=not args.quiet)                                     # Execute packager.


if __name__ == "__main__":                                                                                                              # Direct script execution guard.
    main()                                                                                                                              # Run CLI entry point.
