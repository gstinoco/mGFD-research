"""
codes.package_zenodo - Build Zenodo Release Archives for mGFD Benchmark Datasets

Overview:
    Packages heavy generated benchmark artifacts (the 100 area-calibrated lake point clouds
    and the 196 curated Scale 2 showcase PNG/MP4/VTP files) into deterministic .tar.gz archives
    under dist/zenodo/ alongside SHA256SUMS.txt and README_ZENODO.md for Zenodo deposition.

Public API:
    build_zenodo_archives       Create dataset and showcase tarballs plus checksum manifest.
    main                        Parse CLI arguments and build Zenodo release tarballs.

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
import hashlib
import tarfile
from pathlib import Path
from typing import Dict, List

_CODES_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _CODES_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent


def _sha256_file(path: Path) -> str:
    """
    Compute the lowercase SHA-256 hexadecimal digest of a file.

    Parameters
    ----------
    path : pathlib.Path
        Local file to hash.

    Returns
    -------
    digest : str
        Lowercase SHA-256 hexadecimal digest.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_deterministic_tar(archive_path: Path, base_dir: Path, files: List[Path]) -> int:
    """
    Write a deterministic gzipped tar archive of files sorted relative to ``base_dir``.

    Parameters
    ----------
    archive_path : pathlib.Path
        Output ``.tar.gz`` archive path.
    base_dir : pathlib.Path
        Root directory used to compute relative member archive names.
    files : list of pathlib.Path
        Files to include inside the archive.

    Returns
    -------
    count : int
        Number of files written into the archive.
    """
    sorted_files = sorted(files, key=lambda p: p.relative_to(base_dir).as_posix())
    with tarfile.open(archive_path, "w:gz") as tf:
        for file_path in sorted_files:
            arcname = file_path.relative_to(base_dir).as_posix()
            tf.add(file_path, arcname=arcname, recursive=False)
    return len(sorted_files)


def _build_zenodo_readme(version: str, counts: Dict[str, int], sizes_mb: Dict[str, float]) -> str:
    """
    Build the ``README_ZENODO.md`` Markdown document for the uploaded release archives.

    Parameters
    ----------
    version : str
        Release version tag embedded in archive filenames (e.g. ``"v0.13.3"``).
    counts : dict of str to int
        File counts keyed by ``"clouds"`` and ``"showcase"``.
    sizes_mb : dict of str to float
        Compressed archive sizes in megabytes keyed by ``"clouds"`` and ``"showcase"``.

    Returns
    -------
    content : str
        Formatted Markdown content for ``README_ZENODO.md``.
    """
    # 1. Assemble archive inventory and usage instructions
    lines = [
        f"# mGFD {version} Multi-Lake Benchmark Datasets and Showcase Media",
        "",
        (
            "Open-access archive accompanying the `mGFD` Python library "
            "(https://github.com/gstinoco/mGFD)"
        ),
        "and the reproducible research repository (https://github.com/gstinoco/mGFD-research).",
        "",
        "## Included archives",
        "",
        (
            f"1. `mGFD-{version}-lakes-clouds.tar.gz` "
            f"({sizes_mb['clouds']:.2f} MB, {counts['clouds']} files): "
            "20 real-world geographic lake contours, 100 area-calibrated natural point "
            "clouds across Scales 1 to 5 (418 to 46,229 nodes, CSV + PNG), and "
            "`data/manifest.json`."
        ),
        (
            f"2. `mGFD-{version}-showcase-media.tar.gz` "
            f"({sizes_mb['showcase']:.2f} MB, {counts['showcase']} files): "
            "curated Scale 2 PNG surfaces, MP4 transient animations, and ParaView "
            "`.vtp` exports across five representative lakes (`Zirahuen`, `Patzcuaro`, "
            "`Huron`, `Titicaca`, `Ness`) and 9 PDE families."
        ),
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
    ]

    # 2. Append publication citation and join Markdown lines
    lines.extend(
        [
            "## Citation",
            "",
            (
                "Tinoco-Guerrero, G., Domínguez-Mota, F. J., Guzmán-Torres, J. A., "
                "Pedraza-Jiménez, G., & Tinoco-Ruiz, J. G. (2025). "
                "mGFD: A meshless generalized finite difference method. "
                "Computers & Mathematics with Applications, 195, 396-418. "
                "https://doi.org/10.1016/j.camwa.2025.07.034"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _default_version() -> str:
    """
    Resolve the default release version string from the installed ``mGFD`` package.

    Returns
    -------
    version : str
        Tag formatted as ``"v<mGFD.__version__>"``, falling back to ``"v0.13.3"``.
    """
    try:
        import mGFD

        return f"v{mGFD.__version__}"
    except Exception:
        return "v0.13.3"


def build_zenodo_archives(
    output_dir: Path, version: str = "", verbose: bool = True
) -> Dict[str, Path]:
    """
    Package lake cloud datasets and showcase assets for Zenodo deposition.

    Parameters
    ----------
    output_dir : pathlib.Path
        Destination directory where archives, checksums, and README are written.
    version : str, default=""
        Release tag embedded in archive filenames. Uses ``_default_version()`` when empty.
    verbose : bool, default=True
        Print generated file paths and sizes to stdout.

    Returns
    -------
    artifacts : dict of str to pathlib.Path
        Mapping with keys ``"clouds_tar"``, ``"showcase_tar"``, ``"checksums"``,
        and ``"readme"``.
    """
    # 1. Collect dataset and showcase source files
    version = version or _default_version()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = _RESEARCH_DIR / "data"
    showcase_dir = _RESEARCH_DIR / "results" / "showcase"

    cloud_files = [p for p in data_dir.rglob("*") if p.is_file()]
    showcase_files = [p for p in showcase_dir.rglob("*") if p.is_file()]

    if not cloud_files:
        raise FileNotFoundError(f"No dataset files found under {data_dir}")
    if not showcase_files:
        raise FileNotFoundError(f"No showcase files found under {showcase_dir}")

    # 2. Build deterministic gzipped tarballs
    clouds_tar = output_dir / f"mGFD-{version}-lakes-clouds.tar.gz"
    showcase_tar = output_dir / f"mGFD-{version}-showcase-media.tar.gz"

    n_clouds = _write_deterministic_tar(clouds_tar, _RESEARCH_DIR, cloud_files)
    n_showcase = _write_deterministic_tar(showcase_tar, _RESEARCH_DIR, showcase_files)

    # 3. Write SHA-256 checksums and Zenodo README
    checksum_lines = [
        f"{_sha256_file(clouds_tar)}  {clouds_tar.name}",
        f"{_sha256_file(showcase_tar)}  {showcase_tar.name}",
    ]
    sums_path = output_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    sizes_mb = {
        "clouds": clouds_tar.stat().st_size / (1024.0 * 1024.0),
        "showcase": showcase_tar.stat().st_size / (1024.0 * 1024.0),
    }
    readme_path = output_dir / "README_ZENODO.md"
    readme_path.write_text(
        _build_zenodo_readme(version, {"clouds": n_clouds, "showcase": n_showcase}, sizes_mb),
        encoding="utf-8",
    )

    if verbose:
        print(f"Built {clouds_tar} ({sizes_mb['clouds']:.2f} MB, {n_clouds} files)")
        print(f"Built {showcase_tar} ({sizes_mb['showcase']:.2f} MB, {n_showcase} files)")
        print(f"Wrote {sums_path} and {readme_path}")

    return {
        "clouds_tar": clouds_tar,
        "showcase_tar": showcase_tar,
        "checksums": sums_path,
        "readme": readme_path,
    }


def main() -> None:
    """
    Parse CLI arguments and build Zenodo release tarballs.
    """
    default_out = (
        _REPO_ROOT / "dist" / "zenodo"
        if (_REPO_ROOT / "src").is_dir()
        else _RESEARCH_DIR / "dist" / "zenodo"
    )
    parser = argparse.ArgumentParser(
        description="Package mGFD benchmark datasets and showcase media for Zenodo."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Destination directory for Zenodo archives.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=_default_version(),
        help="Release tag embedded in archive filenames (default: installed mGFD version).",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress console progress output.")
    args = parser.parse_args()
    build_zenodo_archives(output_dir=args.output_dir, version=args.version, verbose=not args.quiet)


if __name__ == "__main__":
    main()
