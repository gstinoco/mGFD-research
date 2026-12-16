"""
codes.download_data - Fetch or Regenerate mGFD Multi-Lake Benchmark Datasets

Overview:
    Restores the 100 pre-generated area-calibrated lake point clouds (and optional Scale 2
    showcase media) inside mGFD-research either from a published Zenodo record, from local
    tarballs, or by deterministically regenerating all clouds from the 20 bundled raw lake
    contours via generate_datasets.py.

Public API:
    extract_tar_safely          Safely extract a .tar.gz archive preventing path traversal.
    download_from_zenodo        Download, verify, and extract archives from a Zenodo record.
    main                        Parse CLI flags to restore or regenerate benchmark clouds.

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
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import List

_CODES_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _CODES_DIR.parent
DEFAULT_ZENODO_RECORD = "24913186"


def _file_digest(path: Path, algo: str) -> str:
    """
    Compute a streaming cryptographic digest for a local file.

    Parameters
    ----------
    path : pathlib.Path
        Local file to hash.
    algo : str
        Hash algorithm name accepted by ``hashlib.new`` (e.g. ``"md5"`` or ``"sha256"``).

    Returns
    -------
    digest : str
        Lowercase hexadecimal digest string.
    """
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_tar_safely(archive_path: Path, dest_dir: Path) -> int:
    """
    Extract a gzipped tar archive while rejecting absolute or parent-escaping paths.

    Parameters
    ----------
    archive_path : pathlib.Path
        Path to the ``.tar.gz`` archive to extract.
    dest_dir : pathlib.Path
        Target directory into which archive entries are extracted.

    Returns
    -------
    extracted : int
        Number of archive members extracted.
    """
    resolved_dest = dest_dir.resolve()
    extracted = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            target = (resolved_dest / member.name).resolve()
            if not str(target).startswith(str(resolved_dest) + os.sep) and target != resolved_dest:
                raise ValueError(f"Unsafe path in archive {archive_path.name}: {member.name}")
        tf.extractall(path=resolved_dest, members=members)
        extracted = len(members)
    return extracted


def download_from_zenodo(
    record_id: str,
    dest_dir: Path,
    with_showcase: bool = False,
    verbose: bool = True,
) -> List[Path]:
    """
    Download dataset and optional showcase archives from a Zenodo record ID.

    Parameters
    ----------
    record_id : str
        Published Zenodo numeric record identifier.
    dest_dir : pathlib.Path
        Destination directory where archives are extracted.
    with_showcase : bool, default=False
        When ``True``, also download and extract showcase media archives.
    verbose : bool, default=True
        Print download and extraction progress to stdout.

    Returns
    -------
    extracted_archives : list of pathlib.Path
        Filenames of the archives downloaded and extracted.
    """
    # 1. Query Zenodo record metadata and retrieve file listings
    api_url = f"https://zenodo.org/api/records/{record_id.strip()}"
    if verbose:
        print(f"Fetching Zenodo metadata: {api_url}")

    req = urllib.request.Request(
        api_url, headers={"Accept": "application/json", "User-Agent": "mGFD-research"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    files = payload.get("files", [])
    if not files:
        raise RuntimeError(f"Zenodo record {record_id} lists no downloadable files.")

    # 2. Download matching archives, verify checksums, and extract safely
    extracted_archives: List[Path] = []
    with tempfile.TemporaryDirectory(prefix="mgfd_zenodo_") as tmp:
        tmp_dir = Path(tmp)
        for entry in files:
            key = entry.get("key", "")
            if not key.endswith(".tar.gz"):
                continue
            if "showcase" in key and not with_showcase:
                continue

            dl_url = entry["links"]["self"]
            checksum = entry.get("checksum", "")
            local_gz = tmp_dir / key

            if verbose:
                print(f"Downloading {key} ...")
            urllib.request.urlretrieve(dl_url, local_gz)

            if ":" in checksum:
                algo, expected = checksum.split(":", 1)
                actual = _file_digest(local_gz, algo)
                if actual.lower() != expected.lower():
                    raise ValueError(
                        f"Checksum mismatch for {key}: expected {expected}, got {actual}"
                    )

            n_items = extract_tar_safely(local_gz, dest_dir)
            extracted_archives.append(Path(key))
            if verbose:
                print(f"Extracted {n_items} entries from {key} into {dest_dir}")

    # 3. Validate that at least one archive was restored
    if not extracted_archives:
        raise RuntimeError(f"No matching .tar.gz archives found in Zenodo record {record_id}.")
    return extracted_archives


def main() -> None:
    """
    Parse CLI flags to download Zenodo archives, extract local tarballs, or regenerate clouds.
    """
    # 1. Parse command-line restoration options
    parser = argparse.ArgumentParser(
        description=(
            "Restore mGFD benchmark clouds from Zenodo, local archives, or raw lake contours."
        )
    )
    parser.add_argument(
        "--zenodo-record",
        type=str,
        default=os.environ.get("MGFD_ZENODO_RECORD", DEFAULT_ZENODO_RECORD),
        help=(
            f"Published Zenodo record ID (default: {DEFAULT_ZENODO_RECORD}, "
            "or set MGFD_ZENODO_RECORD)."
        ),
    )
    parser.add_argument(
        "--with-showcase",
        action="store_true",
        help="Also download the Scale 2 showcase media archive.",
    )
    parser.add_argument(
        "--from-tar", type=Path, nargs="+", help="Extract one or more local .tar.gz archives."
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate all 100 clouds from the 20 bundled contours.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Worker count passed to generate_datasets.py with --regenerate.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress console progress output.")
    args = parser.parse_args()

    # 2. Dispatch local extraction, regeneration, or Zenodo download
    if args.from_tar:
        for tar_path in args.from_tar:
            n = extract_tar_safely(tar_path, _RESEARCH_DIR)
            if not args.quiet:
                print(f"Extracted {n} entries from {tar_path} into {_RESEARCH_DIR}")
        return

    if args.regenerate:
        cmd = [
            sys.executable,
            str(_CODES_DIR / "generate_datasets.py"),
            "--workers",
            str(args.workers),
        ]
        subprocess.run(cmd, check=True)
        return

    if args.zenodo_record:
        download_from_zenodo(
            args.zenodo_record,
            _RESEARCH_DIR,
            with_showcase=args.with_showcase,
            verbose=not args.quiet,
        )
        return

    parser.error("Specify --zenodo-record <ID>, --from-tar <ARCHIVE>, or --regenerate.")


if __name__ == "__main__":
    main()
