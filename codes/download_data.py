"""
download_data - Fetch or Regenerate mGFD Multi-Lake Benchmark Datasets

Overview:
    Restores the 100 pre-generated area-calibrated lake point clouds (and optional Scale 2
    showcase media) inside mGFD-research either from a published Zenodo record, from local
    tarballs, or by deterministically regenerating all clouds from the 20 bundled raw lake
    contours via generate_datasets.py.

Public API:
    extract_tar_safely          Safely extract a .tar.gz archive preventing path traversal.
    download_from_zenodo        Query a Zenodo record API, download archives, verify digests, and extract.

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
import hashlib                                                                                                                          # Checksum verification.
import json                                                                                                                             # Zenodo REST JSON decoding.
import os                                                                                                                               # Environment variable lookup.
import subprocess                                                                                                                       # Local regeneration fallback.
import sys                                                                                                                              # Active Python interpreter path.
import tarfile                                                                                                                          # Safe gzipped tar extraction.
import tempfile                                                                                                                         # Temporary download staging.
import urllib.request                                                                                                                   # Stdlib HTTP download client.
from pathlib import Path                                                                                                                # Cross-platform path handling.
from typing import List                                                                                                                 # Static type annotations.

_CODES_DIR            = Path(__file__).resolve().parent                                                                                 # codes/ directory.
_RESEARCH_DIR         = _CODES_DIR.parent                                                                                               # Benchmarks repository root.
DEFAULT_ZENODO_RECORD = "24913186"                                                                                                      # Zenodo concept record ID.


def _file_digest(path: Path, algo: str) -> str:                                                                                         # Compute hex file digest.
    """Compute a streaming cryptographic digest (md5 or sha256) for a local file."""
    h = hashlib.new(algo)                                                                                                               # Instantiate requested hasher.
    with path.open("rb") as f:                                                                                                          # Stream file in 1 MiB blocks.
        for chunk in iter(lambda: f.read(1 << 20), b""):                                                                                # Read next block.
            h.update(chunk)                                                                                                             # Update hash state.
    return h.hexdigest()                                                                                                                # Return lowercase hex string.


def extract_tar_safely(archive_path: Path, dest_dir: Path) -> int:                                                                      # Safe tar.gz extraction.
    """Extract a tar archive into dest_dir while rejecting absolute or parent-escaping paths."""
    resolved_dest = dest_dir.resolve()                                                                                                  # Canonical destination root.
    extracted     = 0                                                                                                                   # Extracted member counter.
    with tarfile.open(archive_path, "r:gz") as tf:                                                                                      # Open gzipped tar archive.
        members = tf.getmembers()                                                                                                       # Inspect all entries first.
        for member in members:                                                                                                          # Validate every archive path.
            target = (resolved_dest / member.name).resolve()                                                                            # Resolve candidate output path.
            if not str(target).startswith(str(resolved_dest) + os.sep) and target != resolved_dest:                                     # Reject directory traversal.
                raise ValueError(f"Unsafe path in archive {archive_path.name}: {member.name}")                                          # Abort on malicious entry.
        tf.extractall(path=resolved_dest, members=members)                                                                              # Extract verified members.
        extracted = len(members)                                                                                                        # Record count extracted.
    return extracted                                                                                                                    # Return total members extracted.


def download_from_zenodo(
    record_id: str,
    dest_dir: Path,
    with_showcase: bool = False,
    verbose: bool = True,
) -> List[Path]:                                                                                                                        # Download Zenodo archives.
    """Download dataset (and optional showcase) archives from a Zenodo record ID."""
    api_url = f"https://zenodo.org/api/records/{record_id.strip()}"                                                                     # Zenodo record metadata endpoint.
    if verbose:                                                                                                                         # Log Zenodo lookup.
        print(f"Fetching Zenodo metadata: {api_url}")                                                                                   # Print record URL.

    req = urllib.request.Request(api_url, headers={"Accept": "application/json", "User-Agent": "mGFD-research/0.13.0"})                 # Standard API request headers.
    with urllib.request.urlopen(req, timeout=30) as resp:                                                                               # Query Zenodo REST API.
        payload = json.loads(resp.read().decode("utf-8"))                                                                               # Parse JSON record metadata.

    files = payload.get("files", [])                                                                                                    # File entries in Zenodo record.
    if not files:                                                                                                                       # Guard empty Zenodo record.
        raise RuntimeError(f"Zenodo record {record_id} lists no downloadable files.")                                                   # Fail clearly.

    extracted_archives: List[Path] = []                                                                                                 # Track processed archives.
    with tempfile.TemporaryDirectory(prefix="mgfd_zenodo_") as tmp:                                                                     # Clean temporary staging dir.
        tmp_dir = Path(tmp)                                                                                                             # Path wrapper for temp dir.
        for entry in files:                                                                                                             # Filter requested archives.
            key = entry.get("key", "")                                                                                                  # Remote filename in Zenodo.
            if not key.endswith(".tar.gz"):                                                                                             # Skip README/checksum text files.
                continue                                                                                                                # Next record entry.
            if "showcase" in key and not with_showcase:                                                                                 # Skip showcase unless requested.
                continue                                                                                                                # Next record entry.

            dl_url   = entry["links"]["self"]                                                                                           # Direct file download URL.
            checksum = entry.get("checksum", "")                                                                                        # Format: 'md5:<hex>' or 'sha256:'.
            local_gz = tmp_dir / key                                                                                                    # Temporary local tarball path.

            if verbose:                                                                                                                 # Log download start.
                print(f"Downloading {key} ...")                                                                                         # Print filename.
            urllib.request.urlretrieve(dl_url, local_gz)                                                                                # Download archive to temp path.

            if ":" in checksum:                                                                                                         # Verify Zenodo integrity hash.
                algo, expected = checksum.split(":", 1)                                                                                 # Split algorithm and hex digest.
                actual         = _file_digest(local_gz, algo)                                                                           # Compute downloaded digest.
                if actual.lower() != expected.lower():                                                                                  # Enforce exact checksum match.
                    raise ValueError(f"Checksum mismatch for {key}: expected {expected}, got {actual}")                                 # Abort on corruption.

            n_items = extract_tar_safely(local_gz, dest_dir)                                                                            # Extract safely into dest_dir.
            extracted_archives.append(Path(key))                                                                                        # Record extracted archive name.
            if verbose:                                                                                                                 # Log extraction result.
                print(f"Extracted {n_items} entries from {key} into {dest_dir}")                                                        # Print extracted count.

    if not extracted_archives:                                                                                                          # Guard unmatched filter.
        raise RuntimeError(f"No matching .tar.gz archives found in Zenodo record {record_id}.")                                         # Fail clearly.
    return extracted_archives                                                                                                           # Return extracted filenames.


def main() -> None:                                                                                                                     # CLI entry point.
    """Parse CLI flags to download Zenodo archives, extract local tarballs, or regenerate clouds."""
    parser = argparse.ArgumentParser(description="Restore mGFD benchmark clouds from Zenodo, local archives, or raw lake contours.")    # CLI argument parser.
    parser.add_argument(
        "--zenodo-record",
        type=str,
        default=os.environ.get("MGFD_ZENODO_RECORD", DEFAULT_ZENODO_RECORD),
        help=f"Published Zenodo record ID (default: {DEFAULT_ZENODO_RECORD}, or set MGFD_ZENODO_RECORD).",
    )
    parser.add_argument("--with-showcase", action="store_true", help="Also download the Scale 2 showcase media archive.")               # Optional showcase toggle.
    parser.add_argument("--from-tar", type=Path, nargs="+", help="Extract one or more local .tar.gz archives.")                         # Local archive extraction path.
    parser.add_argument("--regenerate", action="store_true", help="Regenerate all 100 clouds from the 20 bundled contours.")            # Offline regeneration flag.
    parser.add_argument("--workers", type=int, default=4, help="Worker count passed to generate_datasets.py with --regenerate.")        # Parallel worker count.
    parser.add_argument("--quiet", action="store_true", help="Suppress console progress output.")                                       # Quiet mode flag.
    args = parser.parse_args()                                                                                                          # Parse CLI options.

    if args.from_tar:                                                                                                                   # Extract user-supplied tarballs.
        for tar_path in args.from_tar:                                                                                                  # Process each local archive.
            n = extract_tar_safely(tar_path, _RESEARCH_DIR)                                                                             # Extract safely.
            if not args.quiet:                                                                                                          # Log progress if verbose.
                print(f"Extracted {n} entries from {tar_path} into {_RESEARCH_DIR}")                                                    # Print extracted count.
        return                                                                                                                          # Done with local extraction.

    if args.regenerate:                                                                                                                 # Run offline dataset builder.
        cmd = [sys.executable, str(_CODES_DIR / "generate_datasets.py"), "--workers", str(args.workers)]                                # Build regeneration command.
        subprocess.run(cmd, check=True)                                                                                                 # Execute dataset generator.
        return                                                                                                                          # Done regenerating.

    if args.zenodo_record:                                                                                                              # Fetch from Zenodo record ID.
        download_from_zenodo(args.zenodo_record, _RESEARCH_DIR, with_showcase=args.with_showcase, verbose=not args.quiet)               # Download and extract.
        return                                                                                                                          # Done downloading.

    parser.error("Specify --zenodo-record <ID>, --from-tar <ARCHIVE>, or --regenerate.")                                                # Require an explicit action.


if __name__ == "__main__":                                                                                                              # Direct script execution guard.
    main()                                                                                                                              # Run CLI entry point.
