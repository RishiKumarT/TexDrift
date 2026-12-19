"""Download the pinned Mendeley release, or audit a manually downloaded archive."""
import argparse
import hashlib
import json
import shutil
import stat
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

SOURCE = "https://data.mendeley.com/datasets/vncdwps24r/5"
DOWNLOAD = "https://data.mendeley.com/public-api/zip/vncdwps24r/download/5"
INBOX = Path(__file__).resolve().parents[1] / "data" / "inbox"
MAX_EXPANDED = 12 * 1024**3


def extract(archive, root, output_budget):
    with zipfile.ZipFile(archive) as bundle:
        size = sum(entry.file_size for entry in bundle.infolist())
        if size > output_budget or size > shutil.disk_usage(root).free:
            raise ValueError("Archive extraction exceeds available space or expansion budget")
        paths = set()
        for entry in bundle.infolist():
            parts = PurePosixPath(entry.filename).parts
            if not parts or any(part in {"/", ".."} or ":" in part or chr(92) in part for part in parts):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
            target = (root / entry.filename).resolve()
            key = str(target).casefold()
            if not target.is_relative_to(root.resolve()) or key in paths:
                raise ValueError(f"Unsafe or duplicate archive path: {entry.filename}")
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Unsupported symlink: {entry.filename}")
            paths.add(key)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Official ZIP downloaded using Mendeley Download All")
    args = parser.parse_args()
    INBOX.mkdir(parents=True, exist_ok=True)
    archive = INBOX / "fabrid-v5.zip"
    if args.archive:
        if args.archive.resolve() != archive.resolve():
            if archive.exists():
                raise SystemExit(f"Archive already exists at {archive}")
            shutil.copyfile(args.archive, archive)
    elif not archive.exists():
        staging = archive.with_suffix(".zip.part")
        try:
            with urllib.request.urlopen(DOWNLOAD, timeout=30) as response, staging.open("wb") as output:
                shutil.copyfileobj(response, output)
            if not zipfile.is_zipfile(staging):
                raise ValueError("Mendeley response was not a ZIP. Use Download All on the official record.")
            staging.replace(archive)
        finally:
            staging.unlink(missing_ok=True)
    extracted = INBOX / "fabrid-v5"
    staging = INBOX / "fabrid-v5.extracting"
    if extracted.exists() or staging.exists():
        raise SystemExit("Extraction already exists or is incomplete. Inspect the inbox before retrying.")
    staging.mkdir()
    size = extract(archive, staging, MAX_EXPANDED)
    nested = sorted(staging.rglob("*.zip"))
    for child in nested:
        destination = child.with_suffix("")
        destination.mkdir()
        size += extract(child, destination, MAX_EXPANDED - size)
    with archive.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    receipt = {
        "source": SOURCE,
        "doi": "10.17632/vncdwps24r.5",
        "license": "CC BY 4.0",
        "archive_bytes": archive.stat().st_size,
        "expanded_bytes": size,
        "sha256": sha,
        "unexpanded_nested_zips": [
            str(path.relative_to(staging)) for path in sorted(staging.rglob("*.zip")) if path not in nested
        ],
    }
    staging.replace(extracted)
    (INBOX / "fabrid-v5-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
