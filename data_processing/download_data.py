"""
Download the official Walmart M5 dataset from Kaggle into data/raw/

Run from project root:
    python data_processing/download_data.py
    python data_processing/download_data.py --check-only
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import kagglehub

M5_COMPETITION = "m5-forecasting-accuracy"

REQUIRED_FILES: tuple[str, ...] = (
    "calendar.csv",
    "sell_prices.csv",
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "sample_submission.csv",
)


@dataclass(frozen=True)
class FileStatus:
    filename: str
    present: bool
    size_bytes: int | None


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def raw_data_dir() -> Path:
    return project_root() / "data" / "raw"


def _is_zip_file(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(2) == b"PK"


def _is_valid_csv(path: Path) -> bool:
    if not path.is_file() or _is_zip_file(path):
        return False
    with path.open("rb") as handle:
        header = handle.read(64)
    return bool(header) and b"," in header


def verify_dataset(raw_dir: Path) -> list[FileStatus]:
    statuses: list[FileStatus] = []
    for filename in REQUIRED_FILES:
        file_path = raw_dir / filename
        if _is_valid_csv(file_path):
            statuses.append(
                FileStatus(filename=filename, present=True, size_bytes=file_path.stat().st_size)
            )
        else:
            statuses.append(FileStatus(filename=filename, present=False, size_bytes=None))
    return statuses


def missing_files(raw_dir: Path) -> list[str]:
    return [s.filename for s in verify_dataset(raw_dir) if not s.present]


def download_competition(force_download: bool = False) -> Path:
    cache_dir = kagglehub.competition_download(
        M5_COMPETITION,
        force_download=force_download,
    )
    return Path(cache_dir)


def copy_required_files(source_dir: Path, raw_dir: Path, filenames: list[str]) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for filename in filenames:
        source = source_dir / filename
        if not _is_valid_csv(source):
            raise FileNotFoundError(f"Expected valid CSV in Kaggle cache: {source}")
        destination = raw_dir / filename
        shutil.copy2(source, destination)
        copied.append(destination)
        print(f"Saved to {destination} ({destination.stat().st_size:,} bytes)")
    return copied


def download_missing_files(raw_dir: Path, force: bool = False) -> list[Path]:
    targets = list(REQUIRED_FILES) if force else missing_files(raw_dir)
    if not targets:
        return []
    print(f"Downloading M5 from Kaggle ({M5_COMPETITION})...")
    source_dir = download_competition(force_download=force)
    return copy_required_files(source_dir, raw_dir, targets)


def print_report(raw_dir: Path) -> bool:
    statuses = verify_dataset(raw_dir)
    complete = all(s.present for s in statuses)
    print(f"\nM5 dataset verification: {raw_dir}")
    print("-" * 72)
    for status in statuses:
        if status.present:
            print(f"[OK]   {status.filename:<30} {status.size_bytes:>15,} bytes")
        else:
            print(f"[MISS] {status.filename}")
    print("-" * 72)
    if complete:
        print("Result: COMPLETE")
    else:
        missing = [s.filename for s in statuses if not s.present]
        print(f"Result: INCOMPLETE — missing: {', '.join(missing)}")
    return complete


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download official M5 data from Kaggle.")
    parser.add_argument("--raw-dir", type=Path, default=raw_data_dir())
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if not args.check_only:
        targets = list(REQUIRED_FILES) if args.force else missing_files(args.raw_dir)
        if targets:
            print(f"Fetching: {', '.join(targets)}")
            download_missing_files(args.raw_dir, force=args.force)
        else:
            print("All official M5 files already exist locally.")

    return 0 if print_report(args.raw_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
