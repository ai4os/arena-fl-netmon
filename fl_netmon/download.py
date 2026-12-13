"""Download the datasets: `python -m fl_netmon.download [name ...] [--data-dir DIR] [--force]`.

Without names, all datasets are downloaded. Files that are already present are skipped.
"""

from __future__ import annotations

import argparse

from fl_netmon.dataset import DATASETS, download, resolve_data_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="name",
                        help=f"datasets to download (default: all): {', '.join(DATASETS)}")
    parser.add_argument("--data-dir", default="",
                        help="target directory (default: $FL_NETMON_DATA_DIR or ./data)")
    parser.add_argument("--force", action="store_true", help="download again even if present")
    args = parser.parse_args(argv)
    unknown = [n for n in args.names if n not in DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from: {', '.join(DATASETS)}")

    for name in args.names or list(DATASETS):
        path = download(name, args.data_dir, force=args.force)
        print(f"{name}: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"data directory: {resolve_data_dir(args.data_dir)}")


if __name__ == "__main__":
    main()
