"""CLI: ``python -m foundational_fetch.cli <command>``.

Commands:
  list      show registry entries
  resolve   resolve remote files for a dataset (dry-run; --fetch to download)
  fetch     download a dataset (--dry-run, --yes for large sets)
  validate  inspect downloaded files under a directory
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .downloaders.base import fetch_all, resolve_files
from .registry.loader import get_dataset, load_registry

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _cmd_list(args) -> int:
    for entry in load_registry():
        print(f"{entry['id']:20s} {entry['modality']:35s} {entry['licence']:10s} {entry['download_status']}")
    return 0


def _cmd_resolve(args) -> int:
    entry = get_dataset(args.id)
    files = resolve_files(entry)
    total = sum(f.size_bytes or 0 for f in files)
    print(f"{entry['id']}: {len(files)} files, {total / 1024**3:.2f} GiB (known sizes)")
    for f in files[: args.limit]:
        print(f"  {f.name}\t{f.size_bytes}\t{f.url[:90]}")
    if len(files) > args.limit:
        print(f"  ... {len(files) - args.limit} more")
    return 0


def _cmd_fetch(args) -> int:
    import fnmatch
    entry = get_dataset(args.id)
    files = resolve_files(entry)
    if getattr(args, "include", None):
        pats = args.include.split(",")
        files = [f for f in files
                 if any(fnmatch.fnmatch(f.name, p) for p in pats)]
        print(f"include filter -> {len(files)} files")
    dest = Path(args.dest) if args.dest else DATA_DIR / entry["id"]
    results = fetch_all(
        entry["id"], files, dest,
        dry_run=args.dry_run, assume_yes=args.yes,
    )
    if args.dry_run:
        print(f"dry-run: {len(files)} files would be fetched to {dest}")
    else:
        print(f"fetched {len(results)} files to {dest}")
    return 0


def _cmd_validate(args) -> int:
    from .validators.inspect import main as validate_main

    argv = [args.path] + (["--dataset-id", args.id] if args.id else [])
    if args.out:
        argv += ["--out", args.out]
    return validate_main(argv)


def main(argv: list[str] | None = None) -> int:
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="datasets")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list").set_defaults(func=_cmd_list)

    p = sub.add_parser("resolve")
    p.add_argument("id")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=_cmd_resolve)

    p = sub.add_parser("fetch")
    p.add_argument("id")
    p.add_argument("--dest", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true", help="confirm large downloads")
    p.add_argument("--include", default=None,
                   help="comma-separated fnmatch globs on filename")
    p.set_defaults(func=_cmd_fetch)

    p = sub.add_parser("validate")
    p.add_argument("path")
    p.add_argument("--id", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_validate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
