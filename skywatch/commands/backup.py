"""`skywatch backup` and `skywatch restore`: see skywatch/backup.py."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


def run_backup(a: argparse.Namespace) -> int:
    from ..backup import create
    from ..config import setting
    data = Path(a.data_dir)
    adsb = None if a.no_adsb else Path(setting("SKYWATCH_DB", data / "skywatch.sqlite"))
    try:
        p = create(data, Path(a.out) if a.out else data / "backups", adsb, a.keep)
    except OSError as e:
        print(f"error: {e}")
        return 2
    print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB). It contains this station's private keys: keep it private.")
    return 0


def run_restore(a: argparse.Namespace) -> int:
    from ..backup import restore
    try:
        n = restore(Path(a.archive), Path(a.data_dir))
    except (OSError, tarfile.TarError) as e:
        print(f"error: {e}")
        return 2
    print(f"restored {n} files to {a.data_dir}")
    return 0


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("backup", help="save databases, reports, logs and keys to one file (safe while running)")
    p.add_argument("--data-dir", default=data_dir())
    p.add_argument("--out", metavar="DIR", help="where to write it (default: <data-dir>/backups)")
    p.add_argument("--keep", type=int, default=0, metavar="N", help="then delete all but the newest N backups there")
    p.add_argument("--no-adsb", action="store_true", help="leave out aircraft positions, which are most of the size")
    p.set_defaults(fn=run_backup)
    p = sub.add_parser("restore", help="unpack a backup into an empty data directory")
    p.add_argument("archive")
    p.add_argument("--data-dir", default=data_dir())
    p.set_defaults(fn=run_restore)
