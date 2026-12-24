"""Backup and restore of a station: one ``.tar.gz`` with everything in the data directory.

Databases are copied with SQLite's online backup, so a running server can be backed up. The archive holds the
private keys (report signing, nodes, login token): it is readable by its owner only, and should stay that way.
"""

from __future__ import annotations

import os
import sqlite3
import tarfile
import tempfile
import time
from contextlib import closing
from pathlib import Path

PREFIX = "skywatch-backup-"
ADSB = "adsb/"          # archive folder for the ADS-B database when it lives outside the data directory
_SKIP = ("-wal", "-shm", "-journal", ".tmp")


def _is_sqlite(p: Path) -> bool:
    with p.open("rb") as f:
        return f.read(16) == b"SQLite format 3\x00"


def _files(root: Path) -> list[Path]:
    fs = [p for p in root.rglob("*") if p.is_file() and not p.is_symlink() and not p.name.endswith(_SKIP)
          and not p.name.startswith(PREFIX) and not any(d.name.startswith(PREFIX) for d in p.parents)]
    # the audit log's signed head goes first: a log that is ahead of its head verifies, one behind it does not
    return sorted(fs, key=lambda p: (p.suffix != ".head", str(p)))


def create(data_dir: Path, out_dir: Path, adsb: Path | None = None, keep: int = 0) -> Path:
    """Write a backup to ``out_dir`` and return its path. ``adsb``: ADS-B database to include (None leaves every copy
    of it out: positions are the bulk of the data, and matter only for looking at old events again)."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"no data directory at {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{PREFIX}{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.tar.gz"
    part = final.with_name(final.name + ".part")
    try:
        with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as raw, \
                tarfile.open(fileobj=raw, mode="w:gz", compresslevel=3) as tar, \
                tempfile.TemporaryDirectory(dir=out_dir, prefix=PREFIX) as tmp:
            todo = [(p, str(p.relative_to(data_dir))) for p in _files(data_dir)]
            if adsb is not None and adsb.exists() and data_dir.resolve() not in adsb.resolve().parents:
                todo.append((adsb, ADSB + adsb.name))
            for p, name in todo:
                if not p.exists():      # replaced while we were working, such as an upload being cleaned up
                    continue
                if not _is_sqlite(p):
                    tar.add(p, name, recursive=False)
                    continue
                with closing(sqlite3.connect(p)) as src:
                    if adsb is None and src.execute("SELECT 1 FROM sqlite_master WHERE name = 'positions'").fetchone():
                        continue
                    copy = Path(tmp) / "copy.sqlite"
                    with closing(sqlite3.connect(copy)) as dst:
                        src.backup(dst)
                tar.add(copy, name)
                copy.unlink()
        part.replace(final)
    finally:
        part.unlink(missing_ok=True)
    if keep > 0:
        for old in sorted(out_dir.glob(f"{PREFIX}*.tar.gz"))[:-keep]:
            old.unlink()
    return final


def restore(archive: Path, data_dir: Path) -> int:
    """Unpack a backup into an empty (or missing) data directory; returns the number of files."""
    if data_dir.exists() and any(data_dir.iterdir()):
        raise FileExistsError(f"{data_dir} is not empty; restore into an empty directory, so nothing is overwritten")
    data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        tar.extractall(data_dir, members=members, filter="data")   # refuses links and paths that lead outside
    return sum(m.isfile() for m in members)
