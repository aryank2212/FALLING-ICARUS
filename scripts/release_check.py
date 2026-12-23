"""Release bookkeeping for .github/workflows/release.yml.

    python scripts/release_check.py            the version is the same in pyproject.toml and skywatch/__init__.py
    python scripts/release_check.py v0.2.0     ... and is the tag's, and CHANGELOG.md has a section for it (printed)
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notes(changelog: str, version: str) -> str:
    """The body of the ``## [version]`` section, or an empty string."""
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.M | re.S)
    return m.group(1).strip() if m else ""


def main(argv: list[str]) -> int:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    m = re.search(r'^__version__ = "([^"]+)"', (ROOT / "skywatch/__init__.py").read_text(), re.M)
    if m is None or m.group(1) != version:
        print(f"pyproject.toml says {version}, skywatch/__init__.py says {m and m.group(1)}", file=sys.stderr)
        return 1
    if not argv:
        print(version)
        return 0
    if argv[0] != f"v{version}":
        print(f"the tag is {argv[0]} but the version is {version}", file=sys.stderr)
        return 1
    text = notes((ROOT / "CHANGELOG.md").read_text(), version)
    if not text:
        print(f"CHANGELOG.md has no text under '## [{version}]'", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
