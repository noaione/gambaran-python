"""Generate the GitHub release body from CHANGELOG.md.

The workflow passes the tag in VERSION (refs/tags/vX.Y.Z); the script extracts
the matching section from the changelog, wraps it in the standard release
preamble and writes CHANGELOG-GENERATED.md for softprops/action-gh-release.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.absolute()
CHANGELOG_FILE = ROOT_DIR / "CHANGELOG.md"
GENERATED_FILE = ROOT_DIR / "CHANGELOG-GENERATED.md"

DEFAULT_INDEX_URL = "https://pypi.serik.at/simple/"

INNER_DESC = """Automatically generated from the project changelog.

- Full changelog: [CHANGELOG.md](https://github.com/noaione/gambaran-python/blob/master/CHANGELOG.md)
- Bug reports: [issue tracker](https://github.com/noaione/gambaran-python/issues/new)

## Changelog
"""

OUTER_DESC = """
---

## Installation

```bash
pip install --index-url {index_url} gambaran=={version}
```

## Wheels in this release

Every platform ships three wheels:

| Wheel | Interpreter |
| --- | --- |
| `...cp312-abi3...whl` | CPython 3.12 and newer, GIL build (stable ABI) |
| `...cp314-cp314t...whl` | free-threaded CPython 3.14 |
| `...cp315-abi3.abi3t...whl` | CPython 3.15 and newer, GIL and free-threaded (PEP 803) |

Platforms: `linux-x86_64` (manylinux), `musllinux-x86_64`,
`macos-arm64` and `windows-x64`.

"""


def _crate_version() -> str:
    """Reads the workspace version, used when VERSION is not a tag ref."""
    text = (ROOT_DIR / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise SystemExit("could not find the workspace version in Cargo.toml")
    return match.group(1)


def resolve_version() -> str:
    """Resolves the release version from VERSION, falling back to Cargo.toml."""
    reference = os.getenv("VERSION", "").strip()
    if reference.startswith("refs/tags/"):
        reference = reference.rsplit("/", 1)[-1]
    if not reference:
        return _crate_version()
    return reference.removeprefix("v")


def extract_changelog(version: str) -> str:
    """Returns the changelog section for the given version, without its heading."""
    heading = f"## [{version}]"
    collected: list[str] = []
    started = False
    for line in CHANGELOG_FILE.read_text(encoding="utf-8").splitlines():
        if started and line.startswith("## ["):
            break
        if line.startswith(heading):
            started = True
            continue
        if started:
            collected.append(line)
    return "\n".join(collected).strip()


def build_body(version: str) -> str:
    """Builds the complete release body."""
    section = extract_changelog(version)
    if not section:
        section = f"No changelog entry was written for version {version}."
    index_url = os.getenv("PYPI_INDEX_URL", DEFAULT_INDEX_URL)
    parts = [
        INNER_DESC.strip(),
        section,
        OUTER_DESC.format(index_url=index_url, version=version).strip(),
    ]
    return "\n\n".join(parts) + "\n"


def main() -> int:
    """Runs the generator."""
    parser = argparse.ArgumentParser(description="Generate the release body from CHANGELOG.md")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the body instead of writing CHANGELOG-GENERATED.md",
    )
    parser.add_argument("--version", default=None, help="Override the detected version")
    args = parser.parse_args()

    version = args.version or resolve_version()
    body = build_body(version)

    if args.dry_run:
        sys.stdout.write(body)
        return 0

    GENERATED_FILE.write_text(body, encoding="utf-8")
    print(f"wrote {GENERATED_FILE.relative_to(ROOT_DIR)} for {version}")

    output_path = os.getenv("GITHUB_OUTPUT")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as handle:
            handle.write(f"version={version}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
