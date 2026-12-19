"""Collect the licences of every Rust crate the extension module links.

Writes crates/gambaran-python/licenses/rust-crates.txt, which each wheel ships. Run it
again after changing dependencies; `--check` fails when the file is stale.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.absolute()
OUTPUT = ROOT_DIR / "crates" / "gambaran-python" / "licenses" / "rust-crates.txt"
NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "PATENTS")


def linked_crates() -> list[dict]:
    """Returns the packages compiled into the module, on any platform."""
    metadata = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--locked"], cwd=ROOT_DIR)  # ruff: ignore[start-process-with-partial-path]
    )
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    seen: set[str] = set()
    todo = [key for key, package in packages.items() if package["name"] == "gambaran-python"]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        for dependency in nodes[key]["deps"]:
            # build scripts and macros run at build time and are not shipped.
            macro = any("proc-macro" in target["kind"] for target in packages[dependency["pkg"]]["targets"])
            if not macro and any(kind["kind"] is None for kind in dependency["dep_kinds"]):
                todo.append(dependency["pkg"])
    ours = set(metadata["workspace_members"])
    return sorted((packages[key] for key in seen - ours), key=lambda p: (p["name"], p["version"]))


def licence_files(package: dict) -> list[Path]:
    """Returns the licence files of a crate, or of the repository around it."""
    directory = Path(package["manifest_path"]).parent
    for place in [directory, *list(directory.parents)[:2]]:
        found = sorted(f for f in place.iterdir() if f.is_file() and f.name.upper().startswith(NAMES))
        if found:
            return found
    return []


def build() -> str:
    """Builds the file: one list of crates, then each distinct licence text once."""
    index = []
    texts: dict[str, list[str]] = {}
    for package in linked_crates():
        label = f"{package['name']} {package['version']}"
        index.append(f"{label}: {package['license']}")
        for path in licence_files(package):
            text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
            users = texts.setdefault(text, [])
            if label not in users:
                users.append(label)
    rule = "-" * 80
    parts = [
        "Rust crates compiled into the gambaran extension module.",
        "\n".join(index),
        *(f"{rule}\n{', '.join(users)}\n{rule}\n\n{text}" for text, users in texts.items()),
    ]
    return "\n\n".join(parts) + "\n"


def main() -> int:
    """Writes the file, or checks it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail instead of writing when the file is stale")
    args = parser.parse_args()
    body = build()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != body:
            print(f"{OUTPUT.relative_to(ROOT_DIR)} is stale: run scripts/collect_licenses.py", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(body, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
