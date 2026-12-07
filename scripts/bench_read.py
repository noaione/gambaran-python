"""Compare how fast Pillow and gambaran read images, and what memory it takes.

    python scripts/bench_read.py [--runs 7] [--threads N] [file ...]

Without files it makes 12 MP pictures in a temporary directory. Two tasks:
``native`` decodes into whatever layout the library prefers, ``rgb`` ends with
an RGB NumPy array from both, which is the like for like comparison.

Needs a release build (``maturin develop --release``) and a Unix. JPEG XL is
compared when ``pillow-jxl-plugin`` is installed.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

LIBRARIES = ("pillow", "gambaran")
TASKS = ("native", "rgb")


def reader(library: str, task: str, threads: int):
    """A function that reads one file and returns what has to stay alive."""
    if library == "pillow":
        from PIL import Image

        with contextlib.suppress(ImportError):
            import pillow_jxl  # pyright: ignore[missing-import] # ruff: ignore[unused-import]

        Image.MAX_IMAGE_PIXELS = None

        def read(path: str):
            image = Image.open(path)
            image.load()
            if task == "native":
                return image
            return np.asarray(image if image.mode == "RGB" else image.convert("RGB"))

    else:
        import gambaran

        def read(path: str):
            image = gambaran.open(path, threads=threads).load()
            if task == "native":
                return image
            return np.asarray(image if image.mode == "RGB" else image.convert("RGB"))

    return read


def child(library: str, task: str, path: str, runs: int, threads: int) -> None:
    """One measurement in a process of its own, so the peak is only its own."""
    read = reader(library, task, threads)
    # macOS counts bytes, Linux kilobytes.
    unit = 1 if sys.platform == "darwin" else 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    first = read(path)
    peak = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * unit
    del first
    wall, cpu = [], []
    for _ in range(runs):
        start, busy = time.perf_counter(), time.process_time()
        read(path)
        wall.append(time.perf_counter() - start)
        cpu.append(time.process_time() - busy)
    print(json.dumps({"ms": statistics.median(wall) * 1000, "cpu": statistics.median(cpu) * 1000, "mb": peak / 1e6}))


def samples(directory: Path) -> list[Path]:
    from PIL import Image

    # Soft shapes with grain: neither a flat page nor pure noise.
    rng = np.random.default_rng(0)
    coarse = Image.fromarray(rng.integers(0, 256, (60, 80, 3), np.uint8))
    smooth = np.asarray(coarse.resize((4000, 3000), Image.Resampling.BICUBIC), np.int16)
    photo = Image.fromarray(np.clip(smooth + rng.normal(0, 4, smooth.shape), 0, 255).astype(np.uint8))
    gray = photo.convert("L")
    files = [
        ("jpeg-q90.jpg", photo, {"quality": 90}),
        ("jpeg-gray.jpg", gray, {"quality": 90}),
        ("png-rgb.png", photo, {}),
        ("png-gray.png", gray, {}),
        ("png-palette.png", photo.quantize(256), {}),
        ("webp-lossy.webp", photo, {"quality": 90}),
        ("webp-lossless.webp", photo, {"lossless": True}),
        ("avif-420.avif", photo, {"quality": 80, "speed": 8}),
        ("tiff-raw.tiff", photo, {}),
        ("tiff-deflate.tiff", photo, {"compression": "tiff_adobe_deflate"}),
        ("jpeg2000.jp2", photo, {}),
        ("gif.gif", photo, {}),
        ("bmp.bmp", photo, {}),
    ]
    if importlib.util.find_spec("pillow_jxl"):
        import pillow_jxl  # pyright: ignore[missing-import] # ruff: ignore[unused-import]

        files += [
            ("jxl-lossy.jxl", photo, {"quality": 90, "lossless_jpeg": False}),
            ("jxl-lossless.jxl", photo, {"lossless": True}),
            ("jxl-gray.jxl", gray, {"quality": 90}),
        ]
    for name, image, options in files:
        image.save(directory / name, **options)
    return [directory / name for name, _, _ in files]


def measure(library: str, task: str, path: Path, runs: int, threads: int) -> dict | None:
    command = [sys.executable, __file__, "--child", library, task, str(path), "--runs", str(runs)]
    command += ["--threads", str(threads)]
    done = subprocess.run(command, capture_output=True, text=True)
    return json.loads(done.stdout) if done.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--threads", type=int, default=-1, help="threads for gambaran only")
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(*args.child, args.runs, args.threads)
        return

    with tempfile.TemporaryDirectory() as temporary:
        files = args.files or samples(Path(temporary))
        for task in TASKS:
            print(f"\n## {task}\n")
            print("| file | size MB | pillow ms | gambaran ms | speed | pillow cpu ms | gambaran cpu ms ", end="")
            print("| pillow peak MB | gambaran peak MB |")
            print("| --- |" + " ---: |" * 8)
            for path in files:
                results = {library: measure(library, task, path, args.runs, args.threads) for library in LIBRARIES}
                row = [path.name, f"{path.stat().st_size / 1e6:.1f}"]
                old, new = results["pillow"], results["gambaran"]
                for key in ("ms", None, "cpu", "mb"):
                    if key is None:
                        row.append(f"{old['ms'] / new['ms']:.2f}x" if old and new else "-")
                    else:
                        row += [f"{r[key]:.1f}" if r else "failed" for r in (old, new)]
                print("| " + " | ".join(row) + " |", flush=True)


if __name__ == "__main__":
    main()
