#!/usr/bin/env python3
"""Vendor the full, standalone llm_comms inference engine from a local amibot_server checkout.

Usage (from amibot_traductor):
    python tools/import_llm_comms.py ../amibot_server

Requires a local, authenticated checkout of the private source repository.
This copies source only; it does not compile, download models, or modify amibot_server.
"""
from pathlib import Path
import shutil
import sys

SOURCE_SUBDIR = Path("resources/llm_comms")
DEST_SUBDIR = Path("engine/llm_comms")

def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python tools/import_llm_comms.py PATH_TO_AMIBOT_SERVER", file=sys.stderr)
        return 2
    source_repo = Path(sys.argv[1]).expanduser().resolve()
    source = source_repo / SOURCE_SUBDIR
    destination = Path(__file__).resolve().parents[1] / DEST_SUBDIR
    required = ("CMakeLists.txt", "LICENSE", "src/CMakeLists.txt", "include/llm_comms.h", "ggml/CMakeLists.txt")
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        print("Source incomplete or incorrect: " + ", ".join(missing), file=sys.stderr)
        return 1
    if destination.exists():
        print(f"Destination already exists: {destination}. Remove it explicitly before reimporting.", file=sys.stderr)
        return 1
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(
        ".git", "build", "Debug", "Release", "__pycache__", "*.obj", "*.o", "*.dll", "*.exe", "*.lib", "*.so"
    ))
    count = sum(p.is_file() for p in destination.rglob("*"))
    print(f"Copied {count} source files to {destination}")
    print("Review license, compile the standalone engine, and test the TranslateGemma GGUF before use.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
