"""
export_for_notebooklm.py
========================
Crawls the entire repository and concatenates all source files into a single
text file that can be uploaded to NotebookLM (or any LLM) as a knowledge
source.

Each file is preceded by a clear header so that the LLM can distinguish
where one file ends and the next begins.

Usage
-----
    python scripts/export_for_notebooklm.py

    # Or specify a custom output path:
    python scripts/export_for_notebooklm.py --output custom_output.txt

    # Dry-run: print file list without writing:
    python scripts/export_for_notebooklm.py --dry-run

Output
------
    notebooklm_source.txt  (in the repository root by default)

Excluded paths
--------------
    .git/         version-control internals
    __pycache__/  compiled bytecode
    .venv/ venv/ env/       virtual environments
    node_modules/ JS dependencies
    *.egg-info/   build artefacts
    .pytest_cache/
    .mypy_cache/  .ruff_cache/
    build/ dist/  packaging output
    .idea/  .vscode/  editor settings
    data/         raw/large dataset files
    outputs/      pipeline output images / videos
    notebooklm_source.txt  the export file itself (avoids self-inclusion)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Directories to skip entirely (matched against any path component).
EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "build",
    "dist",
    "data",
    "outputs",
    "notebooks",  # Jupyter notebooks can be very large; exclude by default
}

# Only files whose extension matches one of these will be included.
INCLUDED_EXTENSIONS = {
    ".py",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".sh",
    ".txt",
    ".cfg",
    ".ini",
    ".env.example",
    ".gitignore",
    ".pre-commit-config.yaml",
}

# File basenames to always exclude regardless of extension.
EXCLUDED_FILENAMES = {
    "notebooklm_source.txt",
    ".DS_Store",
    "Thumbs.db",
    "package-lock.json",
}

FILE_HEADER_TEMPLATE = "\n\n{'=' * 70}\n======= FILE: {rel_path} =======\n{'=' * 70}\n\n"

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------


def should_exclude_path(path: Path, root: Path) -> bool:
    """Return True if *path* should be skipped during the crawl."""
    # Check every component of the path (not just the stem) so that
    # `my_project/.venv/bin/python` is caught even though `.venv` is not
    # the direct parent.
    parts = path.relative_to(root).parts
    for part in parts:
        # Exact directory name match
        if part in EXCLUDED_DIRS:
            return True
        # Egg-info directories (e.g. `intelligent_scene_analysis_system.egg-info`)
        if part.endswith(".egg-info"):
            return True

    # Filename-level exclusions
    if path.name in EXCLUDED_FILENAMES:
        return True

    return False


def collect_files(root: Path) -> list[Path]:
    """Walk the repository tree and return an ordered list of files to export."""
    collected: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        current_dir = Path(dirpath)

        # Prune excluded directories in-place so os.walk doesn't descend.
        # We sort for deterministic output.
        dirnames[:] = sorted(
            d for d in dirnames
            if not should_exclude_path(current_dir / d, root)
        )

        for filename in sorted(filenames):
            file_path = current_dir / filename

            if should_exclude_path(file_path, root):
                continue

            # Extension check — include files with no extension only if they
            # are explicitly listed (e.g. `.gitignore` has name `.gitignore`
            # with suffix '' on some systems, but Path.name == '.gitignore').
            suffix = file_path.suffix.lower()
            name = file_path.name.lower()

            included = (
                suffix in INCLUDED_EXTENSIONS
                or name in {".gitignore", ".pre-commit-config.yaml"}
            )

            if included:
                collected.append(file_path)

    return collected


def format_header(rel_path: str) -> str:
    """Return a visually distinct section header for a given relative path."""
    separator = "=" * 70
    return f"\n\n{separator}\n======= FILE: {rel_path} =======\n{separator}\n\n"


def export(root: Path, output_path: Path, dry_run: bool = False) -> None:
    """Crawl *root* and write all source files to *output_path*."""
    files = collect_files(root)

    if dry_run:
        print(f"[dry-run] Would export {len(files)} files:\n")
        for f in files:
            print(f"  {f.relative_to(root)}")
        return

    total_lines = 0
    total_bytes = 0

    with output_path.open("w", encoding="utf-8", errors="replace") as out:
        # Write a preamble so the LLM understands the document structure.
        out.write(
            "NOTEBOOKLM SOURCE EXPORT\n"
            "========================\n"
            f"Repository root : {root}\n"
            f"Total files     : {len(files)}\n"
            f"Excluded dirs   : {', '.join(sorted(EXCLUDED_DIRS))}\n"
            f"Included exts   : {', '.join(sorted(INCLUDED_EXTENSIONS))}\n"
            "\nEach section begins with a header in the form:\n"
            "======= FILE: <relative/path/to/file> =======\n\n"
            "=" * 70 + "\n"
        )

        for file_path in files:
            rel = str(file_path.relative_to(root))
            out.write(format_header(rel))

            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except PermissionError as exc:
                content = f"[SKIPPED — permission denied: {exc}]\n"

            out.write(content)

            lines = content.count("\n") + 1
            total_lines += lines
            total_bytes += len(content.encode("utf-8", errors="replace"))

    print(f"✅  Export complete!")
    print(f"    Output     : {output_path}")
    print(f"    Files      : {len(files)}")
    print(f"    Lines      : {total_lines:,}")
    print(f"    Size       : {total_bytes / 1024:.1f} KB")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export entire repository source to a single text file for NotebookLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root directory. Defaults to the parent of this script's parent.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path. Defaults to <root>/notebooklm_source.txt.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the list of files that would be included without writing output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve repository root: default to the directory two levels above this
    # script (i.e. repo_root/scripts/export_for_notebooklm.py → repo_root).
    if args.root is not None:
        repo_root = args.root.resolve()
    else:
        repo_root = Path(__file__).resolve().parent.parent

    output_path = args.output.resolve() if args.output else repo_root / "notebooklm_source.txt"

    print(f"🔍  Crawling repository: {repo_root}")
    if args.dry_run:
        print("    Mode: dry-run (no file will be written)\n")

    export(repo_root, output_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
