# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Package ``addon/lida_retopo_bake`` into ``dist/lida_retopo_bake-1.0.0.zip`` and verify its layout."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
import zipfile


ADDON_PACKAGE_NAME = "lida_retopo_bake"
DEFAULT_VERSION = "1.0.0"
EXCLUDED_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
EXCLUDED_FILE_SUFFIXES = {".pyc", ".pyo", ".pyd"}
EXCLUDED_FILE_NAMES = {".DS_Store", "Thumbs.db"}
REQUIRED_RELATIVE_FILES = (
    f"{ADDON_PACKAGE_NAME}/__init__.py",
    f"{ADDON_PACKAGE_NAME}/ui_panel.py",
    f"{ADDON_PACKAGE_NAME}/cli.py",
    f"{ADDON_PACKAGE_NAME}/core/__init__.py",
    f"{ADDON_PACKAGE_NAME}/core/math_utils.py",
    f"{ADDON_PACKAGE_NAME}/core/io_inspect.py",
    f"{ADDON_PACKAGE_NAME}/core/face_template.py",
    f"{ADDON_PACKAGE_NAME}/core/hand_template.py",
    f"{ADDON_PACKAGE_NAME}/core/joint_topology.py",
    f"{ADDON_PACKAGE_NAME}/core/mouth_topology.py",
    f"{ADDON_PACKAGE_NAME}/core/retopo.py",
    f"{ADDON_PACKAGE_NAME}/core/shrinkwrap.py",
    f"{ADDON_PACKAGE_NAME}/core/uv_layout.py",
    f"{ADDON_PACKAGE_NAME}/core/bake.py",
    f"{ADDON_PACKAGE_NAME}/core/audit.py",
    f"{ADDON_PACKAGE_NAME}/core/render_preview.py",
)


def _should_exclude(rel_path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in rel_path.parts):
        return True
    if rel_path.name in EXCLUDED_FILE_NAMES:
        return True
    if rel_path.suffix.lower() in EXCLUDED_FILE_SUFFIXES:
        return True
    return False


def build_addon_zip(
    source_dir: Path,
    output_zip: Path,
    verify_required: bool = True,
) -> dict:
    """Create the distributable Blender addon ZIP and validate its contents."""
    source_dir = source_dir.expanduser().resolve()
    output_zip = output_zip.expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Addon source directory not found: {source_dir}")
    if not (source_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Addon __init__.py not found in: {source_dir}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)

    collected: list[tuple[Path, str]] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        if _should_exclude(rel):
            continue
        if path.suffix.lower() == ".py":
            source_text = path.read_text(encoding="utf-8")
            ast.parse(source_text, filename=str(path))
        arcname = f"{ADDON_PACKAGE_NAME}/{rel.as_posix()}"
        collected.append((path, arcname))

    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in collected:
            zf.write(file_path, arcname=arcname)

    verification = verify_addon_zip(output_zip, verify_required=verify_required)
    return {
        "status": "ok",
        "source_dir": str(source_dir),
        "output_zip": str(output_zip),
        "file_count": len(collected),
        "size_bytes": output_zip.stat().st_size,
        "verification": verification,
    }


def verify_addon_zip(zip_path: Path, verify_required: bool = True) -> dict:
    """Verify ZIP integrity, exclusion of __pycache__, and expected addon layout."""
    zip_path = zip_path.expanduser().resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupted ZIP member: {bad_member}")
        names = zf.namelist()
        if not names:
            raise ValueError("Addon ZIP is empty")

        bad_entries = [
            name
            for name in names
            if "__pycache__" in name.split("/")
            or name.endswith((".pyc", ".pyo", ".pyd"))
            or not name.startswith(f"{ADDON_PACKAGE_NAME}/")
        ]
        if bad_entries:
            raise ValueError(f"Unexpected entries in ZIP: {bad_entries}")

        if verify_required:
            missing = [req for req in REQUIRED_RELATIVE_FILES if req not in names]
            if missing:
                raise ValueError(f"Missing required addon files in ZIP: {missing}")

        for name in names:
            if name.endswith(".py"):
                code = zf.read(name).decode("utf-8")
                ast.parse(code, filename=name)

    return {
        "crc_ok": True,
        "entries": names,
        "missing_required": [],
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build and verify Lida Retopo & Bake addon ZIP.")
    parser.add_argument(
        "--source",
        type=Path,
        default=repo_root / "addon" / ADDON_PACKAGE_NAME,
        help="Path to addon/lida_retopo_bake source directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "dist" / f"{ADDON_PACKAGE_NAME}-{DEFAULT_VERSION}.zip",
        help="Destination ZIP path",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip checking for core submodules that may not exist yet",
    )
    args = parser.parse_args(argv)

    try:
        result = build_addon_zip(
            source_dir=args.source,
            output_zip=args.output,
            verify_required=not args.allow_partial,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {"status": "error", "error_type": type(exc).__name__, "message": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
