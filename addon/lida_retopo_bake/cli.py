# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Headless Blender CLI for Lida Retopo & Bake.

Run inside Blender background mode:
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
    --python addon/lida_retopo_bake/cli.py -- <subcommand> [options]

Exit codes:
  0: completed cleanly without audit warnings
  1: input, safety guard, I/O, or execution error
  2: audit warning/error findings or invalid CLI arguments
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
from typing import Any


# Ensure `addon/` is importable even when executed via `--python addon/lida_retopo_bake/cli.py`
_PACKAGE_DIR = Path(__file__).resolve().parent
_ADDON_ROOT = _PACKAGE_DIR.parent
if str(_ADDON_ROOT) not in sys.path:
    sys.path.insert(0, str(_ADDON_ROOT))


CLI_REPORT_SCHEMA = "lida.retopo-bake.cli.v1"
STATE_PROP_KEY = "lida_retopo_bake_state"


def _safe_console() -> None:
    """Escape characters unsupported by the active console instead of failing."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass


def _bpy():
    try:
        import bpy
    except ImportError as exc:
        raise RuntimeError(
            "This subcommand requires Blender Python (--background --python ...)."
        ) from exc
    return bpy


def _core():
    from lida_retopo_bake import core

    return core


def _stable_json(value: Any) -> Any:
    """Convert non-finite floats and Path objects into deterministic JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return {"nonfinite": "NaN"}
        return {"nonfinite": "+Infinity" if value > 0 else "-Infinity"}
    if isinstance(value, dict):
        return {str(k): _stable_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stable_json(item) for item in value]
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_stable_json(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _validate_input_file(raw_path: Path) -> Path:
    resolved = raw_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input file does not exist: {resolved}")
    return resolved


def _validate_output_file(
    raw_path: Path | None,
    input_path: Path | None,
    force: bool,
    label: str,
) -> Path | None:
    if raw_path is None:
        return None
    resolved = raw_path.expanduser().resolve()
    if input_path is not None and resolved == input_path:
        raise ValueError(f"{label} must differ from input file: {resolved}")
    if resolved.exists():
        if resolved.is_dir():
            raise ValueError(f"{label} points to an existing directory: {resolved}")
        if not force:
            raise FileExistsError(
                f"Existing {label} refused without --force: {resolved}"
            )
    return resolved


def _validate_output_dir(
    raw_path: Path | None,
    input_path: Path | None,
    force: bool,
    label: str = "output-dir",
) -> Path | None:
    if raw_path is None:
        return None
    resolved = raw_path.expanduser().resolve()
    if input_path is not None and resolved == input_path:
        raise ValueError(f"{label} must differ from input file: {resolved}")
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"{label} exists and is not a directory: {resolved}")
        if not force:
            raise FileExistsError(
                f"Existing {label} directory refused without --force: {resolved}"
            )
    return resolved


def _extract_flag_value(argv: list[str], flag: str) -> str | None:
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


class _CLIParser(argparse.ArgumentParser):
    """ArgumentParser raising a dedicated error so CLI always emits structured JSON."""

    def error(self, message: str) -> None:
        raise _ArgumentParseError(message)


class _ArgumentParseError(Exception):
    """Raised when CLI arguments fail argparse validation."""


def _build_parser() -> _CLIParser:
    parser = _CLIParser(
        prog="lida_retopo_bake.cli",
        description="Headless CLI for Lida Retopo & Bake (Blender 4.2+/5.3).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_io(sub, require_output_blend: bool = False):
        sub.add_argument("--input", required=True, type=Path, help="Input .zip/.fbx/.blend/.glb/.obj")
        sub.add_argument(
            "--output-blend",
            required=require_output_blend,
            type=Path,
            default=None,
            help="Destination .blend path",
        )
        sub.add_argument("--report", type=Path, default=None, help="Output JSON report path")
        sub.add_argument("--force", action="store_true", help="Allow overwriting existing outputs")

    # 1. inspect
    p_inspect = subparsers.add_parser("inspect", help="Import/inspect source model and classify parts")
    add_common_io(p_inspect)
    p_inspect.add_argument("--debris-max-verts", type=int, default=12)
    p_inspect.add_argument("--overrides", type=Path, default=None, help="JSON file mapping object->category")

    # 2. face-retopo
    p_face = subparsers.add_parser("face-retopo", help="Build parametric quad anime face and fit to target")
    add_common_io(p_face)
    p_face.add_argument("--mouth-segments", type=int, default=10)
    p_face.add_argument("--mouth-rings", type=int, default=3)
    p_face.add_argument("--eye-rings", type=int, default=3)
    p_face.add_argument("--no-eyeballs", action="store_true")
    p_face.add_argument("--mouth-offset", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    p_face.add_argument("--mouth-width-scale", type=float, default=1.0)
    p_face.add_argument("--shrinkwrap-iterations", type=int, default=2)
    p_face.add_argument("--no-shapekeys", action="store_true")

    # 3. mouth-build
    p_mouth = subparsers.add_parser("mouth-build", help="Build 2-stage mouth cavity, tongue, and test shape keys")
    add_common_io(p_mouth)
    p_mouth.add_argument("--object", default=None, help="Explicit face object name")
    p_mouth.add_argument("--fold-depth", type=float, default=0.004)
    p_mouth.add_argument("--cavity-depth", type=float, default=0.020)
    p_mouth.add_argument("--no-tongue", action="store_true")
    p_mouth.add_argument("--mouth-offset", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    p_mouth.add_argument("--mouth-width-scale", type=float, default=1.0)
    p_mouth.add_argument("--no-shapekeys", action="store_true")

    # 4. retopo
    p_retopo = subparsers.add_parser("retopo", help="Retopo character (face + non-face groups)")
    add_common_io(p_retopo)
    p_retopo.add_argument(
        "--non-face-mode",
        choices=("STRUCTURED_HYBRID", "CLEAN_QUAD", "VOXEL_QUADRIFLOW"),
        default="STRUCTURED_HYBRID",
    )
    p_retopo.add_argument(
        "--joint-style",
        choices=("DIAMOND_FAN", "HORIZONTAL_BAND"),
        default="DIAMOND_FAN",
    )
    p_retopo.add_argument("--debris-max-verts", type=int, default=12)

    # 5. shrinkwrap
    p_sw = subparsers.add_parser("shrinkwrap", help="Apply controlled shrinkwrap with protect groups")
    add_common_io(p_sw)
    p_sw.add_argument("--max-distance", type=float, default=0.025)
    p_sw.add_argument("--smooth-iterations", type=int, default=2)
    p_sw.add_argument("--spike-threshold", type=float, default=0.012)
    p_sw.add_argument("--protect-group", default="sw_protect")

    # 6. uv
    p_uv = subparsers.add_parser("uv", help="Mark seams, unwrap, and pack clean UV atlas")
    add_common_io(p_uv)
    p_uv.add_argument(
        "--atlas-mode",
        choices=("BY_PART_ATLAS", "TWO_ATLAS", "SINGLE_ATLAS"),
        default="BY_PART_ATLAS",
    )
    p_uv.add_argument("--face-texel-boost", type=float, default=2.0)
    p_uv.add_argument("--margin", type=float, default=0.015)
    p_uv.add_argument("--texture-size", type=int, choices=(1024, 2048, 4096), default=2048)
    p_uv.add_argument("--angle-limit", type=float, default=65.0)
    p_uv.add_argument("--checker", choices=("on", "off", "keep"), default="keep")

    # 7. bake
    p_bake = subparsers.add_parser("bake", help="Bake group maps (BaseColor/Normal/AO) via Cycles")
    add_common_io(p_bake)
    p_bake.add_argument("--output-dir", required=True, type=Path, help="Output directory for baked textures")
    p_bake.add_argument(
        "--atlas-mode",
        choices=("BY_PART_ATLAS", "TWO_ATLAS", "SINGLE_ATLAS"),
        default="BY_PART_ATLAS",
    )
    p_bake.add_argument(
        "--maps",
        nargs="+",
        choices=("BASE_COLOR", "NORMAL", "AO"),
        default=["BASE_COLOR", "NORMAL", "AO"],
    )
    p_bake.add_argument("--resolution", type=int, choices=(1024, 2048, 4096), default=2048)
    p_bake.add_argument("--margin-px", type=int, default=16)
    p_bake.add_argument("--cage-extrusion", type=float, default=0.015)
    p_bake.add_argument("--max-ray-distance", type=float, default=0.04)

    # 8. audit
    p_audit = subparsers.add_parser("audit", help="Run mechanical geometry/UV/mouth/joint/hand/boot audit")
    p_audit.add_argument("--input", required=True, type=Path, help="Input .blend file")
    p_audit.add_argument("--objects", nargs="+", default=None, help="Explicit mesh object names")
    p_audit.add_argument("--report", type=Path, default=None, help="Output audit JSON report")
    p_audit.add_argument("--force", action="store_true", help="Allow overwriting existing report")

    # 9. preview
    p_prev = subparsers.add_parser("preview", help="Render verification preview suite (up to 15 images)")
    p_prev.add_argument("--input", required=True, type=Path, help="Input .blend file")
    p_prev.add_argument("--output-dir", required=True, type=Path, help="Preview output directory")
    p_prev.add_argument("--resolution", type=int, default=768)
    p_prev.add_argument("--report", type=Path, default=None, help="Output preview JSON report")
    p_prev.add_argument("--force", action="store_true", help="Allow overwriting existing outputs")

    # 10. pipeline
    p_pipe = subparsers.add_parser(
        "pipeline",
        help="Run full pipeline: import->classify->retopo->shrinkwrap->uv->bake->mouth_shapekeys->audit->preview->save",
    )
    p_pipe.add_argument("--input", required=True, type=Path, help="Input .zip/.fbx/.blend/.glb/.obj")
    p_pipe.add_argument("--output-dir", required=True, type=Path, help="Output directory")
    p_pipe.add_argument("--output-blend", type=Path, default=None, help="Optional explicit .blend output path")
    p_pipe.add_argument("--report", type=Path, default=None, help="Output pipeline JSON report")
    p_pipe.add_argument("--resolution", type=int, choices=(1024, 2048, 4096), default=2048)
    p_pipe.add_argument("--preview-resolution", type=int, default=768)
    p_pipe.add_argument(
        "--atlas-mode",
        choices=("BY_PART_ATLAS", "TWO_ATLAS", "SINGLE_ATLAS"),
        default="BY_PART_ATLAS",
    )
    p_pipe.add_argument(
        "--non-face-mode",
        choices=("STRUCTURED_HYBRID", "CLEAN_QUAD", "VOXEL_QUADRIFLOW"),
        default="STRUCTURED_HYBRID",
    )
    p_pipe.add_argument(
        "--joint-style",
        choices=("DIAMOND_FAN", "HORIZONTAL_BAND"),
        default="DIAMOND_FAN",
    )
    p_pipe.add_argument("--face-texel-boost", type=float, default=2.0)
    p_pipe.add_argument("--uv-margin", type=float, default=0.015)
    p_pipe.add_argument("--bake-margin-px", type=int, default=16)
    p_pipe.add_argument("--cage-extrusion", type=float, default=0.015)
    p_pipe.add_argument("--max-ray-distance", type=float, default=0.04)
    p_pipe.add_argument("--max-distance", type=float, default=0.025)
    p_pipe.add_argument("--smooth-iterations", type=int, default=2)
    p_pipe.add_argument("--spike-threshold", type=float, default=0.012)
    p_pipe.add_argument("--mouth-segments", type=int, default=10)
    p_pipe.add_argument("--mouth-rings", type=int, default=3)
    p_pipe.add_argument("--eye-rings", type=int, default=3)
    p_pipe.add_argument("--no-eyeballs", action="store_true")
    p_pipe.add_argument(
        "--maps",
        nargs="+",
        choices=("BASE_COLOR", "NORMAL", "AO"),
        default=["BASE_COLOR", "NORMAL", "AO"],
    )
    p_pipe.add_argument("--debris-max-verts", type=int, default=12)
    p_pipe.add_argument("--force", action="store_true", help="Allow overwriting existing outputs")

    return parser


def _load_scene_state(bpy) -> dict[str, Any]:
    raw = bpy.context.scene.get(STATE_PROP_KEY, "")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _save_scene_state(bpy, state: dict[str, Any]) -> None:
    bpy.context.scene[STATE_PROP_KEY] = json.dumps(_stable_json(state), ensure_ascii=False)


def _collection_meshes(bpy, coll_name: str) -> list:
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        return []
    return [obj for obj in coll.objects if obj.type == "MESH"]


def _get_or_create_collection(bpy, coll_name: str):
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def _resolve_source_objects(bpy) -> list:
    core_mod = _core()
    src = _collection_meshes(bpy, core_mod.SOURCE_COLLECTION)
    if src:
        return src
    retopo_names = {obj.name for obj in _collection_meshes(bpy, core_mod.RETOPO_COLLECTION)}
    return [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH" and obj.name not in retopo_names
    ]


def _resolve_retopo_objects(bpy) -> list:
    core_mod = _core()
    retopo = _collection_meshes(bpy, core_mod.RETOPO_COLLECTION)
    if retopo:
        return retopo
    return [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH" and obj.name.startswith("Retopo_")
    ]


def _open_or_import(bpy, input_path: Path) -> tuple[list, dict[str, Any]]:
    core_mod = _core()
    from lida_retopo_bake.core import io_inspect

    if input_path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(input_path), load_ui=False, use_scripts=False)
        sources = _resolve_source_objects(bpy)
        return sources, {"status": "ok", "mode": "open_blend", "source_count": len(sources)}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sources, import_report = io_inspect.import_source_model(
        str(input_path), collection_name=core_mod.SOURCE_COLLECTION
    )
    return sources, import_report


def _adjust_landmarks(
    landmarks: dict[str, Any],
    offset: list[float] | tuple[float, float, float],
    width_scale: float,
) -> dict[str, Any]:
    adjusted = json.loads(json.dumps(_stable_json(landmarks)))
    ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
    scale = float(width_scale)
    for key in ("mouth_center", "mouth_pos", "upper_lip_center", "lower_lip_center"):
        val = adjusted.get(key)
        if isinstance(val, list) and len(val) == 3:
            adjusted[key] = [val[0] + ox, val[1] + oy, val[2] + oz]
    center = adjusted.get("mouth_center")
    cx = center[0] if isinstance(center, list) and len(center) == 3 else 0.0
    for key in ("mouth_corner_l", "mouth_corner_r"):
        val = adjusted.get(key)
        if isinstance(val, list) and len(val) == 3:
            adjusted[key] = [cx + (val[0] - cx) * scale + ox, val[1] + oy, val[2] + oz]
    for key in ("mouth_half_width", "mouth_width"):
        if isinstance(adjusted.get(key), (int, float)):
            adjusted[key] = float(adjusted[key]) * scale
    return adjusted


def _save_blend_if_requested(bpy, output_blend: Path | None) -> str | None:
    if output_blend is None:
        return None
    output_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_blend))
    return str(output_blend)


def _resolve_group_map_and_pairs(bpy, state: dict[str, Any], source_objs: list) -> tuple[dict[str, Any], dict[str, list[str]]]:
    core_mod = _core()
    from lida_retopo_bake.core import io_inspect

    retopo_objs = _resolve_retopo_objects(bpy)
    by_name = {obj.name: obj for obj in retopo_objs}

    group_map: dict[str, Any] = {}
    stored_groups = state.get("retopo_groups", {})
    if isinstance(stored_groups, dict):
        for cat, name in stored_groups.items():
            if name in by_name:
                group_map[cat] = by_name[name]

    if not group_map:
        for obj in retopo_objs:
            cat_prop = obj.get("lida_category")
            if isinstance(cat_prop, str) and cat_prop:
                group_map[cat_prop] = obj
                continue
            lname = obj.name.lower()
            cat = next((c for c in core_mod.CATEGORIES if c in lname), None)
            if cat is None:
                cat = "face" if "face" in lname else obj.name
            group_map[cat] = obj

    pair_map = state.get("pair_map")
    if isinstance(pair_map, dict) and pair_map:
        resolved_pairs = {str(k): list(v) for k, v in pair_map.items()}
    else:
        part_plan = state.get("part_plan") or io_inspect.classify_parts(source_objs)
        groups = part_plan.get("groups", {}) if isinstance(part_plan, dict) else {}
        resolved_pairs = {}
        for cat, low_obj in group_map.items():
            names = groups.get(cat, [])
            if names:
                resolved_pairs[low_obj.name] = list(names)

    return group_map, resolved_pairs


def _find_face_object(bpy, explicit_name: str | None = None):
    if explicit_name:
        obj = bpy.data.objects.get(explicit_name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Face mesh object not found: {explicit_name}")
        return obj
    for obj in _resolve_retopo_objects(bpy):
        if obj.name == "Retopo_Face" or "face" in obj.name.lower():
            return obj
    raise ValueError("No face retopo object found in scene")


def _highest_status(*reports: dict[str, Any] | None) -> str:
    order = {"ok": 0, "warning": 1, "error": 2}
    best = "ok"
    for rep in reports:
        if not isinstance(rep, dict):
            continue
        st = str(rep.get("status", "ok")).lower()
        if order.get(st, 0) > order[best]:
            best = st
    return best


def _call_with_supported_kwargs(fn, *args, **kwargs):
    """Call ``fn`` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _ensure_joint_topology_in_audit(audit_report: dict[str, Any], target_objs: list, source_objs: list) -> dict[str, Any]:
    """Guarantee that ``audit_report`` includes a ``joint_topology`` audit entry."""
    if "joint_topology" in audit_report and isinstance(audit_report["joint_topology"], dict):
        return audit_report
    try:
        from lida_retopo_bake.core import joint_topology

        jt_report = joint_topology.audit_joint_topology(
            target_objs, source_objects=source_objs or None
        )
        audit_report["joint_topology"] = jt_report
        if jt_report.get("status") in ("warning", "error") and audit_report.get("status") == "ok":
            audit_report["status"] = jt_report["status"]
        for w in jt_report.get("warnings", []):
            if w not in audit_report.get("warnings", []):
                audit_report.setdefault("warnings", []).append(w)
    except ImportError:
        pass
    return audit_report


def _run_inspect(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    from lida_retopo_bake.core import face_template, io_inspect

    override_map = None
    if args.overrides is not None:
        ov_path = _validate_input_file(args.overrides)
        override_map = json.loads(ov_path.read_text(encoding="utf-8"))

    sources, import_report = _open_or_import(bpy, input_path)
    part_plan = io_inspect.classify_parts(
        sources, override_map=override_map, debris_max_verts=args.debris_max_verts
    )
    inspect_report = io_inspect.inspect_scene(sources, override_map=override_map)
    face_names = set(part_plan.get("groups", {}).get("face", []))
    face_objs = [obj for obj in sources if obj.name in face_names]
    landmarks = face_template.estimate_face_landmarks(face_objs) if face_objs else {}

    state = _load_scene_state(bpy)
    state.update({"part_plan": part_plan, "landmarks": landmarks})
    _save_scene_state(bpy, state)
    saved_blend = _save_blend_if_requested(bpy, output_blend)

    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "inspect",
        "status": _highest_status(import_report, part_plan, inspect_report),
        "import": import_report,
        "classify": part_plan,
        "inspect": inspect_report,
        "landmarks": landmarks,
        "output_blend": saved_blend,
    }
    return report, 0


def _run_face_retopo(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    core_mod = _core()
    from lida_retopo_bake.core import face_template, io_inspect, mouth_topology

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    part_plan = state.get("part_plan") or io_inspect.classify_parts(sources)
    face_names = set(part_plan.get("groups", {}).get("face", []))
    face_sources = [obj for obj in sources if obj.name in face_names] or sources

    landmarks = state.get("landmarks") or face_template.estimate_face_landmarks(face_sources)
    landmarks = _adjust_landmarks(landmarks, args.mouth_offset, args.mouth_width_scale)

    retopo_coll = _get_or_create_collection(bpy, core_mod.RETOPO_COLLECTION)
    face_obj, build_report = _call_with_supported_kwargs(
        face_template.build_parametric_anime_face,
        landmarks,
        name="Retopo_Face",
        collection=retopo_coll,
        mouth_segments=args.mouth_segments,
        mouth_rings=args.mouth_rings,
        eye_rings=args.eye_rings,
        add_eyeballs=not args.no_eyeballs,
    )
    fit_report = face_template.fit_face_template_to_target(
        face_obj, face_sources, landmarks, shrinkwrap_iterations=args.shrinkwrap_iterations
    )
    sk_report = None
    eye_sk_report = None
    if not args.no_shapekeys:
        sk_report = mouth_topology.create_mouth_test_shapekeys(face_obj, landmarks)
        if hasattr(mouth_topology, "create_eye_test_shapekeys"):
            eye_sk_report = mouth_topology.create_eye_test_shapekeys(face_obj, landmarks)
    val_report = mouth_topology.validate_mouth_topology(face_obj)

    retopo_groups = dict(state.get("retopo_groups", {}))
    retopo_groups["face"] = face_obj.name
    pair_map = dict(state.get("pair_map", {}))
    pair_map[face_obj.name] = [obj.name for obj in face_sources]
    state.update(
        {
            "part_plan": part_plan,
            "landmarks": landmarks,
            "retopo_groups": retopo_groups,
            "pair_map": pair_map,
        }
    )
    _save_scene_state(bpy, state)
    saved_blend = _save_blend_if_requested(bpy, output_blend)

    status = _highest_status(
        import_report, build_report, fit_report, sk_report, eye_sk_report, val_report
    )
    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "face-retopo",
        "status": status,
        "face_object": face_obj.name,
        "build": build_report,
        "fit": fit_report,
        "shapekeys": sk_report,
        "eye_shapekeys": eye_sk_report,
        "validate_mouth": val_report,
        "output_blend": saved_blend,
    }
    return report, 0


def _run_mouth_build(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    from lida_retopo_bake.core import face_template, mouth_topology

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    face_obj = _find_face_object(bpy, args.object)
    landmarks = state.get("landmarks") or face_template.estimate_face_landmarks(sources or [face_obj])
    landmarks = _adjust_landmarks(landmarks, args.mouth_offset, args.mouth_width_scale)

    cavity_report = mouth_topology.build_mouth_cavity_on_edges(
        face_obj,
        fold_depth=args.fold_depth,
        cavity_depth=args.cavity_depth,
        add_tongue=not args.no_tongue,
    )
    sk_report = None
    if not args.no_shapekeys:
        sk_report = mouth_topology.create_mouth_test_shapekeys(face_obj, landmarks)
    val_report = mouth_topology.validate_mouth_topology(face_obj)

    state["landmarks"] = landmarks
    _save_scene_state(bpy, state)
    saved_blend = _save_blend_if_requested(bpy, output_blend)

    status = _highest_status(import_report, cavity_report, sk_report, val_report)
    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "mouth-build",
        "status": status,
        "face_object": face_obj.name,
        "mouth_cavity": cavity_report,
        "shapekeys": sk_report,
        "validate_mouth": val_report,
        "output_blend": saved_blend,
    }
    return report, 0


def _run_retopo(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    core_mod = _core()
    from lida_retopo_bake.core import face_template, io_inspect, retopo

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    part_plan = state.get("part_plan") or io_inspect.classify_parts(
        sources, debris_max_verts=args.debris_max_verts
    )
    face_names = set(part_plan.get("groups", {}).get("face", []))
    face_objs = [obj for obj in sources if obj.name in face_names]
    landmarks = state.get("landmarks") or (
        face_template.estimate_face_landmarks(face_objs) if face_objs else None
    )

    retopo_map, retopo_report = _call_with_supported_kwargs(
        retopo.retopo_character,
        sources,
        part_plan=part_plan,
        landmarks=landmarks,
        non_face_mode=args.non_face_mode,
        collection_name=core_mod.RETOPO_COLLECTION,
        joint_style=getattr(args, "joint_style", "DIAMOND_FAN"),
    )
    state.update(
        {
            "part_plan": part_plan,
            "landmarks": landmarks or {},
            "retopo_groups": {cat: obj.name for cat, obj in retopo_map.items()},
            "pair_map": retopo_report.get("pair_map", {}),
        }
    )
    _save_scene_state(bpy, state)
    src_col = bpy.data.collections.get(core_mod.SOURCE_COLLECTION)
    if src_col is not None:
        src_col.hide_viewport = True
        src_col.hide_render = True
    for o in sources:
        if o is not None:
            o.hide_viewport = True
            o.hide_render = True
    saved_blend = _save_blend_if_requested(bpy, output_blend)

    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "retopo",
        "status": _highest_status(import_report, retopo_report),
        "retopo": retopo_report,
        "output_blend": saved_blend,
    }
    return report, 0


def _run_shrinkwrap(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    core_mod = _core()
    from lida_retopo_bake.core import shrinkwrap

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    group_map, pair_map = _resolve_group_map_and_pairs(bpy, state, sources)
    by_src = {obj.name: obj for obj in sources}

    sw_reports = {}
    err_reports = {}
    for low_obj in group_map.values():
        target_names = pair_map.get(low_obj.name, [])
        targets = [by_src[n] for n in target_names if n in by_src] or sources
        sw_reports[low_obj.name] = shrinkwrap.apply_controlled_shrinkwrap(
            low_obj,
            targets,
            protect_group=args.protect_group,
            rim_group=core_mod.VG_SW_MOUTH_RIM,
            max_distance=args.max_distance,
            smooth_iterations=args.smooth_iterations,
            spike_threshold=args.spike_threshold,
        )
        err_reports[low_obj.name] = shrinkwrap.measure_surface_error(
            low_obj, targets, ignore_group=args.protect_group
        )

    saved_blend = _save_blend_if_requested(bpy, output_blend)
    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "shrinkwrap",
        "status": _highest_status(import_report, *sw_reports.values(), *err_reports.values()),
        "shrinkwrap": sw_reports,
        "surface_error": err_reports,
        "output_blend": saved_blend,
    }
    return report, 0


def _run_uv(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    from lida_retopo_bake.core import uv_layout

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    group_map, _ = _resolve_group_map_and_pairs(bpy, state, sources)
    if not group_map:
        raise ValueError("No retopo meshes found for UV layout")

    seam_reports = {}
    for cat, obj in group_map.items():
        seam_reports[obj.name] = uv_layout.mark_clean_seams(
            obj, category=cat, angle_limit_deg=args.angle_limit
        )
    pack_report = uv_layout.unwrap_and_pack_atlas(
        group_map,
        atlas_mode=args.atlas_mode,
        face_texel_boost=args.face_texel_boost,
        margin=args.margin,
        texture_size=args.texture_size,
    )
    uv_audit = uv_layout.audit_uv_quality(list(group_map.values()))
    checker_report = None
    if args.checker in ("on", "off"):
        checker_report = uv_layout.toggle_uv_checker(
            list(group_map.values()), enable=(args.checker == "on")
        )

    saved_blend = _save_blend_if_requested(bpy, output_blend)
    status = _highest_status(import_report, pack_report, uv_audit, checker_report)
    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "uv",
        "status": status,
        "seams": seam_reports,
        "pack": pack_report,
        "uv_audit": uv_audit,
        "checker": checker_report,
        "output_blend": saved_blend,
    }
    return report, 0


def _run_bake(args, input_path: Path, output_blend: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    from lida_retopo_bake.core import bake

    out_dir = _validate_output_dir(args.output_dir, input_path, args.force, label="output-dir")
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    group_map, pair_map = _resolve_group_map_and_pairs(bpy, state, sources)
    low_objs = list(group_map.values())
    if not sources or not low_objs:
        raise ValueError("Both source and retopo meshes are required for baking")

    bake_report = bake.bake_group_maps(
        sources,
        low_objs,
        pair_map=pair_map,
        output_dir=str(out_dir),
        atlas_mode=args.atlas_mode,
        maps=tuple(args.maps),
        resolution=args.resolution,
        margin_px=args.margin_px,
        cage_extrusion=args.cage_extrusion,
        max_ray_distance=args.max_ray_distance,
    )
    saved_blend = _save_blend_if_requested(bpy, output_blend)
    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "bake",
        "status": _highest_status(import_report, bake_report),
        "bake": bake_report,
        "output_dir": str(out_dir),
        "output_blend": saved_blend,
    }
    return report, 0


def _run_audit(args, input_path: Path) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    from lida_retopo_bake.core import audit

    sources, _ = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)

    if args.objects:
        targets = []
        for name in args.objects:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH":
                raise ValueError(f"Target mesh object not found: {name}")
            targets.append(obj)
    else:
        targets = _resolve_retopo_objects(bpy) or sources

    _, pair_map = _resolve_group_map_and_pairs(bpy, state, sources)
    by_src = {obj.name: obj for obj in sources}
    high_poly_map = {
        low_name: [by_src[n] for n in src_names if n in by_src]
        for low_name, src_names in pair_map.items()
    }
    audit_report = audit.audit_meshes(targets, high_poly_map=high_poly_map or None)
    audit_report = _ensure_joint_topology_in_audit(audit_report, targets, sources)
    status = str(audit_report.get("status", "ok")).lower()
    exit_code = 2 if status in ("warning", "error") else 0
    return {
        "schema": CLI_REPORT_SCHEMA,
        "command": "audit",
        "status": status,
        "audit": audit_report,
    }, exit_code


def _run_preview(args, input_path: Path) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    from lida_retopo_bake.core import render_preview

    out_dir = _validate_output_dir(args.output_dir, input_path, args.force, label="output-dir")
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)

    sources, import_report = _open_or_import(bpy, input_path)
    state = _load_scene_state(bpy)
    retopo_objs = _resolve_retopo_objects(bpy)
    if not retopo_objs:
        raise ValueError("No retopo meshes found in scene for preview rendering")

    preview_report = render_preview.render_verification_suite(
        sources,
        retopo_objs,
        str(out_dir),
        landmarks=state.get("landmarks"),
        resolution=args.resolution,
    )
    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "preview",
        "status": _highest_status(import_report, preview_report),
        "preview": preview_report,
        "output_dir": str(out_dir),
    }
    return report, 0


def _run_pipeline(args, input_path: Path, report_path: Path | None) -> tuple[dict[str, Any], int]:
    bpy = _bpy()
    core_mod = _core()
    from lida_retopo_bake.core import (
        audit,
        bake,
        face_template,
        io_inspect,
        mouth_topology,
        render_preview,
        retopo,
        shrinkwrap,
        uv_layout,
    )

    out_dir = _validate_output_dir(args.output_dir, input_path, args.force, label="output-dir")
    assert out_dir is not None

    blend_target = (
        args.output_blend
        if args.output_blend is not None
        else out_dir / "retopo_baked.blend"
    )
    output_blend = _validate_output_file(blend_target, input_path, args.force, label="output-blend")
    assert output_blend is not None
    if report_path is not None and report_path == output_blend:
        raise ValueError("report path must differ from output-blend")

    out_dir.mkdir(parents=True, exist_ok=True)
    textures_dir = out_dir / "textures"
    preview_dir = out_dir / "preview"
    textures_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    # 1. Import
    sources, import_report = _open_or_import(bpy, input_path)
    # 2. Classify
    part_plan = io_inspect.classify_parts(sources, debris_max_verts=args.debris_max_verts)
    face_names = set(part_plan.get("groups", {}).get("face", []))
    face_objs = [obj for obj in sources if obj.name in face_names]
    landmarks = face_template.estimate_face_landmarks(face_objs) if face_objs else {}

    # 3. Retopo (face + mouth + non-face)
    retopo_map, retopo_report = _call_with_supported_kwargs(
        retopo.retopo_character,
        sources,
        part_plan=part_plan,
        landmarks=landmarks or None,
        non_face_mode=args.non_face_mode,
        collection_name=core_mod.RETOPO_COLLECTION,
        joint_style=getattr(args, "joint_style", "DIAMOND_FAN"),
    )
    pair_map = retopo_report.get("pair_map", {})
    by_src = {obj.name: obj for obj in sources}

    # 4. Shrinkwrap
    sw_reports = {}
    err_reports = {}
    for cat, low_obj in retopo_map.items():
        target_names = pair_map.get(low_obj.name) or part_plan.get("groups", {}).get(cat, [])
        targets = [by_src[n] for n in target_names if n in by_src] or sources
        sw_mode = "FRONT_Y" if cat == "face" else "NORMAL_HYBRID"
        sw_reports[low_obj.name] = _call_with_supported_kwargs(
            shrinkwrap.apply_controlled_shrinkwrap,
            low_obj,
            targets,
            protect_group=core_mod.VG_SW_PROTECT,
            rim_group=core_mod.VG_SW_MOUTH_RIM,
            max_distance=args.max_distance,
            smooth_iterations=args.smooth_iterations,
            spike_threshold=args.spike_threshold,
            mode=sw_mode,
        )
        err_reports[low_obj.name] = shrinkwrap.measure_surface_error(
            low_obj, targets, ignore_group=core_mod.VG_SW_PROTECT
        )

    # 5. UV
    seam_reports = {}
    for cat, obj in retopo_map.items():
        seam_reports[obj.name] = uv_layout.mark_clean_seams(obj, category=cat)
    pack_report = uv_layout.unwrap_and_pack_atlas(
        retopo_map,
        atlas_mode=args.atlas_mode,
        face_texel_boost=args.face_texel_boost,
        margin=args.uv_margin,
        texture_size=args.resolution,
    )

    # 6. Bake
    low_objs = list(retopo_map.values())
    bake_report = bake.bake_group_maps(
        sources,
        low_objs,
        pair_map=pair_map,
        output_dir=str(textures_dir),
        atlas_mode=args.atlas_mode,
        maps=tuple(args.maps),
        resolution=args.resolution,
        margin_px=args.bake_margin_px,
        cage_extrusion=args.cage_extrusion,
        max_ray_distance=args.max_ray_distance,
    )

    # 7. Mouth & eye shape keys on final shrinkwrapped/baked face
    face_obj = retopo_map.get("face")
    sk_report = None
    eye_sk_report = None
    mouth_val_report = None
    if face_obj is not None:
        sk_report = mouth_topology.create_mouth_test_shapekeys(face_obj, landmarks)
        if hasattr(mouth_topology, "create_eye_test_shapekeys"):
            eye_sk_report = mouth_topology.create_eye_test_shapekeys(face_obj, landmarks)
        mouth_val_report = mouth_topology.validate_mouth_topology(face_obj)

    # Save state into scene before saving .blend
    _save_scene_state(
        bpy,
        {
            "part_plan": part_plan,
            "landmarks": landmarks,
            "retopo_groups": {cat: obj.name for cat, obj in retopo_map.items()},
            "pair_map": pair_map,
        },
    )

    # 8. Audit (geometry + UV + mouth/eye + joint topology)
    high_poly_map = {
        low_name: [by_src[n] for n in src_names if n in by_src]
        for low_name, src_names in pair_map.items()
    }
    audit_report = audit.audit_meshes(low_objs, high_poly_map=high_poly_map or None)
    audit_report = _ensure_joint_topology_in_audit(audit_report, low_objs, sources)

    # 9. Preview render (up to 15 images: 01..11 + 05b..05e)
    preview_report = render_preview.render_verification_suite(
        sources,
        low_objs,
        str(preview_dir),
        landmarks=landmarks or None,
        resolution=args.preview_resolution,
    )

    # 10. Hide Source_HighPoly before saving .blend so retopo mesh is immediately visible
    src_col = bpy.data.collections.get(core_mod.SOURCE_COLLECTION)
    if src_col is not None:
        src_col.hide_viewport = True
        src_col.hide_render = True
    for o in sources:
        if o is not None:
            o.hide_viewport = True
            o.hide_render = True
    saved_blend = _save_blend_if_requested(bpy, blend_target if False else output_blend)

    audit_status = str(audit_report.get("status", "ok")).lower()
    overall_status = _highest_status(
        import_report,
        part_plan,
        retopo_report,
        pack_report,
        bake_report,
        sk_report,
        eye_sk_report,
        mouth_val_report,
        audit_report,
        preview_report,
    )
    exit_code = 2 if audit_status in ("warning", "error") else 0

    report = {
        "schema": CLI_REPORT_SCHEMA,
        "command": "pipeline",
        "status": overall_status,
        "output_dir": str(out_dir),
        "output_blend": saved_blend,
        "textures_dir": str(textures_dir),
        "preview_dir": str(preview_dir),
        "import": import_report,
        "classify": part_plan,
        "landmarks": landmarks,
        "retopo": retopo_report,
        "shrinkwrap": sw_reports,
        "surface_error": err_reports,
        "seams": seam_reports,
        "uv": pack_report,
        "bake": bake_report,
        "mouth_shapekeys": sk_report,
        "eye_shapekeys": eye_sk_report,
        "mouth_validation": mouth_val_report,
        "audit": audit_report,
        "preview": preview_report,
    }
    return report, exit_code


def main(argv: list[str] | None = None) -> int:
    _safe_console()
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]

    raw_report_flag = _extract_flag_value(argv, "--report")
    raw_input_flag = _extract_flag_value(argv, "--input")
    raw_force_flag = "--force" in argv

    parser = _build_parser()
    command_name = argv[0] if argv and not argv[0].startswith("-") else "unknown"
    report_path: Path | None = None
    input_path: Path | None = None

    try:
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:
            # --help / -h triggers SystemExit(0)
            return int(exc.code) if isinstance(exc.code, int) else 0

        command_name = args.command
        input_path = _validate_input_file(args.input)
        before_sha = _sha256_file(input_path)

        report_path = _validate_output_file(
            getattr(args, "report", None),
            input_path,
            bool(getattr(args, "force", False)),
            label="report",
        )
        output_blend = _validate_output_file(
            getattr(args, "output_blend", None),
            input_path,
            bool(getattr(args, "force", False)),
            label="output-blend",
        )
        if report_path is not None and output_blend is not None and report_path == output_blend:
            raise ValueError("report path must differ from output-blend")

        if args.command == "inspect":
            report, code = _run_inspect(args, input_path, output_blend)
        elif args.command == "face-retopo":
            report, code = _run_face_retopo(args, input_path, output_blend)
        elif args.command == "mouth-build":
            report, code = _run_mouth_build(args, input_path, output_blend)
        elif args.command == "retopo":
            report, code = _run_retopo(args, input_path, output_blend)
        elif args.command == "shrinkwrap":
            report, code = _run_shrinkwrap(args, input_path, output_blend)
        elif args.command == "uv":
            report, code = _run_uv(args, input_path, output_blend)
        elif args.command == "bake":
            report, code = _run_bake(args, input_path, output_blend)
        elif args.command == "audit":
            report, code = _run_audit(args, input_path)
        elif args.command == "preview":
            report, code = _run_preview(args, input_path)
        elif args.command == "pipeline":
            report, code = _run_pipeline(args, input_path, report_path)
        else:
            raise _ArgumentParseError(f"Unsupported command: {args.command}")

        after_sha = _sha256_file(input_path)
        if before_sha != after_sha:
            raise RuntimeError("Input file SHA256 changed unexpectedly during execution")

        report["input"] = {
            "path": str(input_path),
            "name": input_path.name,
            "sha256": before_sha,
            "unchanged": True,
        }
        if report_path is not None:
            _write_json(report_path, report)

        print(
            json.dumps(
                {
                    "schema": CLI_REPORT_SCHEMA,
                    "command": command_name,
                    "status": report.get("status", "ok"),
                    "report": str(report_path) if report_path else None,
                    "exit_code": code,
                },
                ensure_ascii=False,
            )
        )
        return code

    except _ArgumentParseError as exc:
        err_report = {
            "schema": CLI_REPORT_SCHEMA,
            "command": command_name,
            "status": "error",
            "error_type": "ArgumentError",
            "message": str(exc),
            "exit_code": 2,
        }
        if raw_report_flag:
            try:
                cand_input = (
                    Path(raw_input_flag).expanduser().resolve()
                    if raw_input_flag
                    else None
                )
                cand_report = _validate_output_file(
                    Path(raw_report_flag), cand_input, raw_force_flag, label="report"
                )
                if cand_report is not None:
                    _write_json(cand_report, err_report)
            except Exception:
                pass
        print(json.dumps(err_report, ensure_ascii=False), file=sys.stderr)
        return 2

    except Exception as exc:
        err_report = {
            "schema": CLI_REPORT_SCHEMA,
            "command": command_name,
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "exit_code": 1,
        }
        target_report = report_path
        if target_report is None and raw_report_flag:
            try:
                cand_input = (
                    input_path
                    if input_path is not None
                    else (
                        Path(raw_input_flag).expanduser().resolve()
                        if raw_input_flag
                        else None
                    )
                )
                target_report = _validate_output_file(
                    Path(raw_report_flag), cand_input, raw_force_flag, label="report"
                )
            except Exception:
                target_report = None
        if target_report is not None:
            try:
                _write_json(target_report, err_report)
            except OSError:
                pass
        print(json.dumps(err_report, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
