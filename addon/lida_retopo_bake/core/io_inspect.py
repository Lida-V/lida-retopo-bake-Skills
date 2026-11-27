# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""Source model import (non-destructive) and semantic part classification."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile

import bpy
from mathutils import Vector

from . import CATEGORIES, SOURCE_COLLECTION, make_report


def _get_or_create_collection(name: str):
    """Get existing collection or create and link it to the active scene."""
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _move_objects_to_collection(objects: list, target_col) -> None:
    """Link imported objects exclusively to ``target_col``."""
    for obj in objects:
        for existing in list(obj.users_collection):
            if existing != target_col:
                existing.objects.unlink(obj)
        if obj.name not in target_col.objects:
            target_col.objects.link(obj)


def _pack_external_images() -> tuple[int, list[str]]:
    """Pack all file-backed images into the .blend data-block so temp dirs can be deleted."""
    packed = 0
    warnings: list[str] = []
    for img in bpy.data.images:
        if img.source != "FILE":
            continue
        if img.packed_file is not None:
            packed += 1
            continue
        abspath = bpy.path.abspath(img.filepath)
        if abspath and os.path.isfile(abspath):
            try:
                img.pack()
                packed += 1
            except Exception as exc:
                warnings.append(f"Failed to pack image '{img.name}': {exc}")
        else:
            warnings.append(f"Missing image file for '{img.name}': {img.filepath}")
    return packed, warnings


def _find_model_in_extracted_dir(root_dir: str) -> str:
    """Find the primary 3D model file inside an extracted zip directory."""
    priority = (".fbx", ".glb", ".gltf", ".obj", ".blend")
    candidates: dict[str, list[str]] = {ext: [] for ext in priority}
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext in candidates:
                candidates[ext].append(os.path.join(dirpath, fname))
    for ext in priority:
        if candidates[ext]:
            return candidates[ext][0]
    raise ValueError(f"No supported 3D model (.fbx/.glb/.gltf/.obj/.blend) found in archive: {root_dir}")


def _import_single_file(filepath: str) -> list:
    """Import a single non-zip model file and return newly added objects."""
    ext = os.path.splitext(filepath)[1].lower()
    before_names = {obj.name for obj in bpy.data.objects}

    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=filepath)
        else:
            bpy.ops.import_scene.obj(filepath=filepath)
    elif ext == ".blend":
        with bpy.data.libraries.load(filepath, link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        scene_col = bpy.context.scene.collection
        for obj in data_to.objects:
            if obj is not None and obj.name not in scene_col.objects:
                scene_col.objects.link(obj)
    else:
        raise ValueError(f"Unsupported model extension '{ext}': {filepath}")

    return [obj for obj in bpy.data.objects if obj.name not in before_names]


def import_source_model(
    filepath: str,
    collection_name: str = SOURCE_COLLECTION,
) -> tuple[list, dict]:
    """Import a source high-poly model (.zip/.fbx/.blend/.glb/.gltf/.obj) non-destructively."""
    abs_path = os.path.abspath(filepath)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Source model not found: {abs_path}")

    ext = os.path.splitext(abs_path)[1].lower()
    warnings: list[str] = []
    tmp_dir: str | None = None
    imported_model_rel = os.path.basename(abs_path)

    try:
        if ext == ".zip":
            tmp_dir = tempfile.mkdtemp(prefix="lida_retopo_zip_")
            with zipfile.ZipFile(abs_path, "r") as zf:
                zf.extractall(tmp_dir)
            model_file = _find_model_in_extracted_dir(tmp_dir)
            imported_model_rel = os.path.relpath(model_file, tmp_dir)
            new_objects = _import_single_file(model_file)
        else:
            new_objects = _import_single_file(abs_path)

        packed_count, pack_warnings = _pack_external_images()
        warnings.extend(pack_warnings)
    finally:
        if tmp_dir is not None and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    target_col = _get_or_create_collection(collection_name)
    _move_objects_to_collection(new_objects, target_col)

    mesh_objects = sorted(
        [obj for obj in new_objects if obj.type == "MESH"],
        key=lambda o: o.name,
    )
    if not mesh_objects:
        warnings.append("No mesh objects were imported from the source file.")

    status = "warning" if warnings else "ok"
    report = make_report(
        "lida_retopo_bake.import.v1",
        status=status,
        warnings=warnings,
        source_path=abs_path,
        imported_entry=imported_model_rel,
        collection=target_col.name,
        mesh_count=len(mesh_objects),
        mesh_names=[o.name for o in mesh_objects],
        packed_images=packed_count,
    )
    return mesh_objects, report


def _world_bbox(obj) -> tuple[Vector, Vector]:
    """Compute axis-aligned world-space bounding box (min, max) for a mesh object."""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    mx = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    return mn, mx


def _bbox_overlap_fraction(
    inner_mn: Vector,
    inner_mx: Vector,
    outer_mn: Vector,
    outer_mx: Vector,
) -> float:
    """Return fraction of ``inner`` BBox volume contained inside ``outer`` BBox."""
    dx = max(0.0, min(inner_mx.x, outer_mx.x) - max(inner_mn.x, outer_mn.x))
    dy = max(0.0, min(inner_mx.y, outer_mx.y) - max(inner_mn.y, outer_mn.y))
    dz = max(0.0, min(inner_mx.z, outer_mx.z) - max(inner_mn.z, outer_mn.z))
    inner_vol = (
        max(inner_mx.x - inner_mn.x, 1e-9)
        * max(inner_mx.y - inner_mn.y, 1e-9)
        * max(inner_mx.z - inner_mn.z, 1e-9)
    )
    return (dx * dy * dz) / inner_vol


def _name_hint_category(name: str) -> str | None:
    """Return explicit category hint from object name when unambiguous."""
    low = name.lower()
    if "debris" in low:
        return "debris"
    if any(tok in low for tok in ("face", "head_skin", "eye", "mouth")):
        return "face"
    if any(tok in low for tok in ("hair", "bang", "twintail", "ponytail")):
        return "hair"
    if any(tok in low for tok in ("shoe", "boot", "sock", "heel", "sole")):
        return "shoes_socks"
    if any(tok in low for tok in ("cloth", "dress", "skirt", "shirt", "coat", "sleeve", "collar")):
        return "clothes"
    if any(tok in low for tok in ("skin", "neck", "leg", "arm", "hand", "body")):
        return "body_skin"
    if any(tok in low for tok in ("ribbon", "bow", "clip", "earring", "choker", "hat", "acc")):
        return "accessories"
    return None


def classify_parts(
    mesh_objects: list,
    override_map: dict | None = None,
    debris_max_verts: int = 12,
) -> dict:
    """Classify mesh parts into semantic categories and merge front-face sub-patches."""
    overrides = override_map or {}
    mesh_objs = [o for o in mesh_objects if o is not None and o.type == "MESH"]
    if not mesh_objs:
        groups = {cat: [] for cat in CATEGORIES}
        return make_report(
            "lida_retopo_bake.classify.v1",
            status="warning",
            warnings=["No mesh objects provided for classification."],
            parts=[],
            groups=groups,
        )

    infos: list[dict] = []
    global_z_min = float("inf")
    global_z_max = float("-inf")

    for obj in mesh_objs:
        mn, mx = _world_bbox(obj)
        global_z_min = min(global_z_min, mn.z)
        global_z_max = max(global_z_max, mx.z)
        polys = obj.data.polygons
        tri_c = sum(1 for p in polys if len(p.vertices) == 3)
        quad_c = sum(1 for p in polys if len(p.vertices) == 4)
        ngon_c = len(polys) - tri_c - quad_c
        center = 0.5 * (mn + mx)
        size = mx - mn
        infos.append(
            {
                "obj": obj,
                "name": obj.name,
                "verts": len(obj.data.vertices),
                "faces": len(polys),
                "tri_count": tri_c,
                "quad_count": quad_c,
                "ngon_count": ngon_c,
                "mn": mn,
                "mx": mx,
                "center": center,
                "size": size,
                "category": None,
                "reasons": [],
            }
        )

    char_height = max(global_z_max - global_z_min, 1e-4)
    warnings: list[str] = []

    # Pass 1: overrides, debris, and explicit name hints
    for info in infos:
        name = info["name"]
        if name in overrides and overrides[name] in CATEGORIES:
            info["category"] = overrides[name]
            info["reasons"].append("override")
            continue
        if info["verts"] <= debris_max_verts:
            info["category"] = "debris"
            info["reasons"].append(f"verts<={debris_max_verts}")
            warnings.append(f"Debris detected: '{name}' ({info['verts']} verts).")
            continue
        hint = _name_hint_category(name)
        if hint is not None:
            info["category"] = hint
            info["reasons"].append("name_hint")

    # Pass 2: identify primary face mesh geometrically if not already assigned
    face_candidates = [i for i in infos if i["category"] == "face"]
    if not face_candidates:
        best_score = float("-inf")
        best_info = None
        for info in infos:
            if info["category"] is not None:
                continue
            c = info["center"]
            z_norm = (c.z - global_z_min) / char_height
            x_abs = abs(c.x) / char_height
            mn, mx = info["mn"], info["mx"]
            z_span = (mx.z - mn.z) / char_height
            y_depth = (mx.y - mn.y) / char_height
            # Face sits in upper head (0.76..0.94), centered in X, front-facing (-Y),
            # and does not reach the very crown of the head (mx.z ~ 1.0) or deep back hair.
            if not (0.75 <= z_norm <= 0.94 and x_abs <= 0.05 and 0.08 <= z_span <= 0.24):
                continue
            top_norm = (mx.z - global_z_min) / char_height
            score = (
                -mn.y / char_height * 2.0
                - x_abs * 3.0
                - max(0.0, top_norm - 0.95) * 8.0
                - max(0.0, y_depth - 0.14) * 4.0
                + min(info["verts"], 1000) / 1000.0 * 0.5
            )
            if score > best_score:
                best_score = score
                best_info = info
        if best_info is not None:
            best_info["category"] = "face"
            best_info["reasons"].append("geometric_primary_face")
            face_candidates = [best_info]

    # Pass 3: merge separated sub-patches inside the primary face front BBox (e.g. eye patch)
    if face_candidates:
        primary_face = max(face_candidates, key=lambda i: i["verts"])
        f_mn = primary_face["mn"]
        f_mx = primary_face["mx"]
        f_size = primary_face["size"]
        front_mn = Vector(
            (
                f_mn.x + 0.05 * f_size.x,
                f_mn.y - 0.01 * char_height,
                f_mn.z + 0.08 * f_size.z,
            )
        )
        front_mx = Vector(
            (
                f_mx.x - 0.05 * f_size.x,
                f_mn.y + 0.65 * f_size.y,
                f_mx.z - 0.04 * f_size.z,
            )
        )
        for info in infos:
            if info["name"] in overrides or info["category"] in ("debris", "face"):
                continue
            if info["verts"] >= primary_face["verts"]:
                continue
            frac = _bbox_overlap_fraction(info["mn"], info["mx"], front_mn, front_mx)
            if frac >= 0.85:
                info["category"] = "face"
                info["reasons"].append(f"face_front_bbox_merge({frac:.2f})")

    # Pass 4: geometric heuristics for remaining unassigned parts
    for info in infos:
        if info["category"] is not None:
            continue
        mn, mx = info["mn"], info["mx"]
        c = info["center"]
        z_norm = (c.z - global_z_min) / char_height
        z_bot = (mn.z - global_z_min) / char_height
        z_top = (mx.z - global_z_min) / char_height
        x_abs = abs(c.x) / char_height
        y_span = (mx.y - mn.y) / char_height
        z_span = (mx.z - mn.z) / char_height

        # Shoes and socks near bottom
        if z_top <= 0.23 or (z_bot <= 0.05 and z_norm <= 0.16):
            info["category"] = "shoes_socks"
            info["reasons"].append("low_z_footwear")
        # T-pose lateral sleeves (must precede hair so outstretched coat sleeves aren't tagged hair)
        elif x_abs >= 0.14 and 0.62 <= z_norm <= 0.80 and z_top <= 0.84 and info["verts"] >= 200:
            info["category"] = "clothes"
            info["reasons"].append("tpose_sleeve_region")
        # Coat hood / collar / upper garment below head crown
        elif z_top <= 0.83 and 0.62 <= z_norm <= 0.78 and info["verts"] >= 250 and y_span >= 0.10:
            info["category"] = "clothes"
            info["reasons"].append("upper_garment_collar")
        # Side-head fluffy earmuffs / hair ribbons (bounded to side of head, not full crown or tails)
        elif z_bot >= 0.83 and z_top <= 0.95 and x_abs >= 0.055 and info["verts"] <= 600:
            info["category"] = "accessories"
            info["reasons"].append("side_head_accessory")
        # Top/back head hair and side twin tails
        elif z_top >= 0.94 or (z_norm >= 0.72 and (y_span > 0.10 or c.y > 0.01 * char_height)):
            if info["verts"] >= 150 or z_top >= 0.94:
                info["category"] = "hair"
                info["reasons"].append("head_hair_region")
            else:
                info["category"] = "accessories"
                info["reasons"].append("head_small_accessory")
        # Neck & hands & lower legs
        elif (
            (0.74 <= z_norm <= 0.81 and x_abs <= 0.04 and info["verts"] <= 200)
            or (0.65 <= z_norm <= 0.78 and x_abs >= 0.25)
            or (0.18 <= z_bot <= 0.22 and 0.60 <= z_top <= 0.70 and z_span >= 0.35)
        ):
            info["category"] = "body_skin"
            info["reasons"].append("exposed_limb_or_neck")
        # Small head/cheek/ear ornaments
        elif z_norm >= 0.78 and info["verts"] < 150:
            info["category"] = "accessories"
            info["reasons"].append("small_head_detail")
        # Torso / skirt / sleeves
        elif info["verts"] >= 250 or (0.35 <= z_norm <= 0.78 and x_abs <= 0.24):
            info["category"] = "clothes"
            info["reasons"].append("garment_region")
        else:
            info["category"] = "accessories"
            info["reasons"].append("small_unclassified_detail")

    groups: dict[str, list[str]] = {cat: [] for cat in CATEGORIES}
    parts_out: list[dict] = []
    for info in sorted(infos, key=lambda d: d["name"]):
        cat = info["category"]
        groups[cat].append(info["name"])
        parts_out.append(
            {
                "name": info["name"],
                "category": cat,
                "verts": info["verts"],
                "faces": info["faces"],
                "tri_count": info["tri_count"],
                "quad_count": info["quad_count"],
                "ngon_count": info["ngon_count"],
                "bbox_min": [round(float(v), 5) for v in info["mn"]],
                "bbox_max": [round(float(v), 5) for v in info["mx"]],
                "center": [round(float(v), 5) for v in info["center"]],
                "reasons": info["reasons"],
            }
        )

    if not groups["face"]:
        warnings.append("No 'face' part was detected automatically.")

    status = "warning" if warnings else "ok"
    return make_report(
        "lida_retopo_bake.classify.v1",
        status=status,
        warnings=warnings,
        parts=parts_out,
        groups=groups,
        character_height=round(float(char_height), 5),
        z_range=[round(float(global_z_min), 5), round(float(global_z_max), 5)],
    )


def inspect_scene(mesh_objects: list, override_map: dict | None = None) -> dict:
    """Inspect imported mesh objects, topology composition, materials, and part classification."""
    mesh_objs = [o for o in mesh_objects if o is not None and o.type == "MESH"]
    classify = classify_parts(mesh_objs, override_map=override_map)

    total_verts = 0
    total_faces = 0
    total_tris = 0
    total_quads = 0
    total_ngons = 0
    missing_uv = []
    missing_mat = []

    for obj in mesh_objs:
        me = obj.data
        total_verts += len(me.vertices)
        total_faces += len(me.polygons)
        for p in me.polygons:
            n = len(p.vertices)
            if n == 3:
                total_tris += 1
            elif n == 4:
                total_quads += 1
            else:
                total_ngons += 1
        if not me.uv_layers:
            missing_uv.append(obj.name)
        if not me.materials or all(m is None for m in me.materials):
            missing_mat.append(obj.name)

    warnings = list(classify.get("warnings", []))
    if missing_uv:
        warnings.append(f"Meshes without UV layers: {len(missing_uv)}")
    if missing_mat:
        warnings.append(f"Meshes without materials: {len(missing_mat)}")

    packed_images = sum(1 for img in bpy.data.images if img.packed_file is not None)

    status = "warning" if warnings else "ok"
    return make_report(
        "lida_retopo_bake.inspect.v1",
        status=status,
        warnings=warnings,
        mesh_count=len(mesh_objs),
        total_verts=total_verts,
        total_faces=total_faces,
        tri_count=total_tris,
        quad_count=total_quads,
        ngon_count=total_ngons,
        tri_ratio=round(total_tris / max(total_faces, 1), 4),
        quad_ratio=round(total_quads / max(total_faces, 1), 4),
        packed_images=packed_images,
        missing_uv_meshes=missing_uv,
        missing_material_meshes=missing_mat,
        character_height=classify.get("character_height", 0.0),
        z_range=classify.get("z_range", [0.0, 0.0]),
        groups=classify["groups"],
        parts=classify["parts"],
    )


__all__ = [
    "import_source_model",
    "classify_parts",
    "inspect_scene",
]
