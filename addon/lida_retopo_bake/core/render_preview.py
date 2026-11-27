# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""EEVEE V3 verification preview suite: renders 01..11 diagnostic views (15 images total) including hands and feet."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import bpy
import numpy as np
from mathutils import Vector

from . import (
    MAT_FACE_SKIN,
    MAT_MOUTH_INTERIOR,
    MAT_MOUTH_TONGUE,
    UV_LAYER_NAME,
    make_report,
)
from . import __dict__ as _core_dict
from . import uv_layout


_MAT_EYE_SURFACE = _core_dict.get("MAT_EYE_SURFACE", "Eye_Surface")
_VG_HAND_PALM = _core_dict.get("VG_HAND_PALM", "hand_palm")
_VG_HAND_WRIST = _core_dict.get("VG_HAND_WRIST", "hand_wrist")

PREVIEW_FILENAMES = (
    "01_compare_full_front.png",
    "02_compare_face_closeup.png",
    "03_face_wireframe.png",
    "04_mouth_open_textured.png",
    "05_mouth_open_solid.png",
    "05b_eye_blink_wire.png",
    "05c_joints_wireframe.png",
    "05d_hands_wireframe.png",
    "05e_feet_wireframe.png",
    "06_uv_checker.png",
    "07_uv_layout_face.png",
    "08_uv_layout_body.png",
    "09_uv_layout_clothes.png",
    "10_uv_layout_hair.png",
    "11_uv_layout_shoes_acc.png",
)


def _ensure_node_tree(mat: bpy.types.Material):
    """Return mat.node_tree without triggering Blender 5.3 use_nodes deprecation."""
    tree = mat.node_tree
    if tree is None:
        mat.use_nodes = True
        tree = mat.node_tree
    return tree


def _get_category(obj: bpy.types.Object) -> str:
    cat = obj.get("lida_category")
    if isinstance(cat, str) and cat:
        return cat
    if any(s.material and s.material.name == MAT_FACE_SKIN for s in obj.material_slots):
        return "face"
    name_l = obj.name.lower()
    if "face" in name_l and "hair" not in name_l:
        return "face"
    for key in ("hair", "body_skin", "clothes", "shoes_socks", "accessories"):
        if key in name_l:
            return key
    if "body" in name_l:
        return "body_skin"
    if "shoe" in name_l or "sock" in name_l:
        return "shoes_socks"
    return "clothes"


def _is_face_obj(obj: bpy.types.Object) -> bool:
    return _get_category(obj) == "face"


def _world_bbox(objs: Iterable[bpy.types.Object]) -> tuple[Vector, Vector]:
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    found = False
    for obj in objs:
        if obj is None or obj.type != "MESH":
            continue
        mw = obj.matrix_world
        for corner in obj.bound_box:
            wc = mw @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
            found = True
    if not found:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0))
    return mins, maxs


def _aim_camera_at(
    cam_obj: bpy.types.Object,
    target: Vector,
    distance: float,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
) -> None:
    """Place camera looking at `target` from front (-Y) rotated by azimuth/elevation."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    dx = math.sin(az) * math.cos(el)
    dy = -math.cos(az) * math.cos(el)
    dz = math.sin(el)
    pos = target + Vector((dx, dy, dz)) * distance
    cam_obj.location = pos
    direction = (target - pos).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _aim_camera_from_offset(
    cam_obj: bpy.types.Object,
    target: Vector,
    offset_vec: Vector,
    track_up: str = "Y",
) -> None:
    """Place camera at `target + offset_vec` aimed directly at `target` (safe for top-down/bottom-up views)."""
    pos = target + offset_vec
    cam_obj.location = pos
    direction = (target - pos).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", track_up).to_euler()


def _find_right_hand_bounds(
    meshes: list[bpy.types.Object],
    ret_min: Vector,
    ret_span: Vector,
) -> tuple[Vector, Vector]:
    """Return (center, span) of the right hand (+X) via hand VGs or geometric fallback."""
    pts: list[Vector] = []
    vg_prefixes = (_VG_HAND_PALM, _VG_HAND_WRIST, "finger_")
    for obj in meshes:
        if obj is None or obj.type != "MESH" or not obj.vertex_groups:
            continue
        hand_vg_idxs = {vg.index for vg in obj.vertex_groups if vg.name.startswith(vg_prefixes)}
        if not hand_vg_idxs:
            continue
        mw = obj.matrix_world
        for v in obj.data.vertices:
            if any(g.group in hand_vg_idxs and g.weight > 0.1 for g in v.groups):
                wc = mw @ v.co
                if wc.x > 0.05:
                    pts.append(wc)

    if not pts:
        x_cut = float(ret_min.x) + 0.68 * max(float(ret_span.x), 0.4)
        z_lo = float(ret_min.z) + 0.55 * max(float(ret_span.z), 0.5)
        z_hi = float(ret_min.z) + 0.85 * max(float(ret_span.z), 0.5)
        for obj in meshes:
            if obj is None or obj.type != "MESH":
                continue
            mw = obj.matrix_world
            for v in obj.data.vertices:
                wc = mw @ v.co
                if wc.x >= x_cut and z_lo <= wc.z <= z_hi:
                    pts.append(wc)

    if not pts:
        h_total = max(float(ret_span.z), 0.5)
        cx = 0.5 * (float(ret_min.x) + float(ret_min.x + ret_span.x)) + 0.28 * h_total
        cy = 0.5 * (float(ret_min.y) + float(ret_min.y + ret_span.y))
        cz = float(ret_min.z) + 0.73 * h_total
        return Vector((cx, cy, cz)), Vector((0.18, 0.10, 0.06))

    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    c = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
    s = Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    return c, s


def _detect_knee_fraction_safe(
    meshes: list[bpy.types.Object],
    z0: float = 0.0,
    h_total: float = 1.0,
) -> float:
    """Resolve real-knee height fraction from lida_joint_rings metadata, falling back to 0.312."""
    import json as _json

    for o in meshes:
        if o is None or "lida_joint_rings" not in o:
            continue
        try:
            jmeta = _json.loads(o["lida_joint_rings"])
            if isinstance(jmeta, dict):
                jmeta = [jmeta]
            for jm in jmeta:
                if jm.get("axis") == "Z" and jm.get("joint_targets"):
                    jt = float(jm["joint_targets"][0])
                    frac = (jt - float(z0)) / max(float(h_total), 0.1)
                    if 0.20 <= frac <= 0.42:
                        return frac
        except Exception:
            pass
    return 0.312


def _frame_distance(span_w: float, span_h: float, lens_mm: float = 50.0, sensor_w: float = 36.0, pad: float = 1.25) -> float:
    fov_rad = 2.0 * math.atan(sensor_w / (2.0 * lens_mm))
    half_fov = max(fov_rad * 0.5, 0.1)
    max_span = max(span_w, span_h, 0.03)
    return (max_span * 0.5 * pad) / math.tan(half_fov)


def _create_preview_rig_and_lights(scene: bpy.types.Scene):
    """Create temporary camera, 3-point lights, and neutral world in a temp collection."""
    col = bpy.data.collections.new("__lida_preview_temp__")
    scene.collection.children.link(col)

    cam_data = bpy.data.cameras.new("__lida_preview_cam__")
    cam_data.lens = 50.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("__lida_preview_cam__", cam_data)
    col.objects.link(cam_obj)

    def _add_light(name: str, ltype: str, energy: float, loc: tuple[float, float, float], rot_target: Vector, size: float = 1.5):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        if hasattr(ld, "size"):
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = (rot_target - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        col.objects.link(lo)
        return lo

    center = Vector((0.0, 0.0, 0.6))
    key = _add_light("__lida_key_light__", "AREA", 40.0, (1.2, -1.8, 1.8), center, size=1.8)
    fill = _add_light("__lida_fill_light__", "AREA", 22.0, (-1.5, -1.6, 1.0), center, size=2.4)
    rim = _add_light("__lida_rim_light__", "AREA", 28.0, (0.0, 1.8, 1.5), center, size=1.5)

    world = bpy.data.worlds.new("__lida_preview_world__")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = (0.18, 0.19, 0.22, 1.0)
            bg.inputs["Strength"].default_value = 0.7

    return col, cam_obj, [key, fill, rim], world


def _create_solid_clay_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("__lida_preview_solid__")
    tree = _ensure_node_tree(mat)
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.68, 0.65, 0.63, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_wire_line_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("__lida_preview_wire__")
    tree = _ensure_node_tree(mat)
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.04, 0.08, 0.16, 1.0)
    emit.inputs["Strength"].default_value = 1.0
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_wireframe_dup(
    src_obj: bpy.types.Object,
    temp_col: bpy.types.Collection,
    solid_mat: bpy.types.Material,
    wire_mat: bpy.types.Material,
    thickness: float = 0.00045,
) -> bpy.types.Object:
    mesh_copy = src_obj.data.copy()
    dup = bpy.data.objects.new(f"__lida_wire_{src_obj.name}", mesh_copy)
    dup.matrix_world = src_obj.matrix_world.copy()
    temp_col.objects.link(dup)
    dup.data.materials.clear()
    dup.data.materials.append(solid_mat)
    dup.data.materials.append(wire_mat)
    for poly in dup.data.polygons:
        poly.material_index = 0
    wf_mod = dup.modifiers.new("PreviewWire", type="WIREFRAME")
    wf_mod.thickness = thickness
    wf_mod.use_replace = False
    wf_mod.use_even_offset = True
    wf_mod.material_offset = 1
    return dup


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[float, float, float, float]) -> None:
    h, w, _ = img.shape
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    steps = max(dx, dy, 1)
    xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    img[ys[valid], xs[valid]] = color


def _render_uv_layout_png(
    mesh_objects: list[bpy.types.Object],
    filepath: Path,
    resolution: int = 768,
) -> None:
    """Rasterize clean 2D UV layout PNG showing [0,1] grid, filled polygons, and UV edges."""
    res = int(resolution)
    buf = np.empty((res, res, 4), dtype=np.float32)
    buf[:, :] = (0.11, 0.12, 0.14, 1.0)

    for i in range(1, 8):
        pos = int(round(i * res / 8.0))
        if 0 <= pos < res:
            buf[pos, :, :] = (0.18, 0.19, 0.22, 1.0)
            buf[:, pos, :] = (0.18, 0.19, 0.22, 1.0)

    buf[0, :, :] = (0.45, 0.48, 0.55, 1.0)
    buf[res - 1, :, :] = (0.45, 0.48, 0.55, 1.0)
    buf[:, 0, :] = (0.45, 0.48, 0.55, 1.0)
    buf[:, res - 1, :] = (0.45, 0.48, 0.55, 1.0)

    palette = [
        (0.26, 0.52, 0.80, 1.0),
        (0.32, 0.68, 0.52, 1.0),
        (0.76, 0.54, 0.28, 1.0),
        (0.65, 0.40, 0.72, 1.0),
        (0.74, 0.36, 0.44, 1.0),
    ]

    for obj_idx, obj in enumerate(mesh_objects):
        if obj is None or obj.type != "MESH":
            continue
        mesh = obj.data
        uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
        if uv_layer is None or len(uv_layer.data) == 0:
            continue

        n_loops = len(uv_layer.data)
        uv_flat = np.empty(n_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv_flat)
        uvs = uv_flat.reshape(-1, 2)

        mesh.calc_loop_triangles()
        mat_names = [s.material.name if s.material else "" for s in obj.material_slots]
        base_col = palette[obj_idx % len(palette)]
        for tri in mesh.loop_triangles:
            poly = mesh.polygons[tri.polygon_index]
            mname = mat_names[poly.material_index] if poly.material_index < len(mat_names) else ""
            if mname == MAT_MOUTH_INTERIOR:
                fill_col = np.array((0.45, 0.16, 0.20, 1.0), dtype=np.float32)
            elif mname == MAT_MOUTH_TONGUE:
                fill_col = np.array((0.82, 0.42, 0.46, 1.0), dtype=np.float32)
            elif mname == _MAT_EYE_SURFACE:
                fill_col = np.array((0.36, 0.68, 0.88, 1.0), dtype=np.float32)
            else:
                fill_col = np.array(base_col, dtype=np.float32)

            p0, p1, p2 = uvs[tri.loops[0]] * res, uvs[tri.loops[1]] * res, uvs[tri.loops[2]] * res
            min_x = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
            max_x = min(res - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
            min_y = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
            max_y = min(res - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
            if min_x > max_x or min_y > max_y:
                continue
            xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            v0x, v0y = p1[0] - p0[0], p1[1] - p0[1]
            v1x, v1y = p2[0] - p0[0], p2[1] - p0[1]
            denom = v0x * v1y - v1x * v0y
            if abs(denom) < 1e-8:
                continue
            inv_d = 1.0 / denom
            u = ((gx - p0[0]) * v1y - v1x * (gy - p0[1])) * inv_d
            v = (v0x * (gy - p0[1]) - (gx - p0[0]) * v0y) * inv_d
            inside = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            patch = buf[min_y:max_y + 1, min_x:max_x + 1]
            patch[inside] = patch[inside] * 0.6 + fill_col * 0.4

        edge_col = (0.94, 0.96, 0.99, 1.0)
        for poly in mesh.polygons:
            s = poly.loop_start
            n = poly.loop_total
            for i in range(n):
                a = uvs[s + i] * (res - 1)
                b = uvs[s + (i + 1) % n] * (res - 1)
                _draw_line(buf, int(round(a[0])), int(round(a[1])), int(round(b[0])), int(round(b[1])), edge_col)

    tmp_img = bpy.data.images.new("__lida_uv_layout_tmp__", width=res, height=res, alpha=True, float_buffer=True)
    tmp_img.colorspace_settings.name = "sRGB"
    tmp_img.pixels.foreach_set(np.clip(buf, 0.0, 1.0).ravel())
    tmp_img.filepath_raw = str(filepath)
    tmp_img.file_format = "PNG"
    tmp_img.save()
    bpy.data.images.remove(tmp_img)


def _load_png_pixels(filepath: Path, width: int, height: int) -> np.ndarray:
    img = bpy.data.images.load(str(filepath), check_existing=False)
    try:
        arr = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        return arr.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(img)


def _save_pixels_png(rgba: np.ndarray, filepath: Path) -> None:
    h, w, _ = rgba.shape
    tmp = bpy.data.images.new("__lida_comp_tmp__", width=w, height=h, alpha=True, float_buffer=True)
    tmp.colorspace_settings.name = "sRGB"
    tmp.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).astype(np.float32).ravel())
    tmp.filepath_raw = str(filepath)
    tmp.file_format = "PNG"
    tmp.save()
    bpy.data.images.remove(tmp)


def _set_visibility(objs_to_show: set[str], all_scene_meshes: list[bpy.types.Object]) -> None:
    for o in all_scene_meshes:
        show = o.name in objs_to_show
        o.hide_render = not show
        o.hide_viewport = not show


def _render_to_file(scene: bpy.types.Scene, filepath: Path) -> None:
    scene.render.filepath = str(filepath)
    bpy.ops.render.render(write_still=True)


def render_verification_suite(
    source_objects: list,
    retopo_objects: list,
    output_dir: str,
    landmarks: dict | None = None,
    resolution: int = 768,
    atlas_mode: str = "BY_PART_ATLAS",
) -> dict:
    """Render V2 EEVEE & UV diagnostic images (01..11) into `output_dir` non-destructively."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_meshes = [o for o in source_objects if o is not None and getattr(o, "type", None) == "MESH"]
    ret_meshes = [o for o in retopo_objects if o is not None and getattr(o, "type", None) == "MESH"]
    if not ret_meshes:
        return make_report(
            "lida.retopo.preview.v1",
            status="error",
            warnings=["No retopo mesh objects supplied for render_verification_suite"],
        )

    scene = bpy.context.scene
    all_scene_meshes = [o for o in scene.objects if o.type == "MESH"]

    prev_engine = scene.render.engine
    prev_vt = scene.view_settings.view_transform
    prev_res_x = scene.render.resolution_x
    prev_res_y = scene.render.resolution_y
    prev_res_pct = scene.render.resolution_percentage
    prev_fmt = scene.render.image_settings.file_format
    prev_cam = scene.camera
    prev_world = scene.world
    prev_taa = scene.eevee.taa_render_samples if hasattr(scene.eevee, "taa_render_samples") else None

    prev_hide_r = {o.name: o.hide_render for o in all_scene_meshes}
    prev_hide_v = {o.name: o.hide_viewport for o in all_scene_meshes}
    prev_locs = {o.name: o.location.copy() for o in src_meshes + ret_meshes}

    face_ret = next((o for o in ret_meshes if _is_face_obj(o)), ret_meshes[0])
    non_face_ret = [o for o in ret_meshes if o != face_ret]
    face_src = [o for o in src_meshes if "face" in o.name.lower()] or src_meshes

    ret_min, ret_max = _world_bbox(ret_meshes)
    ret_center = (ret_min + ret_max) * 0.5
    ret_span = ret_max - ret_min

    src_min, src_max = _world_bbox(src_meshes) if src_meshes else (ret_min, ret_max)
    src_span = src_max - src_min
    char_width = max(ret_span.x, src_span.x, 0.25)

    if landmarks and "mouth_center" in landmarks:
        mouth_center = Vector(landmarks["mouth_center"])
        chin = Vector(landmarks.get("chin", (mouth_center.x, mouth_center.y, mouth_center.z - 0.03)))
        forehead = Vector(landmarks.get("forehead_top", (mouth_center.x, mouth_center.y, mouth_center.z + 0.11)))
        head_center = Vector((mouth_center.x, mouth_center.y, (chin.z + forehead.z) * 0.5))
        head_height = max(forehead.z - chin.z, 0.12)
        eye_center = Vector((
            mouth_center.x,
            float(landmarks.get("eye_l", mouth_center)[1]),
            float(landmarks.get("eye_l", (0, 0, head_center.z + 0.01))[2]),
        ))
    else:
        f_min, f_max = _world_bbox([face_ret])
        head_center = (f_min + f_max) * 0.5
        head_height = max(f_max.z - f_min.z, 0.14)
        mouth_center = Vector((head_center.x, f_min.y, f_min.z + head_height * 0.25))
        eye_center = Vector((head_center.x, f_min.y, f_min.z + head_height * 0.55))

    temp_col = None
    temp_world = None
    solid_mat = None
    wire_mat = None
    temp_dups: list[bpy.types.Object] = []
    temp_files: list[Path] = []
    saved_paths: dict[str, str] = {}
    warnings: list[str] = []

    try:
        scene.render.engine = "BLENDER_EEVEE"
        scene.view_settings.view_transform = "Standard"
        scene.render.resolution_x = int(resolution)
        scene.render.resolution_y = int(resolution)
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        if prev_taa is not None:
            scene.eevee.taa_render_samples = 16

        temp_col, cam_obj, _, temp_world = _create_preview_rig_and_lights(scene)
        scene.camera = cam_obj
        scene.world = temp_world

        # 01_compare_full_front.png
        offset_x = char_width * 0.68
        if src_meshes:
            for o in src_meshes:
                o.location.x = prev_locs[o.name].x - offset_x
            for o in ret_meshes:
                o.location.x = prev_locs[o.name].x + offset_x
            bpy.context.view_layer.update()
            show_names = {o.name for o in src_meshes + ret_meshes}
            full_center = Vector((ret_center.x, ret_center.y, ret_center.z))
            full_dist = _frame_distance(char_width * 2.4, max(ret_span.z, src_span.z), pad=1.22)
        else:
            show_names = {o.name for o in ret_meshes}
            full_center = ret_center
            full_dist = _frame_distance(char_width, ret_span.z, pad=1.22)

        _set_visibility(show_names, all_scene_meshes)
        _aim_camera_at(cam_obj, full_center, full_dist, azimuth_deg=0.0, elevation_deg=3.0)
        p01 = out_dir / "01_compare_full_front.png"
        _render_to_file(scene, p01)
        saved_paths["01_compare_full_front.png"] = str(p01)

        # 02_compare_face_closeup.png
        if src_meshes:
            face_offset = max(head_height * 0.68, 0.10)
            for o in src_meshes:
                o.location.x = prev_locs[o.name].x - face_offset
            for o in ret_meshes:
                o.location.x = prev_locs[o.name].x + face_offset
            bpy.context.view_layer.update()
            show_face = {o.name for o in face_src} | {face_ret.name}
            _set_visibility(show_face, all_scene_meshes)
            face_dist = _frame_distance(head_height * 2.3, head_height * 1.25, pad=1.25)
        else:
            _set_visibility({face_ret.name}, all_scene_meshes)
            face_dist = _frame_distance(head_height, head_height, pad=1.3)

        _aim_camera_at(cam_obj, head_center, face_dist, azimuth_deg=0.0, elevation_deg=2.0)
        p02 = out_dir / "02_compare_face_closeup.png"
        _render_to_file(scene, p02)
        saved_paths["02_compare_face_closeup.png"] = str(p02)

        # Restore original positions for single-character shots and flush depsgraph
        for o in src_meshes + ret_meshes:
            o.location = prev_locs[o.name].copy()
        bpy.context.view_layer.update()

        # 03_face_wireframe.png
        solid_mat = _create_solid_clay_material()
        wire_mat = _create_wire_line_material()
        wire_dup = _make_wireframe_dup(face_ret, temp_col, solid_mat, wire_mat, thickness=0.00045)
        temp_dups.append(wire_dup)

        _set_visibility({wire_dup.name}, all_scene_meshes + temp_dups)
        solo_face_dist = _frame_distance(head_height, head_height, pad=1.35)
        _aim_camera_at(cam_obj, head_center, solo_face_dist, azimuth_deg=12.0, elevation_deg=4.0)
        p03 = out_dir / "03_face_wireframe.png"
        _render_to_file(scene, p03)
        saved_paths["03_face_wireframe.png"] = str(p03)
        wire_dup.hide_render = True
        wire_dup.hide_viewport = True

        # 04_mouth_open_textured.png & 05_mouth_open_solid.png
        sk_blocks = face_ret.data.shape_keys.key_blocks if face_ret.data.shape_keys else None
        prev_key_vals: dict[str, float] = {}
        if sk_blocks is not None:
            for kb in sk_blocks:
                prev_key_vals[kb.name] = kb.value
            mouth_key = sk_blocks.get("mouth_open_aa") or next(
                (kb for kb in sk_blocks if "open" in kb.name.lower()), None
            )
            if mouth_key is not None:
                mouth_key.value = 1.0
            else:
                warnings.append("mouth_open_aa shape key not found; mouth_open previews rendered at rest pose")
        else:
            warnings.append("No shape keys on face mesh; mouth_open previews rendered at rest pose")

        try:
            _set_visibility({o.name for o in ret_meshes}, all_scene_meshes + temp_dups)
            mouth_dist = _frame_distance(head_height * 0.78, head_height * 0.78, pad=1.30)
            _aim_camera_at(cam_obj, mouth_center + Vector((0.0, 0.0, 0.015)), mouth_dist, azimuth_deg=16.0, elevation_deg=-4.0)
            p04 = out_dir / "04_mouth_open_textured.png"
            _render_to_file(scene, p04)
            saved_paths["04_mouth_open_textured.png"] = str(p04)

            orig_mats_map = {}
            for o in ret_meshes:
                orig_mats_map[o.name] = [s.material for s in o.material_slots]
                if len(o.material_slots) == 0:
                    o.data.materials.append(solid_mat)
                else:
                    for slot in o.material_slots:
                        slot.material = solid_mat
            try:
                p05 = out_dir / "05_mouth_open_solid.png"
                _render_to_file(scene, p05)
                saved_paths["05_mouth_open_solid.png"] = str(p05)
            finally:
                for o in ret_meshes:
                    orig = orig_mats_map.get(o.name, [])
                    if len(orig) == 0:
                        o.data.materials.clear()
                    else:
                        for idx, m in enumerate(orig):
                            if idx < len(o.material_slots):
                                o.material_slots[idx].material = m
        finally:
            if sk_blocks is not None:
                for k_name, k_val in prev_key_vals.items():
                    if k_name in sk_blocks:
                        sk_blocks[k_name].value = k_val

        # 05b_eye_blink_wire.png (Left: eye-loop closeup wireframe; Right: eye_blink textured + solid)
        half_w = max(256, int(resolution) // 2)
        half_h = max(256, int(resolution) // 2)
        scene.render.resolution_x = half_w
        scene.render.resolution_y = int(resolution)
        eye_dist = _frame_distance(head_height * 0.85, head_height * 0.85, pad=1.18)

        # Left half: rest eye-region wireframe
        wire_dup.hide_render = False
        wire_dup.hide_viewport = False
        _set_visibility({wire_dup.name}, all_scene_meshes + temp_dups)
        _aim_camera_at(cam_obj, eye_center, eye_dist, azimuth_deg=8.0, elevation_deg=2.0)
        p_eye_left = out_dir / "__tmp_eye_left.png"
        temp_files.append(p_eye_left)
        _render_to_file(scene, p_eye_left)
        wire_dup.hide_render = True
        wire_dup.hide_viewport = True

        # Right half top: eye_blink textured; bottom: eye_blink solid
        scene.render.resolution_x = half_w
        scene.render.resolution_y = half_h
        blink_key = sk_blocks.get("eye_blink") if sk_blocks is not None else None
        if blink_key is not None:
            for kb in sk_blocks:
                kb.value = 0.0
            blink_key.value = 1.0
        else:
            warnings.append("eye_blink shape key not found; 05b_eye_blink_wire rendered at rest pose")

        try:
            _set_visibility({face_ret.name}, all_scene_meshes + temp_dups)
            _aim_camera_at(cam_obj, eye_center, eye_dist, azimuth_deg=10.0, elevation_deg=2.0)
            p_eye_top = out_dir / "__tmp_eye_top.png"
            temp_files.append(p_eye_top)
            _render_to_file(scene, p_eye_top)

            orig_face_mats = [s.material for s in face_ret.material_slots]
            if len(face_ret.material_slots) == 0:
                face_ret.data.materials.append(solid_mat)
            else:
                for slot in face_ret.material_slots:
                    slot.material = solid_mat
            try:
                p_eye_bot = out_dir / "__tmp_eye_bot.png"
                temp_files.append(p_eye_bot)
                _render_to_file(scene, p_eye_bot)
            finally:
                if len(orig_face_mats) == 0:
                    face_ret.data.materials.clear()
                else:
                    for idx, m in enumerate(orig_face_mats):
                        if idx < len(face_ret.material_slots):
                            face_ret.material_slots[idx].material = m
        finally:
            if sk_blocks is not None:
                for k_name, k_val in prev_key_vals.items():
                    if k_name in sk_blocks:
                        sk_blocks[k_name].value = k_val

        res_int = int(resolution)
        comp_05b = np.zeros((res_int, res_int, 4), dtype=np.float32)
        comp_05b[:, :half_w] = _load_png_pixels(p_eye_left, half_w, res_int)
        comp_05b[half_h:, half_w : half_w * 2] = _load_png_pixels(p_eye_top, half_w, half_h)
        comp_05b[:half_h, half_w : half_w * 2] = _load_png_pixels(p_eye_bot, half_w, half_h)
        p05b = out_dir / "05b_eye_blink_wire.png"
        _save_pixels_png(comp_05b, p05b)
        saved_paths["05b_eye_blink_wire.png"] = str(p05b)

        # 05c_joints_wireframe.png (2x2 grid: torso/waist/neck/shoulder, arm elbow/shoulder, knee diamond, ankle/boot)
        joint_dups: list[bpy.types.Object] = []
        joint_dups_no_hair: list[bpy.types.Object] = []
        for o in non_face_ret:
            jdup = _make_wireframe_dup(o, temp_col, solid_mat, wire_mat, thickness=0.00035)
            temp_dups.append(jdup)
            joint_dups.append(jdup)
            if _get_category(o) != "hair":
                joint_dups_no_hair.append(jdup)
        if not joint_dups:
            joint_dups = [wire_dup]
            joint_dups_no_hair = [wire_dup]
            wire_dup.hide_render = False
            wire_dup.hide_viewport = False
        if not joint_dups_no_hair:
            joint_dups_no_hair = list(joint_dups)

        scene.render.resolution_x = half_w
        scene.render.resolution_y = half_h

        z0, h_total = float(ret_min.z), max(float(ret_span.z), 0.5)
        cx_body, cy_body = float(ret_center.x), float(ret_center.y)
        knee_frac = _detect_knee_fraction_safe(non_face_ret if non_face_ret else ret_meshes, z0=z0, h_total=h_total)
        joint_views = [
            # (target_vec, span, az, el, tile_row, tile_col, hide_hair)
            (Vector((cx_body, cy_body, z0 + 0.63 * h_total)), 0.34 * h_total, 16.0, 8.0, 1, 0, True),     # Top-left: Torso waist/hip/collar/shoulders (hair hidden)
            (Vector((cx_body + 0.21 * h_total, cy_body, z0 + 0.72 * h_total)), 0.22 * h_total, 152.0, 20.0, 1, 1, True),  # Top-right: Right arm shoulder(+Z) & elbow(+Y) diamonds
            (Vector((cx_body, cy_body, z0 + knee_frac * h_total)), 0.20 * h_total, 26.0, 3.0, 0, 0, False),  # Bottom-left: Knees front/side diamond
            (Vector((cx_body, cy_body, z0 + 0.088 * h_total)), 0.21 * h_total, 44.0, 10.0, 0, 1, False), # Bottom-right: Real-ankle & toe diamond + sock
        ]
        comp_05c = np.zeros((res_int, res_int, 4), dtype=np.float32)
        for idx_j, (j_tgt, j_span, j_az, j_el, tr, tc, hide_hair) in enumerate(joint_views):
            vis_list = joint_dups_no_hair if hide_hair else joint_dups
            _set_visibility({d.name for d in vis_list}, all_scene_meshes + temp_dups)
            j_dist = _frame_distance(j_span, j_span, pad=1.22)
            _aim_camera_at(cam_obj, j_tgt, j_dist, azimuth_deg=j_az, elevation_deg=j_el)
            pj = out_dir / f"__tmp_joint_{idx_j}.png"
            temp_files.append(pj)
            _render_to_file(scene, pj)
            comp_05c[tr * half_h : (tr + 1) * half_h, tc * half_w : (tc + 1) * half_w] = _load_png_pixels(pj, half_w, half_h)

        p05c = out_dir / "05c_joints_wireframe.png"
        _save_pixels_png(comp_05c, p05c)
        saved_paths["05c_joints_wireframe.png"] = str(p05c)
        _set_visibility({d.name for d in joint_dups}, all_scene_meshes + temp_dups)

        # 05d_hands_wireframe.png (2x2: R-hand back wire, R-hand palm wire, R-hand front/thickness wire, R-hand textured)
        hand_center, hand_span = _find_right_hand_bounds(non_face_ret if non_face_ret else ret_meshes, ret_min, ret_span)
        hand_frame_span = max(float(hand_span.x), float(hand_span.y) * 1.35, 0.14)
        d_hand = _frame_distance(hand_frame_span, hand_frame_span, pad=1.25)
        hand_tiles = [
            # (use_wire, offset_vec, tile_row, tile_col)
            (True, Vector((0.0, -0.08 * d_hand, d_hand)), 1, 0),                              # Top-left: R-hand back (+Z) wire
            (True, Vector((0.0, 0.08 * d_hand, -d_hand)), 1, 1),                              # Top-right: R-hand palm (-Z) wire
            (True, Vector((0.12 * d_hand, -d_hand, 0.22 * d_hand)), 0, 0),                    # Bottom-left: R-hand front/thickness wire
            (False, Vector((-0.10 * d_hand, -0.35 * d_hand, 0.93 * d_hand)), 0, 1),           # Bottom-right: R-hand textured closeup
        ]
        comp_05d = np.zeros((res_int, res_int, 4), dtype=np.float32)
        for idx_h, (use_wire, off_vec, tr, tc) in enumerate(hand_tiles):
            if use_wire:
                _set_visibility({d.name for d in joint_dups}, all_scene_meshes + temp_dups)
            else:
                _set_visibility({o.name for o in ret_meshes}, all_scene_meshes + temp_dups)
            _aim_camera_from_offset(cam_obj, hand_center, off_vec, track_up="Y")
            ph = out_dir / f"__tmp_hand_{idx_h}.png"
            temp_files.append(ph)
            _render_to_file(scene, ph)
            comp_05d[tr * half_h : (tr + 1) * half_h, tc * half_w : (tc + 1) * half_w] = _load_png_pixels(ph, half_w, half_h)

        p05d = out_dir / "05d_hands_wireframe.png"
        _save_pixels_png(comp_05d, p05d)
        saved_paths["05d_hands_wireframe.png"] = str(p05d)

        # 05e_feet_wireframe.png (2x2: legs->boots front, 3/4 oblique feet, real-knee 5-loop closeup, ankle/sock/boot closeup)
        _set_visibility({d.name for d in joint_dups}, all_scene_meshes + temp_dups)
        feet_views = [
            (Vector((cx_body, cy_body, z0 + 0.24 * h_total)), 0.50 * h_total, 4.0, 3.0, 1, 0),       # Top-left: legs->knees->socks->boots front
            (Vector((cx_body, cy_body, z0 + 0.14 * h_total)), 0.30 * h_total, 38.0, 16.0, 1, 1),    # Top-right: 3/4 oblique feet/lower-legs
            (Vector((cx_body, cy_body, z0 + knee_frac * h_total)), 0.16 * h_total, 18.0, 4.0, 0, 0),# Bottom-left: real-knee 5-loop closeup
            (Vector((cx_body, cy_body, z0 + 0.10 * h_total)), 0.24 * h_total, 28.0, 10.0, 0, 1),    # Bottom-right: ankle/sock/boot closeup
        ]
        comp_05e = np.zeros((res_int, res_int, 4), dtype=np.float32)
        for idx_f, (f_tgt, f_span, f_az, f_el, tr, tc) in enumerate(feet_views):
            f_dist = _frame_distance(f_span, f_span, pad=1.22)
            _aim_camera_at(cam_obj, f_tgt, f_dist, azimuth_deg=f_az, elevation_deg=f_el)
            pf = out_dir / f"__tmp_feet_{idx_f}.png"
            temp_files.append(pf)
            _render_to_file(scene, pf)
            comp_05e[tr * half_h : (tr + 1) * half_h, tc * half_w : (tc + 1) * half_w] = _load_png_pixels(pf, half_w, half_h)

        p05e = out_dir / "05e_feet_wireframe.png"
        _save_pixels_png(comp_05e, p05e)
        saved_paths["05e_feet_wireframe.png"] = str(p05e)

        for d in joint_dups:
            d.hide_render = True
            d.hide_viewport = True

        # Restore full resolution for 06_uv_checker.png
        scene.render.resolution_x = res_int
        scene.render.resolution_y = res_int

        # 06_uv_checker.png
        uv_layout.toggle_uv_checker(ret_meshes, enable=True)
        try:
            _set_visibility({o.name for o in ret_meshes}, all_scene_meshes + temp_dups)
            checker_dist = _frame_distance(char_width, ret_span.z, pad=1.25)
            _aim_camera_at(cam_obj, ret_center, checker_dist, azimuth_deg=18.0, elevation_deg=6.0)
            p06 = out_dir / "06_uv_checker.png"
            _render_to_file(scene, p06)
            saved_paths["06_uv_checker.png"] = str(p06)
        finally:
            uv_layout.toggle_uv_checker(ret_meshes, enable=False)

        # 07_uv_layout_face.png
        p07 = out_dir / "07_uv_layout_face.png"
        _render_uv_layout_png([face_ret], p07, resolution=resolution)
        saved_paths["07_uv_layout_face.png"] = str(p07)

        # 08..11 UV layouts
        by_cat: dict[str, list[bpy.types.Object]] = {}
        for o in non_face_ret:
            by_cat.setdefault(_get_category(o), []).append(o)

        if atlas_mode == "BY_PART_ATLAS" and any(k in by_cat for k in ("body_skin", "clothes", "hair", "shoes_socks", "accessories")):
            body_objs = by_cat.get("body_skin", [])
            clothes_objs = by_cat.get("clothes", [])
            hair_objs = by_cat.get("hair", [])
            shoes_acc_objs = by_cat.get("shoes_socks", []) + by_cat.get("accessories", [])

            p08 = out_dir / "08_uv_layout_body.png"
            _render_uv_layout_png(body_objs if body_objs else non_face_ret, p08, resolution=resolution)
            saved_paths["08_uv_layout_body.png"] = str(p08)

            if clothes_objs:
                p09 = out_dir / "09_uv_layout_clothes.png"
                _render_uv_layout_png(clothes_objs, p09, resolution=resolution)
                saved_paths["09_uv_layout_clothes.png"] = str(p09)
            if hair_objs:
                p10 = out_dir / "10_uv_layout_hair.png"
                _render_uv_layout_png(hair_objs, p10, resolution=resolution)
                saved_paths["10_uv_layout_hair.png"] = str(p10)
            if shoes_acc_objs:
                p11 = out_dir / "11_uv_layout_shoes_acc.png"
                _render_uv_layout_png(shoes_acc_objs, p11, resolution=resolution)
                saved_paths["11_uv_layout_shoes_acc.png"] = str(p11)
        else:
            p08 = out_dir / "08_uv_layout_body.png"
            _render_uv_layout_png(non_face_ret if non_face_ret else ret_meshes, p08, resolution=resolution)
            saved_paths["08_uv_layout_body.png"] = str(p08)

    finally:
        for tf in temp_files:
            try:
                if tf.exists():
                    tf.unlink()
            except Exception:
                pass

        for o in src_meshes + ret_meshes:
            if o.name in prev_locs:
                o.location = prev_locs[o.name]
        for o in all_scene_meshes:
            if o.name in bpy.data.objects:
                o.hide_render = prev_hide_r.get(o.name, False)
                o.hide_viewport = prev_hide_v.get(o.name, False)

        for dup in temp_dups:
            if dup is not None and dup.name in bpy.data.objects:
                w_data = dup.data
                bpy.data.objects.remove(dup, do_unlink=True)
                if w_data is not None and w_data.users == 0:
                    bpy.data.meshes.remove(w_data)

        if temp_col is not None:
            for obj in list(temp_col.objects):
                data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if data is not None and data.users == 0:
                    if isinstance(data, bpy.types.Camera):
                        bpy.data.cameras.remove(data)
                    elif isinstance(data, bpy.types.Light):
                        bpy.data.lights.remove(data)
            if temp_col.name in bpy.data.collections:
                bpy.data.collections.remove(temp_col)

        for mat in (solid_mat, wire_mat):
            if mat is not None and mat.name in bpy.data.materials:
                bpy.data.materials.remove(mat)

        scene.camera = prev_cam
        scene.world = prev_world
        if temp_world is not None and temp_world.name in bpy.data.worlds:
            bpy.data.worlds.remove(temp_world)

        scene.render.engine = prev_engine
        scene.view_settings.view_transform = prev_vt
        scene.render.resolution_x = prev_res_x
        scene.render.resolution_y = prev_res_y
        scene.render.resolution_percentage = prev_res_pct
        scene.render.image_settings.file_format = prev_fmt
        if prev_taa is not None and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = prev_taa

    expected = (
        PREVIEW_FILENAMES
        if atlas_mode == "BY_PART_ATLAS"
        else PREVIEW_FILENAMES[:12]
    )
    missing = [name for name in expected if name not in saved_paths or not Path(saved_paths[name]).is_file()]
    if missing:
        warnings.append(f"Missing preview images: {missing}")

    return make_report(
        "lida.retopo.preview.v1",
        status="warning" if warnings else "ok",
        warnings=warnings,
        unverified=["subjective visual aesthetics without human review"],
        output_dir=str(out_dir),
        resolution=int(resolution),
        atlas_mode=atlas_mode,
        files=saved_paths,
    )
