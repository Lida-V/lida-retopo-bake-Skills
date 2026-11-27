# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Cycles CPU selected-to-active baking for BY_PART_ATLAS/TWO_ATLAS/SINGLE_ATLAS with dedicated eyeball pass."""

from __future__ import annotations

from pathlib import Path

import bpy
import bmesh
import numpy as np

from . import (
    MAT_FACE_SKIN,
    MAT_MOUTH_INTERIOR,
    MAT_MOUTH_TONGUE,
    UV_LAYER_NAME,
    VG_MOUTH_CAVITY,
    VG_MOUTH_TONGUE,
    make_report,
)
from . import __dict__ as _core_dict


_MAT_EYE_SURFACE = _core_dict.get("MAT_EYE_SURFACE", "Eye_Surface")
_VG_EYE_BALL_L = _core_dict.get("VG_EYE_BALL_L", "eye_ball_l")
_VG_EYE_BALL_R = _core_dict.get("VG_EYE_BALL_R", "eye_ball_r")
_VG_EYE_INNER_WALL = _core_dict.get("VG_EYE_INNER_WALL", "eye_inner_wall")
_VG_HAND_WRIST = _core_dict.get("VG_HAND_WRIST", "hand_wrist")
_VG_HAND_PALM = _core_dict.get("VG_HAND_PALM", "hand_palm")
_VG_FINGER_THUMB = _core_dict.get("VG_FINGER_THUMB", "finger_thumb")
_VG_FINGER_INDEX = _core_dict.get("VG_FINGER_INDEX", "finger_index")
_VG_FINGER_MIDDLE = _core_dict.get("VG_FINGER_MIDDLE", "finger_middle")
_VG_FINGER_RING = _core_dict.get("VG_FINGER_RING", "finger_ring")
_VG_FINGER_PINKY = _core_dict.get("VG_FINGER_PINKY", "finger_pinky")


def _ensure_node_tree(mat: bpy.types.Material):
    """Return mat.node_tree without triggering Blender 5.3 use_nodes deprecation."""
    tree = mat.node_tree
    if tree is None:
        mat.use_nodes = True
        tree = mat.node_tree
    return tree


def _resolve_pair_map(
    high_objects: list[bpy.types.Object],
    low_objects: list[bpy.types.Object],
    pair_map: dict[str, list[str]],
) -> dict[str, list[bpy.types.Object]]:
    """Map each low-poly object name to its list of paired high-poly objects."""
    high_by_name = {obj.name: obj for obj in high_objects if obj is not None}
    resolved: dict[str, list[bpy.types.Object]] = {}

    for low in low_objects:
        if low is None or low.type != "MESH":
            continue
        matched_names: list[str] = []
        if low.name in pair_map:
            matched_names = list(pair_map[low.name])
        else:
            cat = low.get("lida_category")
            if isinstance(cat, str) and cat in pair_map:
                matched_names = list(pair_map[cat])
            else:
                low_lower = low.name.lower()
                for key, val in pair_map.items():
                    if key.lower() in low_lower:
                        matched_names = list(val)
                        break

        high_list = [high_by_name[n] for n in matched_names if n in high_by_name]
        if not high_list:
            high_list = [bpy.data.objects[n] for n in matched_names if n in bpy.data.objects]
        resolved[low.name] = high_list
    return resolved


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


def _is_face_low_object(obj: bpy.types.Object) -> bool:
    return _get_category(obj) == "face"


def _atlas_name_for_object(obj: bpy.types.Object, atlas_mode: str) -> str:
    if atlas_mode == "SINGLE_ATLAS":
        return "Atlas_Main"
    cat = _get_category(obj)
    if atlas_mode == "TWO_ATLAS":
        return "Atlas_Face" if cat == "face" else "Atlas_BodyClothes"
    # BY_PART_ATLAS (default)
    mapping = {
        "face": "Atlas_Face",
        "body_skin": "Atlas_Body",
        "clothes": "Atlas_Clothes",
        "hair": "Atlas_Hair",
        "shoes_socks": "Atlas_Shoes_Acc",
        "accessories": "Atlas_Shoes_Acc",
    }
    return mapping.get(cat, "Atlas_Shoes_Acc")


def _rasterize_uv_mask(
    mesh: bpy.types.Mesh,
    uv_layer_name: str,
    resolution: int,
    poly_filter: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize UV loop triangles onto a (resolution, resolution) boolean mask in numpy."""
    mask = np.zeros((resolution, resolution), dtype=bool)
    uv_layer = mesh.uv_layers.get(uv_layer_name) or mesh.uv_layers.active
    if uv_layer is None or len(uv_layer.data) == 0:
        return mask

    mesh.calc_loop_triangles()
    n_loops = len(uv_layer.data)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape(-1, 2)

    scale = float(resolution)
    for tri in mesh.loop_triangles:
        if poly_filter is not None and not poly_filter[tri.polygon_index]:
            continue
        l0, l1, l2 = tri.loops
        p0 = uvs[l0] * scale
        p1 = uvs[l1] * scale
        p2 = uvs[l2] * scale

        min_x = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        max_x = min(resolution - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        min_y = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        max_y = min(resolution - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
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
        inv_denom = 1.0 / denom
        px = gx - p0[0]
        py = gy - p0[1]
        u = (px * v1y - v1x * py) * inv_denom
        v = (v0x * py - px * v0y) * inv_denom
        inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
        mask[min_y:max_y + 1, min_x:max_x + 1] |= inside

    return mask


def _dilate_1px(mask: np.ndarray) -> np.ndarray:
    """Expand boolean mask by 1 pixel in 8-connected neighborhood."""
    h, w = mask.shape
    out = mask.copy()
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out |= padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def _dilate_rgba(atlas_rgba: np.ndarray, occupied_mask: np.ndarray, margin_px: int) -> np.ndarray:
    """Dilate valid pixels outward into unoccupied background by `margin_px` steps in numpy."""
    if margin_px <= 0 or not np.any(occupied_mask):
        return atlas_rgba

    h, w, _ = atlas_rgba.shape
    buf = atlas_rgba.copy()
    filled = occupied_mask.copy()

    offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    for _ in range(int(margin_px)):
        if np.all(filled):
            break
        need = ~filled
        accum = np.zeros((h, w, 4), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)

        for dy, dx in offsets:
            y_src_start = max(0, -dy)
            y_src_end = h - max(0, dy)
            y_dst_start = max(0, dy)
            y_dst_end = h - max(0, -dy)

            x_src_start = max(0, -dx)
            x_src_end = w - max(0, dx)
            x_dst_start = max(0, dx)
            x_dst_end = w - max(0, -dx)

            src_valid = filled[y_src_start:y_src_end, x_src_start:x_src_end]
            dst_need = need[y_dst_start:y_dst_end, x_dst_start:x_dst_end] & src_valid
            if not np.any(dst_need):
                continue
            src_pix = buf[y_src_start:y_src_end, x_src_start:x_src_end]
            accum[y_dst_start:y_dst_end, x_dst_start:x_dst_end][dst_need] += src_pix[dst_need]
            counts[y_dst_start:y_dst_end, x_dst_start:x_dst_end][dst_need] += 1.0

        newly_filled = counts > 0.0
        if not np.any(newly_filled):
            break
        buf[newly_filled] = accum[newly_filled] / counts[newly_filled, None]
        filled |= newly_filled

    return buf


def _get_face_special_poly_masks(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean polygon masks (interior_mask, tongue_mask, eye_mask) for a face retopo mesh."""
    mesh = obj.data
    n_polys = len(mesh.polygons)
    interior_mask = np.zeros(n_polys, dtype=bool)
    tongue_mask = np.zeros(n_polys, dtype=bool)
    eye_mask = np.zeros(n_polys, dtype=bool)

    mat_names = [slot.material.name if slot.material else "" for slot in obj.material_slots]
    interior_slots = {i for i, n in enumerate(mat_names) if n == MAT_MOUTH_INTERIOR}
    tongue_slots = {i for i, n in enumerate(mat_names) if n == MAT_MOUTH_TONGUE}
    eye_slots = {i for i, n in enumerate(mat_names) if n == _MAT_EYE_SURFACE}

    def _verts_in_vg(vg_name: str) -> set[int]:
        vg = obj.vertex_groups.get(vg_name)
        if vg is None:
            return set()
        idx = vg.index
        return {v.index for v in mesh.vertices if any(g.group == idx and g.weight > 0.5 for g in v.groups)}

    cav_verts = _verts_in_vg(VG_MOUTH_CAVITY)
    ton_verts = _verts_in_vg(VG_MOUTH_TONGUE)
    eye_verts = _verts_in_vg(_VG_EYE_BALL_L) | _verts_in_vg(_VG_EYE_BALL_R)

    for poly in mesh.polygons:
        if poly.material_index in eye_slots or (eye_verts and all(vi in eye_verts for vi in poly.vertices)):
            eye_mask[poly.index] = True
        elif poly.material_index in tongue_slots or (ton_verts and all(vi in ton_verts for vi in poly.vertices)):
            tongue_mask[poly.index] = True
        elif poly.material_index in interior_slots or (cav_verts and all(vi in cav_verts for vi in poly.vertices)):
            interior_mask[poly.index] = True

    return interior_mask, tongue_mask, eye_mask


def _get_eye_inner_wall_poly_mask(obj: bpy.types.Object) -> np.ndarray:
    """Return boolean polygon mask for eyelid inner thickness wall faces."""
    mesh = obj.data
    n_polys = len(mesh.polygons)
    mask = np.zeros(n_polys, dtype=bool)
    vg = obj.vertex_groups.get(_VG_EYE_INNER_WALL)
    if vg is None or n_polys == 0:
        return mask
    idx = vg.index
    w_verts = {v.index for v in mesh.vertices if any(g.group == idx and g.weight > 0.5 for g in v.groups)}
    if not w_verts:
        return mask
    for poly in mesh.polygons:
        if sum(1 for vi in poly.vertices if vi in w_verts) >= 2:
            mask[poly.index] = True
    return mask


def _get_hand_region_poly_masks(
    obj: bpy.types.Object,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray, float, float]]]:
    """Partition hand/finger polygons by VG into isolated bake regions with tight ray caps.

    Returns (all_hand_mask, [(region_name, poly_mask, max_cage_extrusion, max_ray_distance), ...]).
    """
    mesh = obj.data
    n_polys = len(mesh.polygons)
    all_hand_mask = np.zeros(n_polys, dtype=bool)
    if n_polys == 0 or not obj.vertex_groups:
        return all_hand_mask, []

    region_specs = [
        (_VG_FINGER_THUMB, 0.005, 0.018),
        (_VG_FINGER_INDEX, 0.005, 0.018),
        (_VG_FINGER_MIDDLE, 0.005, 0.018),
        (_VG_FINGER_RING, 0.005, 0.018),
        (_VG_FINGER_PINKY, 0.005, 0.018),
        (_VG_HAND_PALM, 0.005, 0.018),
        (_VG_HAND_WRIST, 0.005, 0.018),
    ]
    vg_verts: list[tuple[str, set[int]]] = []
    for vg_name, _, _ in region_specs:
        vg = obj.vertex_groups.get(vg_name)
        if vg is None:
            continue
        idx = vg.index
        vset = {v.index for v in mesh.vertices if any(g.group == idx and g.weight > 0.1 for g in v.groups)}
        if vset:
            vg_verts.append((vg_name, vset))

    if not vg_verts:
        return all_hand_mask, []

    per_region_masks: dict[tuple[str, str], np.ndarray] = {}
    for poly in mesh.polygons:
        pverts = poly.vertices
        req_count = max(2, (len(pverts) + 1) // 2)
        best_name = None
        best_count = 0
        for name, vset in vg_verts:
            cnt = sum(1 for vi in pverts if vi in vset)
            if cnt > best_count:
                best_count = cnt
                best_name = name
        if best_name is not None and best_count >= req_count:
            side = "l" if poly.center.x < 0.0 else "r"
            key = (best_name, side)
            if key not in per_region_masks:
                per_region_masks[key] = np.zeros(n_polys, dtype=bool)
            per_region_masks[key][poly.index] = True
            all_hand_mask[poly.index] = True

    if not np.any(all_hand_mask):
        return all_hand_mask, []

    out_regions: list[tuple[str, np.ndarray, float, float]] = []
    for reg_name, cage_cap, ray_cap in region_specs:
        for side in ("l", "r"):
            mask = per_region_masks.get((reg_name, side))
            if mask is not None and np.any(mask):
                out_regions.append((f"{reg_name}_{side}", mask, cage_cap, ray_cap))

    return all_hand_mask, out_regions


def _filter_highs_by_bbox(
    sub_obj: bpy.types.Object,
    paired_highs: list[bpy.types.Object],
    pad: float = 0.035,
) -> list[bpy.types.Object]:
    """Filter paired high-poly objects to tight 1:1 AABB matches when available, else padded overlaps."""
    if len(paired_highs) <= 1:
        return paired_highs
    from mathutils import Vector

    def _world_aabb(o: bpy.types.Object) -> tuple[Vector, Vector]:
        mw = o.matrix_world
        pts = [mw @ Vector(c) for c in o.bound_box]
        return (
            Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
        )

    def _box_vol(mn: Vector, mx: Vector) -> float:
        return max(float(mx.x - mn.x), 1e-6) * max(float(mx.y - mn.y), 1e-6) * max(float(mx.z - mn.z), 1e-6)

    s0_min, s0_max = _world_aabb(sub_obj)
    s_vol = _box_vol(s0_min, s0_max)

    tight_matches: list[bpy.types.Object] = []
    contained_parts: list[bpy.types.Object] = []
    for h in paired_highs:
        h_min, h_max = _world_aabb(h)
        ix = max(0.0, min(float(s0_max.x), float(h_max.x)) - max(float(s0_min.x), float(h_min.x)))
        iy = max(0.0, min(float(s0_max.y), float(h_max.y)) - max(float(s0_min.y), float(h_min.y)))
        iz = max(0.0, min(float(s0_max.z), float(h_max.z)) - max(float(s0_min.z), float(h_min.z)))
        inter_vol = ix * iy * iz
        if inter_vol <= 0.0:
            continue
        h_vol = _box_vol(h_min, h_max)
        iou = inter_vol / max(s_vol + h_vol - inter_vol, 1e-9)
        contain = inter_vol / max(h_vol, 1e-9)
        if iou >= 0.45:
            tight_matches.append(h)
        elif contain >= 0.65 and h_vol <= 1.20 * s_vol:
            contained_parts.append(h)

    if tight_matches:
        combined = tight_matches + [h for h in contained_parts if h not in tight_matches]
        return combined

    s_min = Vector((s0_min.x - pad, s0_min.y - pad, s0_min.z - pad))
    s_max = Vector((s0_max.x + pad, s0_max.y + pad, s0_max.z + pad))

    hits: list[bpy.types.Object] = []
    for h in paired_highs:
        h_min, h_max = _world_aabb(h)
        if (
            h_max.x >= s_min.x and h_min.x <= s_max.x
            and h_max.y >= s_min.y and h_min.y <= s_max.y
            and h_max.z >= s_min.z and h_min.z <= s_max.z
        ):
            hits.append(h)
    return hits if hits else paired_highs


def _sanitize_baked_pass(
    rgba: np.ndarray,
    valid_mask: np.ndarray,
    map_type: str,
    margin_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair single-sided backface tangent normals, black ray-miss specks, and pitch-black inner AO."""
    if not np.any(valid_mask):
        return rgba, valid_mask
    mtype = str(map_type).upper()
    if mtype == "NORMAL":
        bad_nrm = valid_mask & (rgba[:, :, 2] < 0.58)
        if np.any(bad_nrm):
            clean_valid = valid_mask & (~bad_nrm)
            if np.any(clean_valid):
                filled = _dilate_rgba(rgba, clean_valid, max(24, int(margin_px) * 2))
                fix_mask = bad_nrm & (filled[:, :, 2] >= 0.58)
                rgba[fix_mask, :3] = filled[fix_mask, :3]
                rgba[fix_mask, 3] = 1.0
            still_bad = valid_mask & (rgba[:, :, 2] < 0.58)
            if np.any(still_bad):
                rgba[still_bad, 0] = 0.5
                rgba[still_bad, 1] = 0.5
                rgba[still_bad, 2] = 1.0
                rgba[still_bad, 3] = 1.0
    elif mtype == "BASE_COLOR":
        lum = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
        if float(np.median(lum[valid_mask])) > 0.12:
            black_miss = (
                valid_mask
                & (rgba[:, :, 0] < 0.005)
                & (rgba[:, :, 1] < 0.005)
                & (rgba[:, :, 2] < 0.005)
            )
            if np.any(black_miss):
                valid_mask = valid_mask & (~black_miss)
    elif mtype == "AO":
        rgba[valid_mask, 0] = np.clip(rgba[valid_mask, 0], 0.30, 1.0)
        rgba[valid_mask, 1] = np.clip(rgba[valid_mask, 1], 0.30, 1.0)
        rgba[valid_mask, 2] = np.clip(rgba[valid_mask, 2], 0.30, 1.0)
    return rgba, valid_mask


def _split_remaining_shells(
    obj: bpy.types.Object,
    poly_mask: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """Split a non-hand body mask into 3D face-connected shells (e.g. leg_l, leg_r, neck)."""
    mesh = obj.data
    keep = set(int(i) for i in np.flatnonzero(poly_mask))
    if not keep:
        return []
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    visited: set[int] = set()
    shells: list[tuple[str, np.ndarray]] = []
    try:
        idx_s = 0
        for pid in sorted(keep):
            if pid in visited:
                continue
            stack = [bm.faces[pid]]
            comp: list[int] = []
            visited.add(pid)
            while stack:
                cf = stack.pop()
                comp.append(cf.index)
                for e in cf.edges:
                    for nf in e.link_faces:
                        if nf.index in keep and nf.index not in visited:
                            visited.add(nf.index)
                            stack.append(nf)
            m = np.zeros(len(mesh.polygons), dtype=bool)
            m[comp] = True
            shells.append((f"shell_{idx_s}", m))
            idx_s += 1
    finally:
        bm.free()
    return shells


def _clone_node_upstream(
    src_socket: bpy.types.NodeSocket,
    dst_tree: bpy.types.NodeTree,
    node_cache: dict[str, bpy.types.Node],
) -> bpy.types.NodeSocket | None:
    """Recursively duplicate shader nodes feeding Base Color into dst_tree."""
    if not src_socket.is_linked:
        return None
    link = src_socket.links[0]
    src_node = link.from_node
    cache_key = src_node.name
    if cache_key not in node_cache:
        new_node = dst_tree.nodes.new(src_node.bl_idname)
        node_cache[cache_key] = new_node
        for attr in ("image", "interpolation", "extension", "projection", "uv_map", "blend_type", "data_type", "clamp"):
            if hasattr(src_node, attr) and hasattr(new_node, attr):
                try:
                    setattr(new_node, attr, getattr(src_node, attr))
                except Exception:
                    pass
        for idx, inp in enumerate(src_node.inputs):
            if idx < len(new_node.inputs):
                if inp.is_linked:
                    up_sock = _clone_node_upstream(inp, dst_tree, node_cache)
                    if up_sock is not None:
                        dst_tree.links.new(up_sock, new_node.inputs[idx])
                elif hasattr(inp, "default_value"):
                    try:
                        new_node.inputs[idx].default_value = inp.default_value
                    except Exception:
                        pass
    dst_node = node_cache[cache_key]
    out_idx = 0
    for idx, out in enumerate(src_node.outputs):
        if out == link.from_socket:
            out_idx = idx
            break
    return dst_node.outputs[out_idx] if out_idx < len(dst_node.outputs) else dst_node.outputs[0]


def _create_emit_basecolor_material(src_mat: bpy.types.Material | None) -> bpy.types.Material:
    """Create temporary TEX_IMAGE/Color -> Emission(1.0) -> Output material for clean EMIT bake."""
    temp_mat = bpy.data.materials.new("__lida_temp_emit_bc__")
    tree = _ensure_node_tree(temp_mat)
    tree.nodes.clear()

    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    if src_mat is not None and src_mat.node_tree is not None:
        src_tree = src_mat.node_tree
        target_socket = None
        fallback_color = tuple(src_mat.diffuse_color)

        for node in src_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                target_socket = node.inputs.get("Base Color")
                break
        if target_socket is None:
            for node in src_tree.nodes:
                if node.type in ("BSDF_DIFFUSE", "EMISSION"):
                    target_socket = node.inputs.get("Color")
                    break

        if target_socket is not None:
            if target_socket.is_linked:
                cloned_out = _clone_node_upstream(target_socket, tree, {})
                if cloned_out is not None:
                    tree.links.new(cloned_out, emit.inputs["Color"])
                    return temp_mat
            else:
                emit.inputs["Color"].default_value = tuple(target_socket.default_value)
                return temp_mat

        for node in src_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                tex = tree.nodes.new("ShaderNodeTexImage")
                tex.image = node.image
                tree.links.new(tex.outputs["Color"], emit.inputs["Color"])
                return temp_mat

        emit.inputs["Color"].default_value = fallback_color
    else:
        emit.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    return temp_mat


def _create_temp_bake_target_material(img: bpy.types.Image) -> bpy.types.Material:
    """Create a temporary material containing an active TEX_IMAGE pointing to `img`."""
    mat = bpy.data.materials.new("__lida_temp_bake_target__")
    tree = _ensure_node_tree(mat)
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    for n in tree.nodes:
        n.select = False
    tex.select = True
    tree.nodes.active = tex
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_baked_pbr_material(
    mat_name: str,
    bc_img: bpy.types.Image | None,
    normal_img: bpy.types.Image | None,
    ao_img: bpy.types.Image | None,
) -> bpy.types.Material:
    """Create or update a clean Principled BSDF material wired to baked atlas maps."""
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(mat_name)
    tree = _ensure_node_tree(mat)
    tree.nodes.clear()

    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv_node = tree.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = UV_LAYER_NAME

    bc_socket = None
    if bc_img is not None:
        bc_tex = tree.nodes.new("ShaderNodeTexImage")
        bc_tex.image = bc_img
        bc_tex.location = (-500, 300)
        tree.links.new(uv_node.outputs["UV"], bc_tex.inputs["Vector"])
        bc_socket = bc_tex.outputs["Color"]

    if ao_img is not None and bc_socket is not None:
        ao_tex = tree.nodes.new("ShaderNodeTexImage")
        ao_tex.image = ao_img
        ao_tex.location = (-500, 0)
        tree.links.new(uv_node.outputs["UV"], ao_tex.inputs["Vector"])

        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.location = (-220, 200)
        mix.inputs[0].default_value = 0.30
        rgba_in = [inp for inp in mix.inputs if inp.type == "RGBA"]
        rgba_out = [o for o in mix.outputs if o.type == "RGBA"]
        tree.links.new(bc_socket, rgba_in[0])
        tree.links.new(ao_tex.outputs["Color"], rgba_in[1])
        tree.links.new(rgba_out[0], bsdf.inputs["Base Color"])
    elif bc_socket is not None:
        tree.links.new(bc_socket, bsdf.inputs["Base Color"])

    if normal_img is not None:
        norm_tex = tree.nodes.new("ShaderNodeTexImage")
        norm_tex.image = normal_img
        norm_tex.location = (-500, -300)
        tree.links.new(uv_node.outputs["UV"], norm_tex.inputs["Vector"])

        norm_map = tree.nodes.new("ShaderNodeNormalMap")
        norm_map.uv_map = UV_LAYER_NAME
        norm_map.location = (-220, -300)
        tree.links.new(norm_tex.outputs["Color"], norm_map.inputs["Color"])
        tree.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _assign_baked_material_to_object(
    obj: bpy.types.Object,
    atlas_name: str,
    bc_img: bpy.types.Image | None,
    normal_img: bpy.types.Image | None,
    ao_img: bpy.types.Image | None,
) -> list[str]:
    """Assign baked PBR materials to a retopo object while preserving face slot names."""
    assigned: list[str] = []
    if _is_face_low_object(obj) and len(obj.material_slots) > 0:
        for slot in obj.material_slots:
            base_name = slot.material.name if slot.material else MAT_FACE_SKIN
            if base_name in (MAT_FACE_SKIN, MAT_MOUTH_INTERIOR, MAT_MOUTH_TONGUE, _MAT_EYE_SURFACE):
                mat = _build_baked_pbr_material(base_name, bc_img, normal_img, ao_img)
            else:
                mat = _build_baked_pbr_material(f"Mat_{atlas_name}_{obj.name}", bc_img, normal_img, ao_img)
            slot.material = mat
            if mat.name not in assigned:
                assigned.append(mat.name)
    else:
        mat = _build_baked_pbr_material(f"Mat_{atlas_name}", bc_img, normal_img, ao_img)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        assigned.append(mat.name)
    return assigned


def _save_buffer_as_png(
    rgba: np.ndarray,
    filepath: Path,
    image_name: str,
    colorspace: str,
) -> bpy.types.Image:
    """Save a (H, W, 4) float32 linear buffer to PNG and return the loaded/configured bpy Image."""
    h, w, _ = rgba.shape
    old_img = bpy.data.images.get(image_name)
    if old_img is not None:
        bpy.data.images.remove(old_img)

    tmp_img = bpy.data.images.new(f"__save_{image_name}", width=w, height=h, alpha=True, float_buffer=True)
    tmp_img.colorspace_settings.name = colorspace
    tmp_img.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).astype(np.float32).ravel())
    tmp_img.filepath_raw = str(filepath)
    tmp_img.file_format = "PNG"
    tmp_img.save()
    bpy.data.images.remove(tmp_img)

    loaded = bpy.data.images.load(str(filepath), check_existing=True)
    loaded.name = image_name
    loaded.colorspace_settings.name = colorspace
    loaded.reload()
    return loaded


def _build_subset_mesh_object(src_obj: bpy.types.Object, poly_mask: np.ndarray, name: str) -> bpy.types.Object:
    """Create a temporary mesh object containing only polygons where `poly_mask` is True."""
    mesh = src_obj.data
    keep_indices = set(int(i) for i in np.flatnonzero(poly_mask))

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    del_faces = [f for f in bm.faces if f.index not in keep_indices]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    orphan_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    if orphan_verts:
        bmesh.ops.delete(bm, geom=orphan_verts, context="VERTS")

    sub_mesh = bpy.data.meshes.new(name)
    bm.to_mesh(sub_mesh)
    bm.free()
    sub_obj = bpy.data.objects.new(name, sub_mesh)
    sub_obj.matrix_world = src_obj.matrix_world.copy()
    bpy.context.scene.collection.objects.link(sub_obj)
    uv_layer = sub_mesh.uv_layers.get(UV_LAYER_NAME) or sub_mesh.uv_layers.active
    if uv_layer is not None:
        sub_mesh.uv_layers.active = uv_layer
        uv_layer.active_render = True
    return sub_obj


def _run_selected_to_active_bake(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
    low_obj: bpy.types.Object,
    paired_highs: list[bpy.types.Object],
    map_type: str,
    bake_type: str,
    samples: int,
    res: int,
    bg_color: tuple[float, float, float, float],
    colorspace: str,
    cage_extrusion: float,
    max_ray_distance: float,
    temp_materials_to_clean: list[bpy.types.Material],
    temp_images_to_clean: list[bpy.types.Image],
) -> np.ndarray:
    """Run one Cycles selected-to-active bake pass into a temporary RGBA float buffer."""
    tmp_img_name = f"__lida_tmp_{len(temp_images_to_clean)}_{low_obj.name}_{map_type}"
    old_tmp = bpy.data.images.get(tmp_img_name)
    if old_tmp is not None:
        bpy.data.images.remove(old_tmp)
    tmp_img = bpy.data.images.new(tmp_img_name, width=res, height=res, alpha=True, float_buffer=True)
    tmp_img.colorspace_settings.name = colorspace
    init_px = np.zeros((res, res, 4), dtype=np.float32)
    init_px[:, :] = bg_color
    init_px[:, :, 3] = 0.0
    tmp_img.pixels.foreach_set(init_px.ravel())
    temp_images_to_clean.append(tmp_img)

    low_orig_mats = [s.material for s in low_obj.material_slots]
    tmp_target_mat = _create_temp_bake_target_material(tmp_img)
    temp_materials_to_clean.append(tmp_target_mat)

    high_orig_mats: dict[str, list[bpy.types.Material | None]] = {}
    prev_cage = scene.render.bake.cage_extrusion
    prev_ray = scene.render.bake.max_ray_distance
    prev_bake_margin = scene.render.bake.margin
    try:
        scene.render.bake.cage_extrusion = float(cage_extrusion)
        scene.render.bake.max_ray_distance = float(max_ray_distance)
        scene.render.bake.margin = 0

        if len(low_obj.material_slots) == 0:
            low_obj.data.materials.append(tmp_target_mat)
        else:
            for slot in low_obj.material_slots:
                slot.material = tmp_target_mat

        if map_type == "BASE_COLOR":
            for h_obj in paired_highs:
                orig = [s.material for s in h_obj.material_slots]
                high_orig_mats[h_obj.name] = orig
                if len(h_obj.material_slots) == 0:
                    emit_m = _create_emit_basecolor_material(None)
                    temp_materials_to_clean.append(emit_m)
                    h_obj.data.materials.append(emit_m)
                else:
                    for slot in h_obj.material_slots:
                        emit_m = _create_emit_basecolor_material(slot.material)
                        temp_materials_to_clean.append(emit_m)
                        slot.material = emit_m

        bpy.ops.object.select_all(action="DESELECT")
        for h_obj in paired_highs:
            h_obj.select_set(True)
        low_obj.select_set(True)
        view_layer.objects.active = low_obj

        scene.cycles.samples = samples
        bpy.ops.object.bake(type=bake_type)
    finally:
        scene.render.bake.cage_extrusion = prev_cage
        scene.render.bake.max_ray_distance = prev_ray
        scene.render.bake.margin = prev_bake_margin

        if len(low_orig_mats) == 0:
            low_obj.data.materials.clear()
        else:
            for idx, m in enumerate(low_orig_mats):
                if idx < len(low_obj.material_slots):
                    low_obj.material_slots[idx].material = m
        for h_obj in paired_highs:
            if h_obj.name in high_orig_mats:
                orig = high_orig_mats[h_obj.name]
                if len(orig) == 0:
                    h_obj.data.materials.clear()
                else:
                    for idx, m in enumerate(orig):
                        if idx < len(h_obj.material_slots):
                            h_obj.material_slots[idx].material = m

    baked_flat = np.empty(res * res * 4, dtype=np.float32)
    tmp_img.pixels.foreach_get(baked_flat)
    try:
        if tmp_img.name in bpy.data.images:
            bpy.data.images.remove(tmp_img)
    except ReferenceError:
        pass
    return baked_flat.reshape(res, res, 4)


def bake_group_maps(
    high_objects: list,
    low_objects: list,
    pair_map: dict[str, list[str]],
    output_dir: str,
    atlas_mode: str = "BY_PART_ATLAS",
    maps: tuple[str, ...] = ("BASE_COLOR", "NORMAL", "AO"),
    resolution: int = 2048,
    margin_px: int = 16,
    cage_extrusion: float = 0.015,
    max_ray_distance: float = 0.04,
    mouth_cavity_color=(0.16, 0.05, 0.06, 1.0),
    tongue_color=(0.72, 0.36, 0.38, 1.0),
) -> dict:
    """Bake BaseColor, Normal, and AO from paired high-poly objects onto retopo atlases.

    Supports BY_PART_ATLAS (5 atlases), TWO_ATLAS, and SINGLE_ATLAS, dedicated unoccluded
    Eyeball EMIT baking on Face, clean Mouth_Interior/Mouth_Tongue UV protection, and
    numpy hole-infill + margin_px pixel dilation.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_lows = [o for o in low_objects if o is not None and getattr(o, "type", None) == "MESH"]
    valid_highs = [o for o in high_objects if o is not None and getattr(o, "type", None) == "MESH"]
    if not valid_lows:
        return make_report(
            "lida.retopo.bake.v1",
            status="error",
            warnings=["No valid low-poly mesh objects supplied for baking"],
        )

    resolved_pairs = _resolve_pair_map(valid_highs, valid_lows, pair_map)
    normalized_maps = tuple(m.upper() for m in maps)

    atlas_groups: dict[str, list[bpy.types.Object]] = {}
    for obj in valid_lows:
        key = _atlas_name_for_object(obj, atlas_mode)
        atlas_groups.setdefault(key, []).append(obj)

    scene = bpy.context.scene
    view_layer = bpy.context.view_layer

    prev_engine = scene.render.engine
    prev_device = scene.cycles.device
    prev_samples = scene.cycles.samples
    prev_vt = scene.view_settings.view_transform
    prev_active = view_layer.objects.active
    prev_selected = [o for o in view_layer.objects if o.select_get()]
    all_scene_objs = list(scene.objects)
    prev_hide_render = {o.name: o.hide_render for o in all_scene_objs}
    prev_hide_vp = {o.name: o.hide_viewport for o in all_scene_objs}

    saved_files: dict[str, dict[str, str]] = {}
    assigned_materials: dict[str, list[str]] = {}
    warnings: list[str] = []
    temp_materials_to_clean: list[bpy.types.Material] = []
    temp_images_to_clean: list[bpy.types.Image] = []

    try:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.view_settings.view_transform = "Standard"
        scene.render.bake.use_selected_to_active = True
        scene.render.bake.cage_extrusion = float(cage_extrusion)
        scene.render.bake.max_ray_distance = float(max_ray_distance)
        scene.render.bake.use_clear = True
        scene.render.bake.margin = 2

        if prev_active is not None and prev_active.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        res = int(resolution)
        atlas_images: dict[str, dict[str, bpy.types.Image]] = {}

        for atlas_name, group_lows in atlas_groups.items():
            saved_files[atlas_name] = {}
            atlas_images[atlas_name] = {}

            for map_type in normalized_maps:
                if map_type == "NORMAL":
                    bg_color = (0.5, 0.5, 1.0, 1.0)
                    colorspace = "Non-Color"
                    bake_type = "NORMAL"
                    samples = 4
                elif map_type == "AO":
                    bg_color = (1.0, 1.0, 1.0, 1.0)
                    colorspace = "Non-Color"
                    bake_type = "AO"
                    samples = 16
                else:
                    bg_color = (0.0, 0.0, 0.0, 1.0)
                    colorspace = "sRGB"
                    bake_type = "EMIT"
                    samples = 4

                atlas_buf = np.empty((res, res, 4), dtype=np.float32)
                atlas_buf[:, :] = bg_color
                atlas_occupied = np.zeros((res, res), dtype=bool)
                part_uv_union = np.zeros((res, res), dtype=bool)

                for low_obj in group_lows:
                    paired_highs = resolved_pairs.get(low_obj.name, [])
                    if not paired_highs:
                        warnings.append(f"{low_obj.name}: no paired high-poly objects for {map_type} bake")
                        continue

                    uv_layer = low_obj.data.uv_layers.get(UV_LAYER_NAME) or low_obj.data.uv_layers.active
                    if uv_layer is None:
                        warnings.append(f"{low_obj.name}: missing UV layer, skipped {map_type}")
                        continue
                    low_obj.data.uv_layers.active = uv_layer
                    uv_layer.active_render = True

                    active_names = {low_obj.name} | {h.name for h in paired_highs}
                    for o in all_scene_objs:
                        o.hide_render = o.name not in active_names
                        if o.name in active_names:
                            o.hide_viewport = False

                    is_face = _is_face_low_object(low_obj)
                    isolated_regions: list[tuple[str, np.ndarray, float | None, float | None]] = []
                    eye_inner_wall_polys = None
                    if is_face:
                        interior_polys, tongue_polys, eye_polys = _get_face_special_poly_masks(low_obj)
                        eye_inner_wall_polys = _get_eye_inner_wall_poly_mask(low_obj)
                        skin_polys = ~(interior_polys | tongue_polys | eye_polys | eye_inner_wall_polys)
                    else:
                        interior_polys = tongue_polys = eye_polys = None
                        hand_all_polys, hand_sub_regions = _get_hand_region_poly_masks(low_obj)
                        rem_mask = (~hand_all_polys) if np.any(hand_all_polys) else np.ones(len(low_obj.data.polygons), dtype=bool)
                        if len(paired_highs) > 1:
                            rem_shells = _split_remaining_shells(low_obj, rem_mask)
                            if len(rem_shells) > 1:
                                skin_polys = np.zeros(len(low_obj.data.polygons), dtype=bool)
                                for sh_name, sh_mask in rem_shells:
                                    zs = [low_obj.data.polygons[i].center.z for i in np.flatnonzero(sh_mask)]
                                    is_neck = bool(zs and min(zs) > 0.68 and abs(sum(low_obj.data.polygons[i].center.x for i in np.flatnonzero(sh_mask)) / len(zs)) < 0.08)
                                    if is_neck:
                                        isolated_regions.append((f"neck_{sh_name}", sh_mask, 0.008, 0.022))
                                    else:
                                        isolated_regions.append((sh_name, sh_mask, None, None))
                            else:
                                skin_polys = rem_mask
                        else:
                            skin_polys = rem_mask
                        for reg_name, reg_polys, reg_cage_cap, reg_ray_cap in hand_sub_regions:
                            isolated_regions.append((reg_name, reg_polys, reg_cage_cap, reg_ray_cap))

                    if skin_polys is None or np.any(skin_polys):
                        baked_rgba = _run_selected_to_active_bake(
                            scene,
                            view_layer,
                            low_obj,
                            paired_highs,
                            map_type,
                            bake_type,
                            samples,
                            res,
                            bg_color,
                            colorspace,
                            cage_extrusion,
                            max_ray_distance,
                            temp_materials_to_clean,
                            temp_images_to_clean,
                        )

                        uv_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=skin_polys)
                        part_uv_union |= uv_mask
                        alpha_mask = baked_rgba[:, :, 3] >= 0.98
                        if not np.any(alpha_mask):
                            alpha_mask = baked_rgba[:, :, 3] > 0.5
                        valid_bake = alpha_mask & (uv_mask | _dilate_1px(uv_mask))
                        baked_rgba, valid_bake = _sanitize_baked_pass(baked_rgba, valid_bake, map_type, margin_px)
                        write_mask = valid_bake & (~atlas_occupied)

                        atlas_buf[write_mask, :3] = baked_rgba[write_mask, :3]
                        atlas_buf[write_mask, 3] = 1.0
                        atlas_occupied |= write_mask

                    # Protect eyelid inner wall UV islands from baking blue pupil/sclera colors
                    if is_face and eye_inner_wall_polys is not None and np.any(eye_inner_wall_polys):
                        ew_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=eye_inner_wall_polys)
                        part_uv_union |= ew_mask
                        ew_write = ew_mask & (~atlas_occupied)
                        if map_type == "BASE_COLOR":
                            if np.any(atlas_occupied):
                                med_skin = np.median(atlas_buf[atlas_occupied, :3], axis=0)
                                wall_col = np.clip(med_skin * 0.62, 0.08, 0.85)
                            else:
                                wall_col = np.array([0.48, 0.36, 0.34], dtype=np.float32)
                            atlas_buf[ew_write, 0] = float(wall_col[0])
                            atlas_buf[ew_write, 1] = float(wall_col[1])
                            atlas_buf[ew_write, 2] = float(wall_col[2])
                            atlas_buf[ew_write, 3] = 1.0
                        elif map_type == "NORMAL":
                            atlas_buf[ew_write] = (0.5, 0.5, 1.0, 1.0)
                        elif map_type == "AO":
                            atlas_buf[ew_write] = (0.65, 0.65, 0.65, 1.0)
                        atlas_occupied |= ew_write

                    # Isolated spatial/finger/neck bakes with bbox-filtered paired highs & localized infill
                    for reg_name, reg_polys, reg_cage_cap, reg_ray_cap in isolated_regions:
                        reg_uv_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=reg_polys)
                        part_uv_union |= reg_uv_mask
                        reg_sub_obj = _build_subset_mesh_object(low_obj, reg_polys, f"__lida_temp_{low_obj.name}_{reg_name}__")
                        local_highs = _filter_highs_by_bbox(reg_sub_obj, paired_highs, pad=0.035)
                        eff_cage = min(float(cage_extrusion), reg_cage_cap) if reg_cage_cap is not None else float(cage_extrusion)
                        eff_ray = min(float(max_ray_distance), reg_ray_cap) if reg_ray_cap is not None else float(max_ray_distance)
                        try:
                            low_obj.hide_render = True
                            for h in paired_highs:
                                h.hide_render = h not in local_highs
                            reg_sub_obj.hide_render = False
                            reg_sub_obj.hide_viewport = False
                            reg_rgba = _run_selected_to_active_bake(
                                scene,
                                view_layer,
                                reg_sub_obj,
                                local_highs,
                                map_type,
                                bake_type,
                                samples,
                                res,
                                bg_color,
                                colorspace,
                                eff_cage,
                                eff_ray,
                                temp_materials_to_clean,
                                temp_images_to_clean,
                            )
                            reg_alpha = reg_rgba[:, :, 3] >= 0.98
                            if not np.any(reg_alpha):
                                reg_alpha = reg_rgba[:, :, 3] > 0.5
                            reg_valid = reg_alpha & (reg_uv_mask | _dilate_1px(reg_uv_mask))
                            reg_rgba, reg_valid = _sanitize_baked_pass(reg_rgba, reg_valid, map_type, margin_px)
                            if np.any(reg_uv_mask & (~reg_valid)) and np.any(reg_valid):
                                local_fill = _dilate_rgba(reg_rgba, reg_valid, max(24, int(margin_px) * 2))
                                miss_mask = (reg_uv_mask | _dilate_1px(reg_uv_mask)) & (~reg_valid)
                                reg_rgba[miss_mask] = local_fill[miss_mask]
                                reg_valid |= miss_mask & (local_fill[:, :, 3] > 0.5)
                            reg_rgba, reg_valid = _sanitize_baked_pass(reg_rgba, reg_valid, map_type, margin_px)
                            reg_write = reg_valid & (~atlas_occupied)
                            atlas_buf[reg_write, :3] = reg_rgba[reg_write, :3]
                            atlas_buf[reg_write, 3] = 1.0
                            atlas_occupied |= reg_write
                        finally:
                            low_obj.hide_render = False
                            for h in paired_highs:
                                h.hide_render = False
                            sub_mesh = reg_sub_obj.data
                            bpy.data.objects.remove(reg_sub_obj, do_unlink=True)
                            if sub_mesh is not None and sub_mesh.users == 0:
                                bpy.data.meshes.remove(sub_mesh)

                    # Dedicated unoccluded eyeball bake: separate front (-Y) dome by geometry Y-depth (robust even on thin/collapsed rims)
                    if is_face and eye_polys is not None and np.any(eye_polys):
                        w_mat = low_obj.matrix_world
                        eye_idx_list = [int(i) for i in np.flatnonzero(eye_polys)]
                        # Split left/right eyeballs by local X sign to find each eyeball's Y range
                        eye_front_polys = np.zeros_like(eye_polys)
                        for side_cond in (lambda c: c.x < 0.0, lambda c: c.x >= 0.0):
                            side_pids = [pid for pid in eye_idx_list if side_cond(low_obj.data.polygons[pid].center)]
                            if not side_pids:
                                continue
                            side_ys = [(w_mat @ low_obj.data.polygons[pid].center).y for pid in side_pids]
                            y_min_e, y_max_e = min(side_ys), max(side_ys)
                            y_cut = y_min_e + 0.72 * (y_max_e - y_min_e)
                            for pid, wy in zip(side_pids, side_ys):
                                p_n = (w_mat.to_3x3() @ low_obj.data.polygons[pid].normal)
                                if wy <= y_cut and p_n.y <= 0.15:
                                    eye_front_polys[pid] = True
                        eye_back_polys = eye_polys & (~eye_front_polys)

                        if np.any(eye_front_polys):
                            eye_uv_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=eye_front_polys)
                            part_uv_union |= eye_uv_mask
                            eye_sub_obj = _build_subset_mesh_object(low_obj, eye_front_polys, "__lida_temp_eyeball__")
                            try:
                                # Hide main face mesh so eyelids do not shadow AO or interfere
                                low_obj.hide_render = True
                                eye_sub_obj.hide_render = False
                                eye_sub_obj.hide_viewport = False
                                eye_rgba = _run_selected_to_active_bake(
                                    scene,
                                    view_layer,
                                    eye_sub_obj,
                                    paired_highs,
                                    map_type,
                                    bake_type,
                                    samples,
                                    res,
                                    bg_color,
                                    colorspace,
                                    min(float(cage_extrusion), 0.006),
                                    min(float(max_ray_distance), 0.022),
                                    temp_materials_to_clean,
                                    temp_images_to_clean,
                                )
                                eye_alpha = eye_rgba[:, :, 3] >= 0.98
                                if not np.any(eye_alpha):
                                    eye_alpha = eye_rgba[:, :, 3] > 0.5
                                eye_write = eye_alpha & (eye_uv_mask | _dilate_1px(eye_uv_mask)) & (~atlas_occupied)
                                atlas_buf[eye_write, :3] = eye_rgba[eye_write, :3]
                                atlas_buf[eye_write, 3] = 1.0
                                atlas_occupied |= eye_write
                            finally:
                                low_obj.hide_render = False
                                sub_mesh = eye_sub_obj.data
                                bpy.data.objects.remove(eye_sub_obj, do_unlink=True)
                                if sub_mesh is not None and sub_mesh.users == 0:
                                    bpy.data.meshes.remove(sub_mesh)

                        if np.any(eye_back_polys):
                            eye_back_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=eye_back_polys)
                            part_uv_union |= eye_back_mask
                            eye_back_write = eye_back_mask & (~atlas_occupied)
                            if map_type == "BASE_COLOR":
                                atlas_buf[eye_back_write] = (0.95, 0.96, 0.97, 1.0)
                            elif map_type == "NORMAL":
                                atlas_buf[eye_back_write] = (0.5, 0.5, 1.0, 1.0)
                            elif map_type == "AO":
                                atlas_buf[eye_back_write] = (0.90, 0.90, 0.90, 1.0)
                            atlas_occupied |= eye_back_write

                    # Clean mouth cavity & tongue protection
                    if is_face and interior_polys is not None and np.any(interior_polys):
                        int_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=interior_polys)
                        part_uv_union |= int_mask
                        if map_type == "BASE_COLOR":
                            atlas_buf[int_mask] = (
                                float(mouth_cavity_color[0]),
                                float(mouth_cavity_color[1]),
                                float(mouth_cavity_color[2]),
                                1.0,
                            )
                        elif map_type == "NORMAL":
                            atlas_buf[int_mask] = (0.5, 0.5, 1.0, 1.0)
                        elif map_type == "AO":
                            atlas_buf[int_mask] = (0.35, 0.35, 0.35, 1.0)
                        atlas_occupied |= int_mask

                    if is_face and tongue_polys is not None and np.any(tongue_polys):
                        ton_mask = _rasterize_uv_mask(low_obj.data, UV_LAYER_NAME, res, poly_filter=tongue_polys)
                        part_uv_union |= ton_mask
                        if map_type == "BASE_COLOR":
                            atlas_buf[ton_mask] = (
                                float(tongue_color[0]),
                                float(tongue_color[1]),
                                float(tongue_color[2]),
                                1.0,
                            )
                        elif map_type == "NORMAL":
                            atlas_buf[ton_mask] = (0.5, 0.5, 1.0, 1.0)
                        elif map_type == "AO":
                            atlas_buf[ton_mask] = (0.65, 0.65, 0.65, 1.0)
                        atlas_occupied |= ton_mask

                # Fill any ray-miss holes inside UV islands before outer margin dilation
                infill_steps = max(48, int(margin_px) * 3)
                if np.any(part_uv_union & (~atlas_occupied)) and np.any(atlas_occupied):
                    infilled = _dilate_rgba(atlas_buf, atlas_occupied, infill_steps)
                    hole_mask = part_uv_union & (~atlas_occupied)
                    atlas_buf[hole_mask] = infilled[hole_mask]
                    atlas_occupied |= hole_mask

                dilated_buf = _dilate_rgba(atlas_buf, atlas_occupied, margin_px)

                suffix = {"BASE_COLOR": "BaseColor", "NORMAL": "Normal", "AO": "AO"}.get(map_type, map_type.title())
                filename = f"{atlas_name}_{suffix}.png"
                filepath = out_dir / filename
                saved_img = _save_buffer_as_png(
                    dilated_buf,
                    filepath,
                    image_name=f"{atlas_name}_{suffix}",
                    colorspace=colorspace,
                )
                saved_files[atlas_name][map_type] = str(filepath)
                atlas_images[atlas_name][map_type] = saved_img

        for atlas_name, group_lows in atlas_groups.items():
            imgs = atlas_images[atlas_name]
            bc_img = imgs.get("BASE_COLOR")
            normal_img = imgs.get("NORMAL")
            ao_img = imgs.get("AO")
            for low_obj in group_lows:
                assigned_materials[low_obj.name] = _assign_baked_material_to_object(
                    low_obj, atlas_name, bc_img, normal_img, ao_img
                )
    finally:
        for img in temp_images_to_clean:
            try:
                if img is not None and img.name in bpy.data.images:
                    bpy.data.images.remove(img)
            except ReferenceError:
                pass
        for mat in temp_materials_to_clean:
            try:
                if mat is not None and mat.name in bpy.data.materials:
                    bpy.data.materials.remove(mat)
            except ReferenceError:
                pass

        for o in all_scene_objs:
            if o.name in bpy.data.objects:
                o.hide_render = prev_hide_render.get(o.name, False)
                o.hide_viewport = prev_hide_vp.get(o.name, False)

        scene.render.engine = prev_engine
        scene.cycles.device = prev_device
        scene.cycles.samples = prev_samples
        scene.view_settings.view_transform = prev_vt

        try:
            bpy.ops.object.select_all(action="DESELECT")
            for o in prev_selected:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active is not None and prev_active.name in bpy.data.objects:
                view_layer.objects.active = prev_active
        except Exception:
            pass

    status = "warning" if warnings else "ok"
    return make_report(
        "lida.retopo.bake.v1",
        status=status,
        warnings=warnings,
        unverified=[
            "baked texture visual fidelity in target VRM/Unity/Unreal shader without human review",
        ],
        atlas_mode=atlas_mode,
        resolution=int(resolution),
        margin_px=int(margin_px),
        maps=list(normalized_maps),
        output_dir=str(out_dir),
        saved_files=saved_files,
        assigned_materials=assigned_materials,
    )
