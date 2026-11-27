# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""V2 parametric anime face landmark estimation (texture+geometry), pure-quad face+eyes+mouth template, and FRONT_Y fitting."""

from __future__ import annotations

import json
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    MAT_EYE_SURFACE,
    MAT_FACE_SKIN,
    MAT_MOUTH_INTERIOR,
    MAT_MOUTH_TONGUE,
    UV_LAYER_NAME,
    VG_EYE_BALL_L,
    VG_EYE_BALL_R,
    VG_EYE_INNER_WALL,
    VG_EYE_LOWER_L,
    VG_EYE_LOWER_R,
    VG_EYE_RIM_L,
    VG_EYE_RIM_R,
    VG_EYE_UPPER_L,
    VG_EYE_UPPER_R,
    VG_JAW_FIXED,
    VG_MOUTH_CAVITY,
    VG_MOUTH_CORNER_L,
    VG_MOUTH_CORNER_R,
    VG_MOUTH_INNER_FOLD,
    VG_MOUTH_LOWER,
    VG_MOUTH_TONGUE,
    VG_MOUTH_UPPER,
    VG_SW_FREE,
    VG_SW_MOUTH_RIM,
    VG_SW_PROTECT,
    make_report,
)
from .math_utils import detect_face_landmarks_from_raster
from .shrinkwrap import apply_controlled_shrinkwrap

GUIDE_COLLECTION = "Lida_Face_Guides"


def _collect_world_verts(mesh_objects: list) -> np.ndarray:
    """Gather all world-space vertex positions from ``mesh_objects``."""
    pts: list[np.ndarray] = []
    for obj in mesh_objects:
        if obj is None or obj.type != "MESH" or len(obj.data.vertices) == 0:
            continue
        mat = np.array(obj.matrix_world, dtype=np.float64)
        local = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)
        hom = np.concatenate([local, np.ones((len(local), 1), dtype=np.float64)], axis=1)
        pts.append((hom @ mat.T)[:, :3])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(pts)


def _front_y_at_xz(
    verts: np.ndarray,
    x_target: float,
    z_target: float,
    rad_x: float,
    rad_z: float,
    default_y: float,
) -> float:
    """Sample front-most (-Y) surface Y near ``(x_target, z_target)``."""
    mask = (np.abs(verts[:, 0] - x_target) <= rad_x) & (np.abs(verts[:, 2] - z_target) <= rad_z)
    if np.any(mask):
        return float(np.percentile(verts[mask, 1], 10.0))
    return default_y


def _sample_front_face_texture(face_objects: list) -> np.ndarray:
    """Sample world (x, y, z, r, g, b, lum) across front-facing triangles via active TEX_IMAGE."""
    barys = (
        (0.34, 0.33, 0.33),
        (0.70, 0.15, 0.15),
        (0.15, 0.70, 0.15),
        (0.15, 0.15, 0.70),
        (0.45, 0.45, 0.10),
        (0.45, 0.10, 0.45),
        (0.10, 0.45, 0.45),
    )
    samples: list[tuple[float, float, float, float, float, float, float]] = []
    for obj in face_objects:
        if obj is None or obj.type != "MESH":
            continue
        me = obj.data
        uv_layer = me.uv_layers.active
        if uv_layer is None or not me.materials:
            continue

        # Cache per-material pixel buffers
        mat_pixels: dict[int, tuple[int, int, np.ndarray] | None] = {}
        for m_idx, mat in enumerate(me.materials):
            if mat is None or getattr(mat, "node_tree", None) is None:
                mat_pixels[m_idx] = None
                continue
            img = next(
                (n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None),
                None,
            )
            if img is None or img.size[0] <= 0 or img.size[1] <= 0:
                mat_pixels[m_idx] = None
                continue
            w, h = int(img.size[0]), int(img.size[1])
            px = np.array(img.pixels[:], dtype=np.float32)
            if px.size != w * h * 4:
                mat_pixels[m_idx] = None
                continue
            mat_pixels[m_idx] = (w, h, px.reshape(h, w, 4))

        uv_data = uv_layer.data
        mw = obj.matrix_world
        rot = mw.to_3x3()
        for poly in me.polygons:
            if len(poly.vertices) < 3:
                continue
            tex = mat_pixels.get(poly.material_index)
            if tex is None:
                continue
            nrm = (rot @ poly.normal).normalized()
            if nrm.y > -0.25:
                continue
            w, h, px = tex
            # Fan-triangulate if quad/poly
            v_ids = list(poly.vertices)
            l_ids = list(poly.loop_indices)
            for k in range(1, len(v_ids) - 1):
                p0 = mw @ me.vertices[v_ids[0]].co
                p1 = mw @ me.vertices[v_ids[k]].co
                p2 = mw @ me.vertices[v_ids[k + 1]].co
                uv0 = Vector(uv_data[l_ids[0]].uv[:])
                uv1 = Vector(uv_data[l_ids[k]].uv[:])
                uv2 = Vector(uv_data[l_ids[k + 1]].uv[:])
                for b0, b1, b2 in barys:
                    co = b0 * p0 + b1 * p1 + b2 * p2
                    uv = b0 * uv0 + b1 * uv1 + b2 * uv2
                    iu = int(min(w - 1, max(0, (uv.x % 1.0) * w)))
                    iv = int(min(h - 1, max(0, (uv.y % 1.0) * h)))
                    r, g, b = float(px[iv, iu, 0]), float(px[iv, iu, 1]), float(px[iv, iu, 2])
                    lum = 0.299 * r + 0.587 * g + 0.114 * b
                    samples.append((float(co.x), float(co.y), float(co.z), r, g, b, lum))

    if not samples:
        return np.zeros((0, 7), dtype=np.float64)
    return np.asarray(samples, dtype=np.float64)


def _rasterize_front_face(
    face_objects: list,
    size: int = 192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Orthographically rasterize front (-Y) face meshes + TEX_IMAGE onto (size, size) grids."""
    bm_all = bmesh.new()
    tris_v: list[tuple[Vector, Vector, Vector]] = []
    tris_uv: list[tuple[Vector, Vector, Vector]] = []
    tris_tex: list[int] = []
    tex_cache: list[tuple[int, int, np.ndarray]] = []
    has_any_tex = False

    try:
        for obj in face_objects:
            if obj is None or obj.type != "MESH" or len(obj.data.polygons) == 0:
                continue
            me = obj.data
            uv_layer = me.uv_layers.active
            mat_map: dict[int, int] = {}
            for mi, mat in enumerate(me.materials):
                img = None
                if mat is not None and getattr(mat, "node_tree", None) is not None:
                    img = next(
                        (n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None),
                        None,
                    )
                if img is not None and img.size[0] > 0 and img.size[1] > 0:
                    w_i, h_i = int(img.size[0]), int(img.size[1])
                    px = np.empty(w_i * h_i * 4, dtype=np.float32)
                    img.pixels.foreach_get(px)
                    tex_cache.append((w_i, h_i, px.reshape(h_i, w_i, 4)))
                    mat_map[mi] = len(tex_cache) - 1
                    has_any_tex = True

            mw = obj.matrix_world
            me.calc_loop_triangles()
            v_map = {v.index: bm_all.verts.new(mw @ v.co) for v in me.vertices}
            bm_all.verts.ensure_lookup_table()
            for lt in me.loop_triangles:
                try:
                    bm_all.faces.new([v_map[i] for i in lt.vertices])
                except ValueError:
                    continue
                p0, p1, p2 = [mw @ me.vertices[i].co for i in lt.vertices]
                if uv_layer is not None:
                    u0, u1, u2 = [Vector(uv_layer.data[li].uv[:]) for li in lt.loops]
                else:
                    u0 = u1 = u2 = Vector((0.0, 0.0))
                tris_v.append((p0, p1, p2))
                tris_uv.append((u0, u1, u2))
                tris_tex.append(mat_map.get(lt.material_index, -1))

        if not tris_v:
            empty = np.zeros((size, size, 3), dtype=np.float64)
            return (
                empty,
                np.full((size, size), np.nan, dtype=np.float64),
                np.zeros((size, size), dtype=bool),
                np.zeros(size, dtype=np.float64),
                np.zeros(size, dtype=np.float64),
                False,
            )

        bm_all.normal_update()
        bvh = BVHTree.FromBMesh(bm_all)
    finally:
        bm_all.free()

    pts = np.asarray([[p.x, p.y, p.z] for tri in tris_v for p in tri], dtype=np.float64)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)

    xs = np.linspace(float(mn[0]), float(mx[0]), size)
    zs = np.linspace(float(mn[2]), float(mx[2]), size)
    rgb = np.zeros((size, size, 3), dtype=np.float64)
    depth = np.full((size, size), np.nan, dtype=np.float64)
    valid = np.zeros((size, size), dtype=bool)

    y_start = float(mn[1]) - 0.15
    max_d = float(mx[1] - mn[1]) + 0.30
    ray_dir = Vector((0.0, 1.0, 0.0))

    for iz, z_v in enumerate(zs):
        fz = float(z_v)
        for ix, x_v in enumerate(xs):
            loc, nrm, idx, _ = bvh.ray_cast(Vector((float(x_v), y_start, fz)), ray_dir, max_d)
            if loc is None or idx is None or idx >= len(tris_v):
                continue
            if nrm is not None and nrm.y > 0.20:
                continue
            valid[iz, ix] = True
            depth[iz, ix] = float(loc.y)
            ti = tris_tex[idx]
            if ti >= 0:
                p0, p1, p2 = tris_v[idx]
                v0 = p1 - p0
                v1 = p2 - p0
                v2 = loc - p0
                d00 = v0.dot(v0)
                d01 = v0.dot(v1)
                d11 = v1.dot(v1)
                d20 = v2.dot(v0)
                d21 = v2.dot(v1)
                denom = d00 * d11 - d01 * d01
                if abs(denom) > 1e-12:
                    bw = (d11 * d20 - d01 * d21) / denom
                    bv = (d00 * d21 - d01 * d20) / denom
                    bu = 1.0 - bw - bv
                else:
                    bu = bv = bw = 1.0 / 3.0
                u0, u1, u2 = tris_uv[idx]
                uv = bu * u0 + bw * u1 + bv * u2
                tw, th, tpx = tex_cache[ti]
                iu = int(min(tw - 1, max(0, (uv.x % 1.0) * tw)))
                iv = int(min(th - 1, max(0, (uv.y % 1.0) * th)))
                rgb[iz, ix] = tpx[iv, iu, :3]

    return rgb, depth, valid, xs, zs, has_any_tex


def estimate_face_landmarks(face_objects: list) -> dict:
    """Estimate anime face landmarks via orthographic 192x192 BVH rasterization + symmetry/contour analysis."""
    verts = _collect_world_verts([o for o in face_objects if o is not None])
    if verts.shape[0] == 0:
        raise ValueError("estimate_face_landmarks requires at least one non-empty face mesh.")

    rgb, depth, valid, xs, zs, has_any_tex = _rasterize_front_face(face_objects, size=192)
    if np.any(valid):
        lm = detect_face_landmarks_from_raster(rgb, depth, valid, xs, zs)
        if not has_any_tex and lm.get("landmark_source") == "raster_geometry":
            lm["landmark_source"] = "geometry_only"
        return lm

    # Fallback if BVH orthographic raster produced zero front hits
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    x_center = float(0.5 * (mn[0] + mx[0]))
    face_width = float(max(mx[0] - mn[0], 1e-4))
    face_height = float(max(mx[2] - mn[2], 1e-4))
    face_depth = float(max(mx[1] - mn[1], 1e-4))
    half_w = 0.5 * face_width
    nose_z = float(mn[2] + 0.42 * face_height)
    nose_y = float(mn[1])
    chin_z = float(mn[2] + 0.14 * face_height)
    chin_y = _front_y_at_xz(verts, x_center, chin_z + 0.03 * face_height, 0.15 * face_width, 0.06 * face_height, float(mn[1] + 0.25 * face_depth))
    forehead_z = float(mx[2])
    forehead_y = _front_y_at_xz(verts, x_center, forehead_z - 0.12 * face_height, 0.22 * face_width, 0.10 * face_height, float(mn[1] + 0.15 * face_depth))
    mouth_z = float(chin_z + 0.50 * (nose_z - chin_z))
    eye_z = float(nose_z + 0.20 * (forehead_z - nose_z))
    eye_rx = float(0.24 * half_w)
    eye_rz = float(0.115 * face_height)
    default_s = [-0.88 + 0.22 * i for i in range(9)]
    return {
        "landmark_source": "geometry_only",
        "chin": [round(x_center, 6), round(chin_y, 6), round(chin_z, 6)],
        "mouth_center": [round(x_center, 6), round(float(nose_y + 0.08 * face_depth), 6), round(mouth_z, 6)],
        "mouth_half_width": round(0.17 * half_w, 6),
        "mouth_corner_dz": 0.0,
        "nose_tip": [round(x_center, 6), round(nose_y, 6), round(nose_z, 6)],
        "eye_l": [round(x_center - 0.46 * half_w, 6), round(float(nose_y + 0.12 * face_depth), 6), round(eye_z, 6)],
        "eye_r": [round(x_center + 0.46 * half_w, 6), round(float(nose_y + 0.12 * face_depth), 6), round(eye_z, 6)],
        "eye_rx": round(eye_rx, 6),
        "eye_rz": round(eye_rz, 6),
        "eye_tilt": 0.0,
        "eye_upper_curve": [round(math.sqrt(max(0.0, 1.0 - s * s)), 4) for s in default_s],
        "eye_lower_curve": [round(-math.sqrt(max(0.0, 1.0 - s * s)), 4) for s in default_s],
        "silhouette_profile": [[round(float(z_p), 6), round(x_center - half_w, 6), round(x_center + half_w, 6)] for z_p in np.linspace(float(mn[2]), forehead_z, 17)],
        "forehead_top": [round(x_center, 6), round(forehead_y, 6), round(forehead_z, 6)],
        "head_center": [round(x_center, 6), round(float(0.5 * (mn[1] + mx[1])), 6), round(float(0.5 * (mn[2] + mx[2])), 6)],
        "face_width": round(face_width, 6),
        "face_height": round(face_height, 6),
        "face_depth": round(face_depth, 6),
        "bbox_min": [round(float(v), 6) for v in mn],
        "bbox_max": [round(float(v), 6) for v in mx],
    }


def _get_or_create_guide_collection(collection_name: str = GUIDE_COLLECTION):
    coll = bpy.data.collections.get(collection_name)
    if coll is None:
        coll = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(coll)
    coll.hide_viewport = False
    coll.hide_render = True
    return coll


def create_or_update_face_guides(landmarks: dict, collection_name: str = GUIDE_COLLECTION) -> dict:
    """Create or update 5 interactive 3D Empty guide pins in Viewport for fine-tuning face landmarks."""
    coll = _get_or_create_guide_collection(collection_name)
    tilt = float(landmarks.get("eye_tilt", 0.0))
    eye_rx = float(landmarks.get("eye_rx", 0.015))
    eye_rz = float(landmarks.get("eye_rz", 0.010))
    mouth_hw = float(landmarks.get("mouth_half_width", 0.014))

    specs = [
        ("Lida_Guide_Eye_L", landmarks["eye_l"], (eye_rx, 0.004, eye_rz), (0.0, tilt, 0.0), "CUBE"),
        ("Lida_Guide_Eye_R", landmarks["eye_r"], (eye_rx, 0.004, eye_rz), (0.0, -tilt, 0.0), "CUBE"),
        ("Lida_Guide_Mouth", landmarks["mouth_center"], (mouth_hw, 0.004, 0.004), (0.0, 0.0, 0.0), "SINGLE_ARROW"),
        ("Lida_Guide_Nose", landmarks["nose_tip"], (0.005, 0.005, 0.005), (0.0, 0.0, 0.0), "PLAIN_AXES"),
        ("Lida_Guide_Chin", landmarks["chin"], (0.008, 0.004, 0.004), (0.0, 0.0, 0.0), "PLAIN_AXES"),
    ]

    created: list[str] = []
    for name, loc, scl, rot, disp in specs:
        obj = bpy.data.objects.get(name)
        if obj is None:
            obj = bpy.data.objects.new(name, None)
            coll.objects.link(obj)
        elif obj.name not in coll.objects:
            coll.objects.link(obj)
        obj.empty_display_type = disp
        obj.empty_display_size = 1.0
        obj.location = (float(loc[0]), float(loc[1]) - 0.004, float(loc[2]))
        obj.scale = scl
        obj.rotation_euler = rot
        obj.hide_render = True
        obj.hide_viewport = False
        created.append(obj.name)

    return {"status": "ok", "collection": coll.name, "guides": created}


def apply_face_guides_to_landmarks(landmarks: dict, collection_name: str = GUIDE_COLLECTION) -> dict:
    """Update a copy of ``landmarks`` from Viewport guide Empty transforms if present."""
    coll = bpy.data.collections.get(collection_name)
    if coll is None:
        return landmarks
    out = json.loads(json.dumps(landmarks, default=list))
    by_name = {o.name: o for o in coll.objects if o is not None}
    if not by_name:
        return out

    el = by_name.get("Lida_Guide_Eye_L")
    er = by_name.get("Lida_Guide_Eye_R")
    gm = by_name.get("Lida_Guide_Mouth")
    gn = by_name.get("Lida_Guide_Nose")
    gc = by_name.get("Lida_Guide_Chin")

    rx_vals: list[float] = []
    rz_vals: list[float] = []
    tilt_vals: list[float] = []
    if el is not None:
        out["eye_l"] = [round(float(el.location.x), 6), round(float(el.location.y) + 0.004, 6), round(float(el.location.z), 6)]
        rx_vals.append(max(0.003, abs(float(el.scale.x))))
        rz_vals.append(max(0.002, abs(float(el.scale.z))))
        tilt_vals.append(float(el.rotation_euler.y))
    if er is not None:
        out["eye_r"] = [round(float(er.location.x), 6), round(float(er.location.y) + 0.004, 6), round(float(er.location.z), 6)]
        rx_vals.append(max(0.003, abs(float(er.scale.x))))
        rz_vals.append(max(0.002, abs(float(er.scale.z))))
        tilt_vals.append(-float(er.rotation_euler.y))
    if rx_vals:
        out["eye_rx"] = round(float(np.mean(rx_vals)), 6)
    if rz_vals:
        out["eye_rz"] = round(float(np.mean(rz_vals)), 6)
    if tilt_vals:
        out["eye_tilt"] = round(max(-0.45, min(0.45, float(np.mean(tilt_vals)))), 6)

    if gm is not None:
        out["mouth_center"] = [round(float(gm.location.x), 6), round(float(gm.location.y) + 0.004, 6), round(float(gm.location.z), 6)]
        out["mouth_half_width"] = round(max(0.003, abs(float(gm.scale.x))), 6)
    if gn is not None:
        out["nose_tip"] = [round(float(gn.location.x), 6), round(float(gn.location.y) + 0.004, 6), round(float(gn.location.z), 6)]
    if gc is not None:
        out["chin"] = [round(float(gc.location.x), 6), round(float(gc.location.y) + 0.004, 6), round(float(gc.location.z), 6)]

    out["landmark_source"] = f"{out.get('landmark_source', 'auto')}+guides"
    return out


def clear_face_guides(collection_name: str = GUIDE_COLLECTION) -> dict:
    """Remove all face guide Empties and their collection."""
    coll = bpy.data.collections.get(collection_name)
    removed = 0
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
            removed += 1
        bpy.data.collections.remove(coll)
    return {"status": "ok", "removed": removed}


def _get_or_create_material(name: str, base_color: tuple[float, float, float, float]):
    """Create or fetch a Principled BSDF material avoiding Blender 5.3 use_nodes deprecation."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    if nt is not None:
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            nt.nodes.clear()
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        bsdf.inputs["Base Color"].default_value = base_color
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.72
    return mat


def _ccw_loop_from_left_corner(c0: int, c1: int, r0: int, r1: int) -> list[tuple[int, int]]:
    """Return 16-vertex (for 6x2) CCW loop starting at left mid-corner (c0, r0+1).

    Order: k=0 left corner -> k=1..W+1 bottom edge -> k=W+2 right corner -> k=W+3..2W+3 top edge.
    """
    coords: list[tuple[int, int]] = []
    for r in range(r0 + 1, r0 - 1, -1):  # (c0, r0+1), (c0, r0)
        coords.append((c0, r))
    for c in range(c0 + 1, c1 + 1):  # (c0+1, r0) .. (c1, r0)
        coords.append((c, r0))
    for r in range(r0 + 1, r1 + 1):  # (c1, r0+1), (c1, r1)
        coords.append((c1, r))
    for c in range(c1 - 1, c0 - 1, -1):  # (c1-1, r1) .. (c0, r1)
        coords.append((c, r1))
    # Remove duplicate (c0, r0+1) only if H>2; for H=2, r goes r0+1..r0, c goes c0+1..c1, r goes r0+1..r1, c goes c1-1..c0 -> exact 2W+4 unique verts!
    return coords


def _surface_y_profile(x: float, z: float, lm: dict) -> float:
    """Evaluate smooth anime head surface depth Y(x, z) matching landmarks."""
    mn = lm["bbox_min"]
    mx = lm["bbox_max"]
    cx = lm["mouth_center"][0]
    half_w = max(0.5 * lm["face_width"], 1e-4)
    z0, z1 = mn[2], mx[2]
    face_h = max(z1 - z0, 1e-4)

    mouth_y = lm["mouth_center"][1]
    nose_y = lm["nose_tip"][1]
    nose_z = lm["nose_tip"][2]
    mouth_z = lm["mouth_center"][2]
    chin_z = lm["chin"][2]
    eye_l = lm["eye_l"]
    eye_r = lm["eye_r"]

    nx = max(-1.0, min(1.0, (x - cx) / half_w))
    depth_span = max(0.55 * lm["face_depth"], 0.032)
    base_y = mouth_y + 0.001 + depth_span * (1.0 - math.sqrt(max(0.0, 1.0 - 0.88 * nx * nx)))

    if z < chin_z:
        t = min(1.0, (chin_z - z) / max(chin_z - z0, 1e-4))
        base_y += 0.015 * (t ** 1.4)

    if z > eye_l[2]:
        t = min(1.0, (z - eye_l[2]) / max(z1 - eye_l[2], 1e-4))
        base_y += 0.008 * (t ** 1.6)

    dx_n = (x - cx) / (0.14 * half_w)
    dz_n = (z - nose_z) / (0.10 * face_h)
    nose_bump = max(0.0, mouth_y - nose_y) * math.exp(-0.5 * (dx_n * dx_n + dz_n * dz_n))
    base_y -= nose_bump

    for ex, ey_z in ((eye_l[0], eye_l[2]), (eye_r[0], eye_r[2])):
        dx_e = (x - ex) / max(lm["eye_rx"], 1e-4)
        dz_e = (z - ey_z) / max(lm["eye_rz"], 1e-4)
        base_y += 0.0012 * math.exp(-0.5 * (dx_e * dx_e + dz_e * dz_e))

    dx_m = (x - cx) / max(lm["mouth_half_width"] * 1.15, 1e-4)
    dz_m = (z - mouth_z) / (0.045 * face_h)
    base_y -= 0.0022 * math.exp(-0.5 * (dx_m * dx_m + dz_m * dz_m))

    return float(base_y)


def _fill_rect_patch_quads(
    bm: bmesh.types.BMesh,
    bnd_verts: list[bmesh.types.BMVert],
    w: int,
    h: int,
    mat_idx: int,
    group_sets: list[set],
) -> list[bmesh.types.BMFace]:
    """Fill a CCW loop starting at left mid-corner (0, 1) of a w x h grid (h=2) with w*h quads."""
    # Reorder bnd_verts from (0,1)-start to (0,0)-start so standard rectangle mapping applies
    shifted = bnd_verts[1:] + bnd_verts[:1]
    grid: dict[tuple[int, int], bmesh.types.BMVert] = {}
    idx = 0
    for i in range(w):
        grid[(i, 0)] = shifted[idx]
        idx += 1
    for j in range(h):
        grid[(w, j)] = shifted[idx]
        idx += 1
    for i in range(w, 0, -1):
        grid[(i, h)] = shifted[idx]
        idx += 1
    for j in range(h, 0, -1):
        grid[(0, j)] = shifted[idx]
        idx += 1

    for j in range(1, h):
        v_frac = j / h
        for i in range(1, w):
            u_frac = i / w
            co = (
                (1.0 - v_frac) * grid[(i, 0)].co
                + v_frac * grid[(i, h)].co
                + (1.0 - u_frac) * grid[(0, j)].co
                + u_frac * grid[(w, j)].co
                - (
                    (1.0 - u_frac) * (1.0 - v_frac) * grid[(0, 0)].co
                    + u_frac * (1.0 - v_frac) * grid[(w, 0)].co
                    + u_frac * v_frac * grid[(w, h)].co
                    + (1.0 - u_frac) * v_frac * grid[(0, h)].co
                )
            )
            nv = bm.verts.new(co)
            grid[(i, j)] = nv
            for gs in group_sets:
                gs.add(nv)

    bm.verts.ensure_lookup_table()
    faces_created: list[bmesh.types.BMFace] = []
    for j in range(h):
        for i in range(w):
            f = bm.faces.new((grid[(i, j)], grid[(i + 1, j)], grid[(i + 1, j + 1)], grid[(i, j + 1)]))
            f.material_index = mat_idx
            faces_created.append(f)
    return faces_created


def _add_quad_eyeball_dome(
    bm: bmesh.types.BMesh,
    center_xyz: tuple[float, float, float],
    rx: float,
    rz: float,
    depth: float,
    mat_idx: int,
    uv_layer,
    uv_box: tuple[float, float, float, float],
    group_sets: list[set],
    landmarks: dict | None = None,
) -> None:
    """Create an independent closed-manifold 100%-quad eyeball dome hugging the face curvature."""
    cx, cy_front, cz = center_xyz
    nx_b, nz_b = 6, 6
    front: dict[tuple[int, int], bmesh.types.BMVert] = {}
    back: dict[tuple[int, int], bmesh.types.BMVert] = {}

    for j in range(nz_b + 1):
        vf = (j / nz_b) * 2.0 - 1.0  # -1..1
        for i in range(nx_b + 1):
            uf = (i / nx_b) * 2.0 - 1.0  # -1..1
            du = uf * math.sqrt(max(0.0, 1.0 - 0.5 * vf * vf))
            dv = vf * math.sqrt(max(0.0, 1.0 - 0.5 * uf * uf))
            r2 = min(1.0, du * du + dv * dv)
            dome_curve = math.sqrt(max(0.0, 1.0 - 0.75 * r2))
            x_p = cx + du * rx
            z_p = cz + dv * rz
            # Follow curved face profile at (x_p, z_p) + 0.0014m offset so zero cliff/gap forms
            surf_y = _surface_y_profile(x_p, z_p, landmarks) if landmarks is not None else cy_front
            y_f = surf_y + 0.0014 + depth * (1.0 - dome_curve) * 0.25
            y_b = surf_y + 0.0014 + depth * 0.90
            vf_v = bm.verts.new((x_p, y_f, z_p))
            vb_v = bm.verts.new((x_p, y_b, z_p))
            front[(i, j)] = vf_v
            back[(i, j)] = vb_v
            for gs in group_sets:
                gs.add(vf_v)
                gs.add(vb_v)

    u0_box, u1_box, v0_box, v1_box = uv_box
    u_mid = 0.5 * (u0_box + u1_box)
    v_mid = 0.5 * (v0_box + v1_box)
    u_span = u1_box - u0_box
    v_span = v1_box - v0_box

    # Front dome occupies top 70% of uv_box; back cap bottom-left; side ring thin strip
    for j in range(nz_b):
        for i in range(nx_b):
            ff = bm.faces.new((front[(i, j)], front[(i + 1, j)], front[(i + 1, j + 1)], front[(i, j + 1)]))
            ff.material_index = mat_idx
            fu0 = u0_box + 0.05 * u_span + 0.90 * u_span * (i / nx_b)
            fu1 = u0_box + 0.05 * u_span + 0.90 * u_span * ((i + 1) / nx_b)
            fv0 = v0_box + 0.28 * v_span + 0.68 * v_span * (j / nz_b)
            fv1 = v0_box + 0.28 * v_span + 0.68 * v_span * ((j + 1) / nz_b)
            for lp, uv in zip(ff.loops, ((fu0, fv0), (fu1, fv0), (fu1, fv1), (fu0, fv1))):
                lp[uv_layer].uv = uv

            # Back face winding reversed (+Y outward)
            fb = bm.faces.new((back[(i, j)], back[(i, j + 1)], back[(i + 1, j + 1)], back[(i + 1, j)]))
            fb.material_index = mat_idx
            bu0 = u0_box + 0.05 * u_span + 0.40 * u_span * (i / nx_b)
            bu1 = u0_box + 0.05 * u_span + 0.40 * u_span * ((i + 1) / nx_b)
            bv0 = v0_box + 0.04 * v_span + 0.16 * v_span * (j / nz_b)
            bv1 = v0_box + 0.04 * v_span + 0.16 * v_span * ((j + 1) / nz_b)
            for lp, uv in zip(fb.loops, ((bu1, bv0), (bu1, bv1), (bu0, bv1), (bu0, bv0))):
                lp[uv_layer].uv = uv

    perim = (
        [(i, 0) for i in range(nx_b)]
        + [(nx_b, j) for j in range(nz_b)]
        + [(i, nz_b) for i in range(nx_b, 0, -1)]
        + [(0, j) for j in range(nz_b, 0, -1)]
    )
    plen = len(perim)
    for k in range(plen):
        a = perim[k]
        b = perim[(k + 1) % plen]
        fs = bm.faces.new((front[a], back[a], back[b], front[b]))
        fs.material_index = mat_idx
        su0 = u_mid + 0.02 * u_span + 0.42 * u_span * (k / plen)
        su1 = u_mid + 0.02 * u_span + 0.42 * u_span * ((k + 1) / plen)
        for lp, uv in zip(fs.loops, ((su0, v0_box + 0.22 * v_span), (su0, v0_box + 0.05 * v_span), (su1, v0_box + 0.05 * v_span), (su1, v0_box + 0.22 * v_span))):
            lp[uv_layer].uv = uv


def build_parametric_anime_face(
    landmarks: dict,
    name: str = "Retopo_Face",
    collection=None,
    mouth_segments: int = 10,
    mouth_rings: int = 3,
    eye_rings: int = 3,
    add_eyeballs: bool = True,
) -> tuple[object, dict]:
    """Build V2 100%-quad anime face with non-degenerate mouth, 3-ring eyes, inner walls, and eyeballs."""
    # Default 6x2 mouth patch -> 16-vertex continuous elliptical loop (0 corner degeneracy)
    mouth_cols = 6 if int(mouth_segments) <= 10 else max(6, ((int(mouth_segments) - 2) // 2) * 2)
    eye_cols = 6
    n_mouth_rings = max(2, int(mouth_rings))
    n_eye_rings = max(2, int(eye_rings))

    half_nx = max(13, (mouth_cols // 2) + 10)
    nx = 2 * half_nx
    nz = 18

    c_mid = half_nx
    mc0, mc1 = c_mid - mouth_cols // 2, c_mid + mouth_cols // 2
    mr0, mr1 = 3, 5

    # Eye patches (6x2 each, cleanly inside cheek/temple cols and disjoint from mouth rows 3..5)
    el_c0, el_c1 = 2, 2 + eye_cols
    er_c0, er_c1 = nx - 2 - eye_cols, nx - 2
    e_r0, e_r1 = 9, 11

    mn = landmarks["bbox_min"]
    mx = landmarks["bbox_max"]
    cx = float(landmarks["mouth_center"][0])
    half_w = max(0.5 * landmarks["face_width"], 1e-4)
    z0, z1 = float(mn[2]), float(mx[2])
    mouth_z = float(landmarks["mouth_center"][2])
    mouth_hw = float(landmarks["mouth_half_width"])
    chin_z = float(landmarks["chin"][2])
    nose_z = float(landmarks["nose_tip"][2])
    eye_lx, eye_lz = float(landmarks["eye_l"][0]), float(landmarks["eye_l"][2])
    eye_rx_c, eye_rz_c = float(landmarks["eye_r"][0]), float(landmarks["eye_r"][2])
    eye_z_avg = 0.5 * (eye_lz + eye_rz_c)
    eye_rx = float(landmarks["eye_rx"])
    eye_rz = float(landmarks["eye_rz"])

    # Row-aware silhouette contour & smooth column flow (eliminates forehead corner ears and cheek steps)
    sil_prof = landmarks.get("silhouette_profile") or []
    if len(sil_prof) >= 2:
        sil_zs = np.array([float(p[0]) for p in sil_prof], dtype=np.float64)
        sil_xls = np.array([float(p[1]) for p in sil_prof], dtype=np.float64)
        sil_xrs = np.array([float(p[2]) for p in sil_prof], dtype=np.float64)
    else:
        sil_zs = None
        sil_xls = None
        sil_xrs = None

    def _row_bounds_x(z_val: float, r_idx: int) -> tuple[float, float]:
        if sil_zs is not None:
            xl_raw = float(np.interp(z_val, sil_zs, sil_xls))
            xr_raw = float(np.interp(z_val, sil_zs, sil_xrs))
            # Keep 2% inset margin from outer silhouette so corners sit strictly on front skin
            xc_r = 0.5 * (xl_raw + xr_raw)
            hw_r = max(0.015, 0.5 * (xr_raw - xl_raw) * 0.96)
            return float(xc_r - hw_r), float(xc_r + hw_r)
        if r_idx < mr0:
            x_taper = 0.44 + 0.56 * (r_idx / mr0)
        elif r_idx > 12:
            x_taper = 1.0 - 0.26 * ((r_idx - 12) / max(nz - 12, 1))
        else:
            x_taper = 0.95
        return float(cx - half_w * x_taper), float(cx + half_w * x_taper)

    def _row_col_x(c: int, r: int, x_min_r: float, x_max_r: float) -> float:
        # Upper (eye) X profile inside smoothed silhouette bounds
        el_l = max(x_min_r + 0.04 * (x_max_r - x_min_r), eye_lx - 1.32 * eye_rx)
        el_r = min(cx - 0.06 * half_w, eye_lx + 1.32 * eye_rx)
        er_l = max(cx + 0.06 * half_w, eye_rx_c - 1.32 * eye_rx)
        er_r = min(x_max_r - 0.04 * (x_max_r - x_min_r), eye_rx_c + 1.32 * eye_rx)
        if el_r <= el_l + 1e-4:
            el_l, el_r = eye_lx - 0.015, eye_lx + 0.015
        if er_r <= er_l + 1e-4:
            er_l, er_r = eye_rx_c - 0.015, eye_rx_c + 0.015

        if c <= el_c0:
            x_up = x_min_r + (c / el_c0) * (el_l - x_min_r)
        elif c <= el_c1:
            x_up = el_l + ((c - el_c0) / eye_cols) * (el_r - el_l)
        elif c <= er_c0:
            x_up = el_r + ((c - el_c1) / (er_c0 - el_c1)) * (er_l - el_r)
        elif c <= er_c1:
            x_up = er_l + ((c - er_c0) / eye_cols) * (er_r - er_l)
        else:
            x_up = er_r + ((c - er_c1) / (nx - er_c1)) * (x_max_r - er_r)

        # Lower (mouth) X profile
        outer_mouth_x = min(0.55 * (cx - x_min_r), 0.55 * (x_max_r - cx), max(1.75 * mouth_hw, 0.28 * half_w))
        if c <= mc0:
            x_lo = x_min_r + (c / mc0) * ((cx - outer_mouth_x) - x_min_r)
        elif c <= mc1:
            x_lo = (cx - outer_mouth_x) + ((c - mc0) / mouth_cols) * (2.0 * outer_mouth_x)
        else:
            x_lo = (cx + outer_mouth_x) + ((c - mc1) / (nx - mc1)) * (x_max_r - (cx + outer_mouth_x))

        # Smooth transition between mouth block (r<=5) and eye block (r>=9)
        if r <= 5:
            return float(x_lo)
        if r >= 9:
            return float(x_up)
        t_mix = (r - 5) / 4.0
        t_smooth = t_mix * t_mix * (3.0 - 2.0 * t_mix)
        return float((1.0 - t_smooth) * x_lo + t_smooth * x_up)

    eye_z_bot_target = min(eye_z_avg - 1.28 * eye_rz, nose_z + 0.015)
    z0_base = max(z0 + 0.015 * (z1 - z0), chin_z - 0.02 * (z1 - z0))
    z5_raw = min(nose_z - 0.05 * max(nose_z - mouth_z, 0.008), mouth_z + 0.52 * max(nose_z - mouth_z, 0.008), eye_z_bot_target - 0.006)
    z3_raw = max(z0_base + 0.004, min(z5_raw - 0.004, mouth_z - 0.50 * max(mouth_z - chin_z, 0.012)))
    z_anchors = {
        0: min(z0_base, z3_raw - 0.004),
        3: z3_raw,
        5: max(z3_raw + 0.004, z5_raw),
        9: max(z5_raw + 0.0048, eye_z_bot_target),
        11: max(eye_z_bot_target + 0.006, eye_z_avg + 1.28 * eye_rz),
        18: max(eye_z_avg + 1.28 * eye_rz + 0.012, z1 - 0.015 * (z1 - z0)),
    }
    # Ensure strictly ascending Z anchors with gentle 1.2mm minimum step per row
    sorted_keys = sorted(z_anchors.keys())
    for k in range(1, len(sorted_keys)):
        k_prev, k_cur = sorted_keys[k - 1], sorted_keys[k]
        min_gap = 0.0012 * (k_cur - k_prev)
        if z_anchors[k_cur] <= z_anchors[k_prev] + min_gap:
            z_anchors[k_cur] = z_anchors[k_prev] + min_gap

    row_z = np.empty(nz + 1, dtype=np.float64)
    for k in range(len(sorted_keys) - 1):
        a, b = sorted_keys[k], sorted_keys[k + 1]
        for r in range(a, b + 1):
            t = (r - a) / (b - a)
            row_z[r] = (1.0 - t) * z_anchors[a] + t * z_anchors[b]

    bm = bmesh.new()
    vg_sets: dict[str, set] = {
        VG_SW_FREE: set(),
        VG_SW_MOUTH_RIM: set(),
        VG_SW_PROTECT: set(),
        VG_MOUTH_UPPER: set(),
        VG_MOUTH_LOWER: set(),
        VG_MOUTH_CORNER_L: set(),
        VG_MOUTH_CORNER_R: set(),
        VG_MOUTH_INNER_FOLD: set(),
        VG_MOUTH_CAVITY: set(),
        VG_MOUTH_TONGUE: set(),
        VG_JAW_FIXED: set(),
        VG_EYE_RIM_L: set(),
        VG_EYE_RIM_R: set(),
        VG_EYE_UPPER_L: set(),
        VG_EYE_LOWER_L: set(),
        VG_EYE_UPPER_R: set(),
        VG_EYE_LOWER_R: set(),
        VG_EYE_INNER_WALL: set(),
        VG_EYE_BALL_L: set(),
        VG_EYE_BALL_R: set(),
    }

    def _is_inside_hole(c: int, r: int) -> bool:
        if (mc0 < c < mc1) and (mr0 < r < mr1):
            return True
        if (el_c0 < c < el_c1) and (e_r0 < r < e_r1):
            return True
        if (er_c0 < c < er_c1) and (e_r0 < r < e_r1):
            return True
        return False

    def _is_fixed_grid_xz(c: int, r: int) -> bool:
        if c in (0, nx, c_mid) or r in (0, nz):
            return True
        if (mc0 - 1 <= c <= mc1 + 1) and (mr0 - 1 <= r <= mr1 + 1):
            return True
        if (el_c0 - 1 <= c <= el_c1 + 1) and (e_r0 - 1 <= r <= e_r1 + 1):
            return True
        if (er_c0 - 1 <= c <= er_c1 + 1) and (e_r0 - 1 <= r <= e_r1 + 1):
            return True
        return False

    # Compute 2D grid (x, z) and relax cheek/forehead grid vertices tangentially
    raw_xz: dict[tuple[int, int], tuple[float, float]] = {}
    for r in range(nz + 1):
        z_r = float(row_z[r])
        x_min_r, x_max_r = _row_bounds_x(z_r, r)
        for c in range(nx + 1):
            if _is_inside_hole(c, r):
                continue
            raw_xz[(c, r)] = (_row_col_x(c, r, x_min_r, x_max_r), z_r)

    for _ in range(15):
        next_xz = dict(raw_xz)
        for (c, r), (cur_x, cur_z) in raw_xz.items():
            if _is_fixed_grid_xz(c, r):
                continue
            nbrs = [
                raw_xz[(c + dc, r + dr)]
                for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if (c + dc, r + dr) in raw_xz
            ]
            if len(nbrs) >= 2:
                mx_n = sum(p[0] for p in nbrs) / len(nbrs)
                mz_n = sum(p[1] for p in nbrs) / len(nbrs)
                # Keep Z rows monotonic while relaxing X smoothly across forehead and cheeks
                next_xz[(c, r)] = (0.65 * cur_x + 0.35 * mx_n, 0.85 * cur_z + 0.15 * mz_n)
        raw_xz = next_xz

    grid_verts: dict[tuple[int, int], bmesh.types.BMVert] = {}
    uv_coords: dict[bmesh.types.BMVert, tuple[float, float]] = {}

    for (c, r), (x, z) in raw_xz.items():
        y = _surface_y_profile(x, z, landmarks)
        v = bm.verts.new((x, y, z))
        grid_verts[(c, r)] = v
        vg_sets[VG_SW_FREE].add(v)
        if r <= 1:
            vg_sets[VG_JAW_FIXED].add(v)
        u_uv = 0.5 + 0.44 * ((x - cx) / half_w)
        v_uv = 0.28 + 0.68 * ((z - z0) / max(z1 - z0, 1e-4))
        uv_coords[v] = (float(u_uv), float(v_uv))

    outer_skin_faces: list[bmesh.types.BMFace] = []
    for r in range(nz):
        for c in range(nx):
            if (mc0 <= c < mc1) and (mr0 <= r < mr1):
                continue
            if (el_c0 <= c < el_c1) and (e_r0 <= r < e_r1):
                continue
            if (er_c0 <= c < er_c1) and (e_r0 <= r < e_r1):
                continue
            f = bm.faces.new(
                (
                    grid_verts[(c, r)],
                    grid_verts[(c + 1, r)],
                    grid_verts[(c + 1, r + 1)],
                    grid_verts[(c, r + 1)],
                )
            )
            f.material_index = 0
            outer_skin_faces.append(f)

    # --- Build Left & Right Eye Concentric Contour-Fitted Loops + Eyelid Inner Wall + Independent Eyeball ---
    eye_wall_faces: list[tuple[bmesh.types.BMFace, int, str]] = []  # (face, ring_step, side)
    eye_uv_boxes = {
        "L": (0.04, 0.20, 0.04, 0.20),
        "R": (0.22, 0.38, 0.04, 0.20),
    }
    eye_tilt = float(landmarks.get("eye_tilt", 0.0))
    cos_tilt = math.cos(eye_tilt)
    sin_tilt = math.sin(eye_tilt)
    curve_s_grid = np.linspace(-0.88, 0.88, 9)
    raw_up_curve = landmarks.get("eye_upper_curve")
    raw_lo_curve = landmarks.get("eye_lower_curve")
    eye_meta_loops: dict[str, Any] = {}

    for side_tag, ec0, ec1, ex_c, ez_c in (
        ("L", el_c0, el_c1, eye_lx, eye_lz),
        ("R", er_c0, er_c1, eye_rx_c, eye_rz_c),
    ):
        e_bnd_cr = _ccw_loop_from_left_corner(ec0, ec1, e_r0, e_r1)
        e_outer_loop = [grid_verts[cr] for cr in e_bnd_cr]
        e_len = len(e_outer_loop)
        e_half = e_len // 2

        box_xs = [v.co.x for v in e_outer_loop]
        box_zs = [v.co.z for v in e_outer_loop]
        box_half_x = max(0.5 * (max(box_xs) - min(box_xs)), 1e-4)
        box_half_z = max(0.5 * (max(box_zs) - min(box_zs)), 1e-4)
        box_cx = 0.5 * (min(box_xs) + max(box_xs))
        box_cz = 0.5 * (min(box_zs) + max(box_zs))

        # Strict interior bounding box from the actual left/right/top/bottom rim vertices (guarantees 0 UV flips)
        x_left_safe = max(e_outer_loop[idx].co.x for idx in (0, 1, e_len - 1)) + 0.0012
        x_right_safe = min(e_outer_loop[idx].co.x for idx in (e_half - 1, e_half, e_half + 1)) - 0.0012
        z_bot_safe = max(e_outer_loop[idx].co.z for idx in range(1, e_half)) + 0.0010
        z_top_safe = min(e_outer_loop[idx].co.z for idx in range(e_half + 1, e_len)) - 0.0010
        if x_right_safe <= x_left_safe + 0.004:
            x_left_safe = box_cx - 0.45 * box_half_x
            x_right_safe = box_cx + 0.45 * box_half_x
        if z_top_safe <= z_bot_safe + 0.004:
            z_bot_safe = box_cz - 0.45 * box_half_z
            z_top_safe = box_cz + 0.45 * box_half_z
        safe_cx = 0.5 * (x_left_safe + x_right_safe)
        safe_cz = 0.5 * (z_bot_safe + z_top_safe)
        safe_hx = 0.5 * (x_right_safe - x_left_safe)
        safe_hz = 0.5 * (z_top_safe - z_bot_safe)

        prev_loop = e_outer_loop
        # 3 concentric almond/detected-contour quad rings (orbital_ring -> eyelid_fold -> eyelid_rim)
        for ring_idx in range(1, n_eye_rings + 1):
            frac = ring_idx / n_eye_rings
            eff_rx = min(eye_rx * (1.06 - 0.06 * frac), safe_hx * 0.96)
            eff_rz = min(eye_rz * (1.06 - 0.06 * frac), safe_hz * 0.96)
            cur_loop: list[bmesh.types.BMVert] = []
            for k in range(e_len):
                theta = math.pi + (k / e_half) * math.pi
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                # Blend detected upper/lower eyelid curve with smooth almond contour
                s_outer = (-cos_t) if side_tag == "L" else cos_t
                if sin_t >= 0.0:
                    if isinstance(raw_up_curve, list) and len(raw_up_curve) == 9:
                        det_z = float(np.interp(s_outer, curve_s_grid, raw_up_curve))
                        almond_z = 0.55 * det_z + 0.45 * (sin_t * (1.0 - 0.14 * abs(cos_t)) + 0.05 * sin_t)
                    else:
                        almond_z = sin_t * (1.0 - 0.16 * abs(cos_t)) + (0.06 * max(0.0, sin_t))
                else:
                    if isinstance(raw_lo_curve, list) and len(raw_lo_curve) == 9:
                        det_z = float(np.interp(s_outer, curve_s_grid, raw_lo_curve))
                        almond_z = 0.55 * det_z + 0.45 * (sin_t * (1.0 - 0.14 * abs(cos_t)))
                    else:
                        almond_z = sin_t * (1.0 - 0.16 * abs(cos_t))

                lx_rel = eff_rx * cos_t
                lz_rel = eff_rz * almond_z
                # Apply bilateral eye tilt (positive eye_tilt = outer corner up)
                if side_tag == "L":
                    rx_rot = cos_tilt * lx_rel + sin_tilt * lz_rel
                    rz_rot = -sin_tilt * lx_rel + cos_tilt * lz_rel
                else:
                    rx_rot = cos_tilt * lx_rel - sin_tilt * lz_rel
                    rz_rot = sin_tilt * lx_rel + cos_tilt * lz_rel
                tx = max(x_left_safe, min(x_right_safe, 0.7 * ex_c + 0.3 * safe_cx + rx_rot))
                tz = max(z_bot_safe, min(z_top_safe, 0.7 * ez_c + 0.3 * safe_cz + rz_rot))

                ox0, oz0 = e_outer_loop[k].co.x, e_outer_loop[k].co.z
                nx_p = (1.0 - frac) * ox0 + frac * tx
                nz_p = (1.0 - frac) * oz0 + frac * tz
                ny_p = _surface_y_profile(nx_p, nz_p, landmarks)
                if ring_idx == n_eye_rings:
                    ny_p -= 0.00015  # subtle eyelid lip without deep cliff
                nv = bm.verts.new((nx_p, ny_p, nz_p))

                if ring_idx == n_eye_rings:
                    rim_vg = VG_EYE_RIM_L if side_tag == "L" else VG_EYE_RIM_R
                    up_vg = VG_EYE_UPPER_L if side_tag == "L" else VG_EYE_UPPER_R
                    lo_vg = VG_EYE_LOWER_L if side_tag == "L" else VG_EYE_LOWER_R
                    vg_sets[rim_vg].add(nv)
                    vg_sets[VG_SW_MOUTH_RIM].add(nv)
                    if 1 <= k < e_half:
                        vg_sets[lo_vg].add(nv)
                    elif e_half < k < e_len:
                        vg_sets[up_vg].add(nv)
                else:
                    vg_sets[VG_SW_FREE].add(nv)

                u_uv = 0.5 + 0.44 * ((nx_p - cx) / half_w)
                v_uv = 0.28 + 0.68 * ((nz_p - z0) / max(z1 - z0, 1e-4))
                uv_coords[nv] = (float(u_uv), float(v_uv))
                cur_loop.append(nv)

            for k in range(e_len):
                kn = (k + 1) % e_len
                f = bm.faces.new((prev_loop[k], prev_loop[kn], cur_loop[kn], cur_loop[k]))
                f.material_index = 0
                outer_skin_faces.append(f)
            prev_loop = cur_loop

        # Shallow 2-ring eyelid thickness inner wall (aligned per-vertex in fit_face_template_to_target)
        rim_loop = prev_loop
        wall_rings_verts: list[list[bmesh.types.BMVert]] = []
        for w_step, (dy_in, expand) in enumerate(((0.0010, 1.015), (0.0020, 1.030)), start=1):
            wall_loop: list[bmesh.types.BMVert] = []
            for k, bv in enumerate(rim_loop):
                nx_p = ex_c + (bv.co.x - ex_c) * expand
                nz_p = ez_c + (bv.co.z - ez_c) * expand
                ny_p = bv.co.y + dy_in
                nv = bm.verts.new((nx_p, ny_p, nz_p))
                vg_sets[VG_EYE_INNER_WALL].add(nv)
                vg_sets[VG_SW_PROTECT].add(nv)
                wall_loop.append(nv)
            for k in range(e_len):
                kn = (k + 1) % e_len
                f = bm.faces.new((prev_loop[k], prev_loop[kn], wall_loop[kn], wall_loop[k]))
                f.material_index = 0
                eye_wall_faces.append((f, w_step, side_tag))
            wall_rings_verts.append(wall_loop)
            prev_loop = wall_loop

        eye_meta_loops[side_tag] = {
            "center": [round(float(ex_c), 6), round(float(ez_c), 6)],
            "rim": rim_loop,
            "walls": wall_rings_verts,
        }

        if add_eyeballs:
            rim_y_mean = float(np.mean([v.co.y for v in rim_loop]))
            ball_vg = VG_EYE_BALL_L if side_tag == "L" else VG_EYE_BALL_R
            _add_quad_eyeball_dome(
                bm,
                center_xyz=(ex_c, rim_y_mean + 0.0014, ez_c),
                rx=eye_rx * 1.10,
                rz=eye_rz * 1.08,
                depth=0.0045,
                mat_idx=3,  # MAT_EYE_SURFACE
                uv_layer=bm.loops.layers.uv.get(UV_LAYER_NAME) or bm.loops.layers.uv.new(UV_LAYER_NAME),
                uv_box=eye_uv_boxes[side_tag],
                group_sets=[vg_sets[ball_vg], vg_sets[VG_SW_PROTECT]],
                landmarks=landmarks,
            )

    # --- Build Mouth Concentric Rings + Zero-Degeneracy Elliptical Slit + 2-Stage Pocket ---
    m_bnd_cr = _ccw_loop_from_left_corner(mc0, mc1, mr0, mr1)
    m_outer_loop = [grid_verts[cr] for cr in m_bnd_cr]
    m_len = len(m_outer_loop)
    m_half = m_len // 2  # For 6x2: m_len=16, m_half=8 -> k=0 left corner, k=1..7 lower, k=8 right corner, k=9..15 upper

    # Assign unique continuous elliptical angle theta_k to EVERY loop vertex k (ZERO corner stacking)
    slit_params: list[tuple[float, float, str]] = []
    for k in range(m_len):
        theta = math.pi + (k / m_half) * math.pi
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        if k == 0:
            role = "corner_l"
        elif k == m_half:
            role = "corner_r"
        elif 1 <= k < m_half:
            role = "lower"
        else:
            role = "upper"
        slit_params.append((cos_t, sin_t, role))

    prev_loop = m_outer_loop
    for ring_idx in range(1, n_mouth_rings + 1):
        is_rim = ring_idx == n_mouth_rings
        is_near_rim = ring_idx >= n_mouth_rings - 1
        frac = ring_idx / n_mouth_rings
        lip_gap = 0.0018 * (1.0 - 0.72 * frac) if not is_rim else 0.00045

        cur_loop: list[bmesh.types.BMVert] = []
        for k, (cos_t, sin_t, role) in enumerate(slit_params):
            ox0, oz0 = m_outer_loop[k].co.x, m_outer_loop[k].co.z
            tx = cx + cos_t * mouth_hw
            tz = mouth_z + sin_t * lip_gap
            nx_p = (1.0 - frac) * ox0 + frac * tx
            nz_p = (1.0 - frac) * oz0 + frac * tz
            ny_p = _surface_y_profile(nx_p, nz_p, landmarks)
            if is_rim:
                ny_p += 0.0004
            nv = bm.verts.new((nx_p, ny_p, nz_p))

            if is_near_rim:
                vg_sets[VG_SW_MOUTH_RIM].add(nv)
                if role == "upper":
                    vg_sets[VG_MOUTH_UPPER].add(nv)
                elif role == "lower":
                    vg_sets[VG_MOUTH_LOWER].add(nv)
                elif role == "corner_l":
                    vg_sets[VG_MOUTH_CORNER_L].add(nv)
                elif role == "corner_r":
                    vg_sets[VG_MOUTH_CORNER_R].add(nv)
            else:
                vg_sets[VG_SW_FREE].add(nv)

            u_uv = 0.5 + 0.44 * ((nx_p - cx) / half_w)
            v_uv = 0.28 + 0.68 * ((nz_p - z0) / max(z1 - z0, 1e-4))
            uv_coords[nv] = (float(u_uv), float(v_uv))
            cur_loop.append(nv)

        for k in range(m_len):
            kn = (k + 1) % m_len
            f = bm.faces.new((prev_loop[k], prev_loop[kn], cur_loop[kn], cur_loop[k]))
            f.material_index = 0
            outer_skin_faces.append(f)
        prev_loop = cur_loop

    # --- Stage 1 Inner Fold (MAT_FACE_SKIN, VG_MOUTH_INNER_FOLD, VG_SW_PROTECT) ---
    fold_depth = 0.004
    fold_faces: list[tuple[bmesh.types.BMFace, int]] = []
    for f_step in (1, 2):
        frac = f_step / 2.0
        cur_loop = []
        for k, (cos_t, sin_t, _) in enumerate(slit_params):
            bv = prev_loop[k]
            nx_p = cx + cos_t * mouth_hw * (0.98 - 0.04 * frac)
            ny_p = bv.co.y + fold_depth * 0.55
            nz_p = mouth_z + sin_t * (0.0006 + 0.0014 * frac)
            nv = bm.verts.new((nx_p, ny_p, nz_p))
            vg_sets[VG_MOUTH_INNER_FOLD].add(nv)
            vg_sets[VG_SW_PROTECT].add(nv)
            cur_loop.append(nv)
        for k in range(m_len):
            kn = (k + 1) % m_len
            f = bm.faces.new((prev_loop[k], prev_loop[kn], cur_loop[kn], cur_loop[k]))
            f.material_index = 0
            fold_faces.append((f, f_step))
        prev_loop = cur_loop

    # --- Stage 2 Dark Oral Cavity (MAT_MOUTH_INTERIOR, VG_MOUTH_CAVITY, VG_SW_PROTECT) ---
    cavity_depth = 0.020
    cav_specs = [
        (0.35, 0.90, 0.0035),
        (0.70, 0.82, 0.0062),
        (1.00, 0.70, 0.0076),
    ]
    cav_loops: list[list[bmesh.types.BMVert]] = []
    cav_faces: list[tuple[bmesh.types.BMFace, int]] = []
    for c_idx, (d_frac, w_scale, z_arch) in enumerate(cav_specs):
        cur_loop = []
        for k, (cos_t, sin_t, _) in enumerate(slit_params):
            nx_p = cx + cos_t * mouth_hw * w_scale
            ny_p = float(landmarks["mouth_center"][1]) + fold_depth + cavity_depth * d_frac
            nz_p = mouth_z + sin_t * z_arch
            nv = bm.verts.new((nx_p, ny_p, nz_p))
            vg_sets[VG_MOUTH_CAVITY].add(nv)
            vg_sets[VG_SW_PROTECT].add(nv)
            cur_loop.append(nv)
        for k in range(m_len):
            kn = (k + 1) % m_len
            f = bm.faces.new((prev_loop[k], prev_loop[kn], cur_loop[kn], cur_loop[k]))
            f.material_index = 1  # MAT_MOUTH_INTERIOR
            cav_faces.append((f, c_idx + 1))
        cav_loops.append(cur_loop)
        prev_loop = cur_loop

    cav_cap_faces = _fill_rect_patch_quads(
        bm,
        prev_loop,
        mouth_cols,
        2,
        mat_idx=1,
        group_sets=[vg_sets[VG_MOUTH_CAVITY], vg_sets[VG_SW_PROTECT]],
    )

    # --- Closed-Manifold 3D Dome Tongue (MAT_MOUTH_TONGUE, VG_MOUTH_TONGUE, VG_SW_PROTECT) ---
    t_nx, t_ny = 4, 3
    t_rx = 0.56 * mouth_hw
    t_y0 = float(landmarks["mouth_center"][1]) + fold_depth + 0.0045
    t_y1 = float(landmarks["mouth_center"][1]) + fold_depth + cavity_depth - 0.003
    t_z_base = mouth_z - 0.0040
    t_z_thick = 0.0026

    t_top: dict[tuple[int, int], bmesh.types.BMVert] = {}
    t_bot: dict[tuple[int, int], bmesh.types.BMVert] = {}
    for j in range(t_ny + 1):
        v_f = j / t_ny
        y_pos = (1.0 - v_f) * t_y0 + v_f * t_y1
        w_taper = 0.72 + 0.28 * math.sin(0.5 * math.pi * min(1.0, 0.35 + 0.65 * v_f))
        for i in range(t_nx + 1):
            u_f = (i / t_nx) * 2.0 - 1.0
            x_pos = cx + u_f * t_rx * w_taper
            dome = max(0.0, 1.0 - u_f * u_f) * math.sin(math.pi * (0.15 + 0.70 * v_f))
            vt = bm.verts.new((x_pos, y_pos, t_z_base + 0.001 + t_z_thick * dome))
            vb = bm.verts.new((x_pos, y_pos, t_z_base - 0.0012 * (0.4 + 0.6 * dome)))
            vg_sets[VG_MOUTH_TONGUE].add(vt)
            vg_sets[VG_MOUTH_TONGUE].add(vb)
            vg_sets[VG_SW_PROTECT].add(vt)
            vg_sets[VG_SW_PROTECT].add(vb)
            t_top[(i, j)] = vt
            t_bot[(i, j)] = vb

    tongue_top_faces: list[bmesh.types.BMFace] = []
    tongue_bot_faces: list[bmesh.types.BMFace] = []
    tongue_side_faces: list[bmesh.types.BMFace] = []
    for j in range(t_ny):
        for i in range(t_nx):
            ft = bm.faces.new((t_top[(i, j)], t_top[(i + 1, j)], t_top[(i + 1, j + 1)], t_top[(i, j + 1)]))
            ft.material_index = 2
            tongue_top_faces.append(ft)
            fb = bm.faces.new((t_bot[(i, j)], t_bot[(i, j + 1)], t_bot[(i + 1, j + 1)], t_bot[(i + 1, j)]))
            fb.material_index = 2
            tongue_bot_faces.append(fb)

    t_perim = (
        [(i, 0) for i in range(t_nx)]
        + [(t_nx, j) for j in range(t_ny)]
        + [(i, t_ny) for i in range(t_nx, 0, -1)]
        + [(0, j) for j in range(t_ny, 0, -1)]
    )
    tp_len = len(t_perim)
    for k in range(tp_len):
        a = t_perim[k]
        b = t_perim[(k + 1) % tp_len]
        fs = bm.faces.new((t_bot[a], t_bot[b], t_top[b], t_top[a]))
        fs.material_index = 2
        tongue_side_faces.append(fs)

    # --- V2 Non-Overlapping Clean UV Layout ---
    # Face surface: [0.04, 0.96] x [0.28, 0.96]
    # L eyeball: [0.04, 0.20] x [0.04, 0.20]
    # R eyeball: [0.22, 0.38] x [0.04, 0.20]
    # Lip fold:  [0.42, 0.62] x [0.04, 0.20]
    # Cavity:    [0.65, 0.81] x [0.04, 0.20]
    # Tongue:    [0.84, 0.96] x [0.04, 0.20]
    uv_layer = bm.loops.layers.uv.get(UV_LAYER_NAME) or bm.loops.layers.uv.new(UV_LAYER_NAME)

    for f in outer_skin_faces:
        for loop in f.loops:
            u, v = uv_coords[loop.vert]
            loop[uv_layer].uv = (min(0.96, max(0.04, u)), min(0.96, max(0.28, v)))

    def _ring_uv_pt(center_u: float, center_v: float, rx: float, ry: float, k_idx: int, total_k: int) -> tuple[float, float]:
        # Starts at angle pi (left corner k=0), goes CCW so ring quads have positive UV area
        ang = math.pi + (k_idx / total_k) * 2.0 * math.pi
        return (center_u + rx * math.cos(ang), center_v + ry * math.sin(ang))

    # Eyelid inner walls placed safely in [0.05, 0.36] / [0.64, 0.95] x [0.22, 0.26] (zero overlap)
    e_wall_radii = [(0.14, 0.018), (0.10, 0.012), (0.06, 0.007)]
    e_len_ref = 2 * eye_cols + 4
    for f_idx, (f, w_step, side_tag) in enumerate(eye_wall_faces):
        k = f_idx % e_len_ref
        kn = (k + 1) % e_len_ref
        cu = 0.20 if side_tag == "L" else 0.80
        r_out = e_wall_radii[w_step - 1]
        r_in = e_wall_radii[w_step]
        uvs_q = [
            _ring_uv_pt(cu, 0.24, r_out[0], r_out[1], k, e_len_ref),
            _ring_uv_pt(cu, 0.24, r_out[0], r_out[1], kn, e_len_ref),
            _ring_uv_pt(cu, 0.24, r_in[0], r_in[1], kn, e_len_ref),
            _ring_uv_pt(cu, 0.24, r_in[0], r_in[1], k, e_len_ref),
        ]
        for loop, uv_val in zip(f.loops, uvs_q):
            loop[uv_layer].uv = uv_val

    # Stage 1 Lip Inner Fold: [0.42, 0.62] x [0.04, 0.20]
    fold_radii = [(0.092, 0.072), (0.070, 0.054), (0.048, 0.036)]
    for f_idx, (f, step) in enumerate(fold_faces):
        k = f_idx % m_len
        kn = (k + 1) % m_len
        r_out = fold_radii[step - 1]
        r_in = fold_radii[step]
        uvs_q = [
            _ring_uv_pt(0.52, 0.12, r_out[0], r_out[1], k, m_len),
            _ring_uv_pt(0.52, 0.12, r_out[0], r_out[1], kn, m_len),
            _ring_uv_pt(0.52, 0.12, r_in[0], r_in[1], kn, m_len),
            _ring_uv_pt(0.52, 0.12, r_in[0], r_in[1], k, m_len),
        ]
        for loop, uv_val in zip(f.loops, uvs_q):
            loop[uv_layer].uv = uv_val

    # Stage 2 Oral Cavity: [0.65, 0.81] x [0.04, 0.20]
    cav_radii = [(0.075, 0.072), (0.058, 0.055), (0.042, 0.040), (0.026, 0.024)]
    for f_idx, (f, c_step) in enumerate(cav_faces):
        k = f_idx % m_len
        kn = (k + 1) % m_len
        r_out = cav_radii[c_step - 1]
        r_in = cav_radii[c_step]
        uvs_q = [
            _ring_uv_pt(0.73, 0.12, r_out[0], r_out[1], k, m_len),
            _ring_uv_pt(0.73, 0.12, r_out[0], r_out[1], kn, m_len),
            _ring_uv_pt(0.73, 0.12, r_in[0], r_in[1], kn, m_len),
            _ring_uv_pt(0.73, 0.12, r_in[0], r_in[1], k, m_len),
        ]
        for loop, uv_val in zip(f.loops, uvs_q):
            loop[uv_layer].uv = uv_val

    cav_cap_vert_uv: dict[bmesh.types.BMVert, tuple[float, float]] = {}
    last_cav = cav_loops[-1]
    for k, v in enumerate(last_cav):
        cav_cap_vert_uv[v] = _ring_uv_pt(0.73, 0.12, cav_radii[-1][0], cav_radii[-1][1], k, m_len)
    for f in cav_cap_faces:
        for loop in f.loops:
            if loop.vert in cav_cap_vert_uv:
                loop[uv_layer].uv = cav_cap_vert_uv[loop.vert]
            else:
                frac_x = (loop.vert.co.x - cx) / max(mouth_hw * 0.70, 1e-4)
                loop[uv_layer].uv = (0.73 + 0.018 * frac_x, 0.12)

    # Tongue: [0.84, 0.96] x [0.04, 0.20]
    for j in range(t_ny):
        for i in range(t_nx):
            idx_q = j * t_nx + i
            ft = tongue_top_faces[idx_q]
            u0 = 0.845 + 0.11 * (i / t_nx)
            u1 = 0.845 + 0.11 * ((i + 1) / t_nx)
            v0 = 0.13 + 0.065 * (j / t_ny)
            v1 = 0.13 + 0.065 * ((j + 1) / t_ny)
            for loop, uv_val in zip(ft.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                loop[uv_layer].uv = uv_val

            fb = tongue_bot_faces[idx_q]
            vb0 = 0.045 + 0.055 * (j / t_ny)
            vb1 = 0.045 + 0.055 * ((j + 1) / t_ny)
            for loop, uv_val in zip(fb.loops, ((u1, vb0), (u1, vb1), (u0, vb1), (u0, vb0))):
                loop[uv_layer].uv = uv_val

    for k, fs in enumerate(tongue_side_faces):
        u0 = 0.845 + 0.11 * (k / tp_len)
        u1 = 0.845 + 0.11 * ((k + 1) / tp_len)
        for loop, uv_val in zip(fs.loops, ((u0, 0.105), (u1, 0.105), (u1, 0.122), (u0, 0.122))):
            loop[uv_layer].uv = uv_val

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.normal_update()

    bm_vert_to_idx = {v: v.index for v in bm.verts}
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    # Exact V2 material order: [Face_Skin, Mouth_Interior, Mouth_Tongue, Eye_Surface]
    me.materials.append(_get_or_create_material(MAT_FACE_SKIN, (0.85, 0.72, 0.68, 1.0)))
    me.materials.append(_get_or_create_material(MAT_MOUTH_INTERIOR, (0.16, 0.05, 0.06, 1.0)))
    me.materials.append(_get_or_create_material(MAT_MOUTH_TONGUE, (0.72, 0.36, 0.38, 1.0)))
    if add_eyeballs:
        me.materials.append(_get_or_create_material(MAT_EYE_SURFACE, (0.92, 0.92, 0.95, 1.0)))

    obj = bpy.data.objects.new(name, me)
    obj["lida_category"] = "face"
    eye_ring_map_idx = {}
    for s_tag, em in eye_meta_loops.items():
        eye_ring_map_idx[s_tag] = {
            "center": em["center"],
            "rim": [bm_vert_to_idx[v] for v in em["rim"] if v in bm_vert_to_idx],
            "walls": [[bm_vert_to_idx[v] for v in w_ring if v in bm_vert_to_idx] for w_ring in em["walls"]],
        }
    obj["lida_eye_wall_meta"] = json.dumps(eye_ring_map_idx)
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(obj)

    obj.shape_key_add(name="Basis", from_mix=False)

    for vg_name, v_set in vg_sets.items():
        vg = obj.vertex_groups.new(name=vg_name)
        indices = sorted(bm_vert_to_idx[v] for v in v_set if v in bm_vert_to_idx)
        if indices:
            vg.add(indices, 1.0, "REPLACE")

    for poly in me.polygons:
        poly.use_smooth = True

    tri_c = sum(1 for p in me.polygons if len(p.vertices) == 3)
    quad_c = sum(1 for p in me.polygons if len(p.vertices) == 4)
    ngon_c = len(me.polygons) - tri_c - quad_c

    report = make_report(
        "lida_retopo_bake.face_template.v2",
        status="ok" if (tri_c == 0 and ngon_c == 0) else "warning",
        object_name=obj.name,
        verts=len(me.vertices),
        faces=len(me.polygons),
        tri_count=tri_c,
        quad_count=quad_c,
        ngon_count=ngon_c,
        mouth_loop_verts=m_len,
        mouth_rings=n_mouth_rings,
        eye_rings=n_eye_rings,
        add_eyeballs=bool(add_eyeballs),
        vertex_groups=[vg.name for vg in obj.vertex_groups],
        materials=[m.name for m in me.materials],
    )
    return obj, report


def _group_vertex_indices(mesh_obj, group_name: str) -> list[int]:
    """Return vertex indices belonging to ``group_name``."""
    vg = mesh_obj.vertex_groups.get(group_name)
    if vg is None:
        return []
    g_idx = vg.index
    return [i for i, v in enumerate(mesh_obj.data.vertices) if any(g.group == g_idx for g in v.groups)]


def fit_face_template_to_target(
    face_obj,
    target_objects: list,
    landmarks: dict,
    shrinkwrap_iterations: int = 2,
) -> dict:
    """Fit ``face_obj`` onto ``target_objects`` using FRONT_Y mode and align inner pockets/eyeballs."""
    me = face_obj.data
    mouth_rim_idx = _group_vertex_indices(face_obj, VG_SW_MOUTH_RIM)
    eye_l_idx = _group_vertex_indices(face_obj, VG_EYE_RIM_L)
    eye_r_idx = _group_vertex_indices(face_obj, VG_EYE_RIM_R)
    mouth_rim_only = [i for i in mouth_rim_idx if i not in set(eye_l_idx) and i not in set(eye_r_idx)]

    def _mean_pos(indices: list[int]) -> np.ndarray:
        return np.mean([me.vertices[i].co[:] for i in indices], axis=0) if indices else np.zeros(3)

    before_mouth = _mean_pos(mouth_rim_only)
    before_eye_l = _mean_pos(eye_l_idx)
    before_eye_r = _mean_pos(eye_r_idx)

    sw_report = apply_controlled_shrinkwrap(
        face_obj,
        target_objects,
        protect_group=VG_SW_PROTECT,
        rim_group=VG_SW_MOUTH_RIM,
        max_distance=0.025,
        smooth_iterations=max(1, int(shrinkwrap_iterations)),
        spike_threshold=0.012,
        mode="FRONT_Y",
    )

    # Gentle Y-only smoothing on eye & mouth rim loops so rim contours hug surface smoothly without XZ drift
    edge_nbrs: dict[int, list[int]] = {}
    for edge in me.edges:
        a, b = int(edge.vertices[0]), int(edge.vertices[1])
        edge_nbrs.setdefault(a, []).append(b)
        edge_nbrs.setdefault(b, []).append(a)
    for rim_group_ids in (eye_l_idx, eye_r_idx, mouth_rim_only):
        rim_set = set(rim_group_ids)
        if not rim_set:
            continue
        for _ in range(2):
            new_ys: dict[int, float] = {}
            for vi in rim_group_ids:
                nbr_r = [ni for ni in edge_nbrs.get(vi, []) if ni in rim_set]
                if len(nbr_r) >= 2:
                    mean_y = sum(float(me.vertices[ni].co.y) for ni in nbr_r) / len(nbr_r)
                    new_ys[vi] = 0.72 * float(me.vertices[vi].co.y) + 0.28 * mean_y
            for vi, ny_v in new_ys.items():
                me.vertices[vi].co.y = ny_v
                if me.shape_keys and me.shape_keys.key_blocks:
                    me.shape_keys.key_blocks[0].data[vi].co.y = ny_v

    # Translate mouth interior & eyeball domes to follow fitted rims
    mouth_shift = _mean_pos(mouth_rim_only) - before_mouth if mouth_rim_only else np.zeros(3)
    eye_l_shift = _mean_pos(eye_l_idx) - before_eye_l if eye_l_idx else np.zeros(3)
    eye_r_shift = _mean_pos(eye_r_idx) - before_eye_r if eye_r_idx else np.zeros(3)

    shift_groups = [
        (VG_MOUTH_INNER_FOLD, mouth_shift),
        (VG_MOUTH_CAVITY, mouth_shift),
        (VG_MOUTH_TONGUE, mouth_shift),
        (VG_EYE_BALL_L, eye_l_shift),
        (VG_EYE_BALL_R, eye_r_shift),
    ]
    for vg_name, s_np in shift_groups:
        if np.linalg.norm(s_np) <= 1e-7:
            continue
        s_vec = Vector(s_np.tolist())
        for i in _group_vertex_indices(face_obj, vg_name):
            me.vertices[i].co = me.vertices[i].co + s_vec
            if me.shape_keys and me.shape_keys.key_blocks:
                me.shape_keys.key_blocks[0].data[i].co = me.vertices[i].co

    # Align eyelid inner wall rings per-vertex behind the fitted eyelid rim curve
    from .mouth_topology import _outer_surface_bvh_from_coords
    from .shrinkwrap import _build_combined_bvh

    tgt_bvh = _build_combined_bvh(target_objects)
    wall_idx = _group_vertex_indices(face_obj, VG_EYE_INNER_WALL)
    raw_wall_meta = face_obj.get("lida_eye_wall_meta")
    aligned_wall_ok = False
    if isinstance(raw_wall_meta, str) and raw_wall_meta:
        try:
            wall_meta = json.loads(raw_wall_meta)
            for s_tag, em in wall_meta.items():
                rim_ids = em.get("rim", [])
                walls = em.get("walls", [])
                if not rim_ids or not walls:
                    continue
                ex_c_f = float(np.mean([me.vertices[ri].co.x for ri in rim_ids]))
                ez_c_f = float(np.mean([me.vertices[ri].co.z for ri in rim_ids]))
                for w_step, (dy_in, expand) in enumerate(((0.0010, 1.015), (0.0020, 1.030))):
                    if w_step >= len(walls) or len(walls[w_step]) != len(rim_ids):
                        continue
                    for ri, wi in zip(rim_ids, walls[w_step]):
                        r_co = me.vertices[ri].co
                        me.vertices[wi].co = Vector((
                            ex_c_f + (r_co.x - ex_c_f) * expand,
                            r_co.y + dy_in,
                            ez_c_f + (r_co.z - ez_c_f) * expand,
                        ))
                        if me.shape_keys and me.shape_keys.key_blocks:
                            me.shape_keys.key_blocks[0].data[wi].co = me.vertices[wi].co
            aligned_wall_ok = True
        except Exception:
            aligned_wall_ok = False

    if not aligned_wall_ok:
        cx_loc = float(landmarks["mouth_center"][0])
        for i in wall_idx:
            s_vec = Vector((eye_l_shift if me.vertices[i].co.x < cx_loc else eye_r_shift).tolist())
            me.vertices[i].co = me.vertices[i].co + s_vec
            if me.shape_keys and me.shape_keys.key_blocks:
                me.shape_keys.key_blocks[0].data[i].co = me.vertices[i].co

    interior_excl = set(
        wall_idx
        + _group_vertex_indices(face_obj, VG_EYE_BALL_L)
        + _group_vertex_indices(face_obj, VG_EYE_BALL_R)
        + _group_vertex_indices(face_obj, VG_MOUTH_INNER_FOLD)
        + _group_vertex_indices(face_obj, VG_MOUTH_CAVITY)
        + _group_vertex_indices(face_obj, VG_MOUTH_TONGUE)
    )
    basis_coords = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    own_skin_bvh = _outer_surface_bvh_from_coords(me, basis_coords, interior_excl)

    for rim_idx, ball_vg in ((eye_l_idx, VG_EYE_BALL_L), (eye_r_idx, VG_EYE_BALL_R)):
        ball_idx = _group_vertex_indices(face_obj, ball_vg)
        if not ball_idx:
            continue
        col_groups: dict[tuple[int, int], list[int]] = {}
        for i in ball_idx:
            co = me.vertices[i].co
            key_xz = (round(float(co.x) * 1e5), round(float(co.z) * 1e5))
            col_groups.setdefault(key_xz, []).append(i)

        col_items = sorted(col_groups.items())
        # First pass: project front vertices onto target (+0.0015m behind skin)
        front_map: dict[tuple[int, int], tuple[int, list[int], float]] = {}
        for key_xz, pair_idx in col_items:
            pair_sorted = sorted(pair_idx, key=lambda idx: me.vertices[idx].co.y)
            front_i = pair_sorted[0]
            co = me.vertices[front_i].co
            target_front_y = float(co.y)
            if tgt_bvh is not None:
                h_loc, _, _, _ = tgt_bvh.ray_cast(
                    Vector((co.x, co.y - 0.03, co.z)), Vector((0.0, 1.0, 0.0)), 0.08
                )
                if h_loc is not None:
                    target_front_y = float(h_loc.y) + 0.0016
            elif rim_idx:
                nearest_r = min(
                    rim_idx,
                    key=lambda ri: (me.vertices[ri].co.x - co.x) ** 2 + (me.vertices[ri].co.z - co.z) ** 2,
                )
                target_front_y = float(me.vertices[nearest_r].co.y) + 0.0016
            front_map[key_xz] = (front_i, pair_sorted, target_front_y)

        # Second pass: smooth eyeball front Y across neighbor dome vertices for clean spherical surface
        front_set = {vals[0] for vals in front_map.values()}
        y_vals = {fi: vals[2] for fi, vals in ((v[0], v) for v in front_map.values())}
        for _ in range(3):
            y_next = dict(y_vals)
            for fi, cur_y in y_vals.items():
                nbrs_b = [ni for ni in edge_nbrs.get(fi, []) if ni in front_set]
                if len(nbrs_b) >= 2:
                    y_next[fi] = 0.55 * cur_y + 0.45 * (sum(y_vals[ni] for ni in nbrs_b) / len(nbrs_b))
            y_vals = y_next

        # Third pass: enforce strict clearance behind own outer eyelid skin & preserve dome thickness
        for key_xz, (front_i, pair_sorted, _) in front_map.items():
            co = me.vertices[front_i].co
            target_front_y = y_vals[front_i]
            if own_skin_bvh is not None:
                s_loc, _, _, _ = own_skin_bvh.ray_cast(
                    Vector((co.x, -0.10, co.z)), Vector((0.0, 1.0, 0.0)), 0.20
                )
                if s_loc is not None:
                    skin_back_y = float(s_loc.y) + 0.0018
                    target_front_y = max(target_front_y, skin_back_y)

            orig_front_y = float(me.vertices[front_i].co.y)
            me.vertices[front_i].co.y = target_front_y
            if me.shape_keys and me.shape_keys.key_blocks:
                me.shape_keys.key_blocks[0].data[front_i].co = me.vertices[front_i].co
            for back_i in pair_sorted[1:]:
                thickness = max(0.0035, float(me.vertices[back_i].co.y) - orig_front_y)
                me.vertices[back_i].co.y = target_front_y + thickness
                if me.shape_keys and me.shape_keys.key_blocks:
                    me.shape_keys.key_blocks[0].data[back_i].co = me.vertices[back_i].co

    me.update()
    return make_report(
        "lida_retopo_bake.face_fit.v2",
        status=sw_report.get("status", "ok"),
        warnings=sw_report.get("warnings", []),
        object_name=face_obj.name,
        shrinkwrap=sw_report,
        landmarks=landmarks,
    )


__all__ = [
    "GUIDE_COLLECTION",
    "estimate_face_landmarks",
    "create_or_update_face_guides",
    "apply_face_guides_to_landmarks",
    "clear_face_guides",
    "build_parametric_anime_face",
    "fit_face_template_to_target",
]
