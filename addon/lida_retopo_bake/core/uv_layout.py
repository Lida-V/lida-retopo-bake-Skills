# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Clean shell-preserving seam marking, UV unwrapping, BY_PART/TWO/SINGLE atlas packing, UV audit & checker."""

from __future__ import annotations

from collections import deque
import json
import math
from typing import Iterable

import bpy
import bmesh
import numpy as np
from mathutils import Vector

from . import (
    MAT_FACE_SKIN,
    MAT_MOUTH_INTERIOR,
    MAT_MOUTH_TONGUE,
    UV_LAYER_NAME,
    VG_MOUTH_CAVITY,
    VG_MOUTH_TONGUE,
    VG_UV_PREUNWRAPPED,
    make_report,
)
from . import math_utils


_CHECKER_IMAGE_NAME = "Lida_UV_Checker"
_CHECKER_MAT_NAME = "Lida_UV_Checker_Mat"
_CHECKER_BACKUP_PROP = "lida_uv_checker_backup"
_VG_PREUNWRAPPED = VG_UV_PREUNWRAPPED

ATLAS_MODES = ("BY_PART_ATLAS", "TWO_ATLAS", "SINGLE_ATLAS")


def _ensure_node_tree(mat: bpy.types.Material):
    """Return mat.node_tree without triggering Blender 5.3 use_nodes deprecation."""
    tree = mat.node_tree
    if tree is None:
        mat.use_nodes = True
        tree = mat.node_tree
    return tree


def _ensure_uv_layer(mesh: bpy.types.Mesh, name: str = UV_LAYER_NAME) -> bpy.types.MeshUVLoopLayer:
    uv_layer = mesh.uv_layers.get(name)
    if uv_layer is None:
        if len(mesh.uv_layers) > 0:
            uv_layer = mesh.uv_layers[0]
            uv_layer.name = name
        else:
            uv_layer = mesh.uv_layers.new(name=name)
    mesh.uv_layers.active = uv_layer
    uv_layer.active_render = True
    return uv_layer


def _is_face_obj(obj: bpy.types.Object, category: str | None = None) -> bool:
    if category == "face" or obj.get("lida_category") == "face":
        return True
    if any(s.material and s.material.name == MAT_FACE_SKIN for s in obj.material_slots):
        return True
    name_l = obj.name.lower()
    return "face" in name_l and "hair" not in name_l


def _get_category(obj: bpy.types.Object, explicit_cat: str | None = None) -> str:
    if explicit_cat:
        return explicit_cat
    cat = obj.get("lida_category")
    if isinstance(cat, str) and cat:
        return cat
    name_l = obj.name.lower()
    for key in ("face", "hair", "body_skin", "clothes", "shoes_socks", "accessories"):
        if key in name_l:
            return key
    if "body" in name_l:
        return "body_skin"
    if "shoe" in name_l or "sock" in name_l:
        return "shoes_socks"
    return "clothes"


def _flatten_retopo_objects(retopo_objects: dict) -> list[tuple[str, bpy.types.Object]]:
    """Normalize dict[str, Object | list[Object]] into ordered (category, Object) pairs."""
    items: list[tuple[str, bpy.types.Object]] = []
    for cat, val in retopo_objects.items():
        if val is None or cat == "debris":
            continue
        if isinstance(val, (list, tuple)):
            for obj in val:
                if obj is not None and getattr(obj, "type", None) == "MESH":
                    items.append((cat, obj))
        elif getattr(val, "type", None) == "MESH":
            items.append((cat, val))
    return items


def _get_preunwrapped_poly_set(obj: bpy.types.Object) -> set[int]:
    """Return polygon indices belonging to pre-unwrapped structured tubes."""
    mesh = obj.data
    vg = obj.vertex_groups.get(_VG_PREUNWRAPPED)
    if vg is not None:
        vg_idx = vg.index
        pre_verts: set[int] = set()
        for v in mesh.vertices:
            for g in v.groups:
                if g.group == vg_idx and g.weight > 0.5:
                    pre_verts.add(v.index)
                    break
        if pre_verts:
            return {p.index for p in mesh.polygons if all(vi in pre_verts for vi in p.vertices)}
    if obj.get("lida_uv_preunwrapped"):
        return {p.index for p in mesh.polygons}
    return set()


def _connected_face_components(bm: bmesh.types.BMesh, allowed_indices: set[int] | None = None) -> list[list[bmesh.types.BMFace]]:
    """Return connected face shells in bmesh (optionally restricted to allowed_indices)."""
    visited: set[int] = set()
    components: list[list[bmesh.types.BMFace]] = []
    for face in bm.faces:
        if allowed_indices is not None and face.index not in allowed_indices:
            continue
        if face.index in visited:
            continue
        stack = [face]
        comp: list[bmesh.types.BMFace] = []
        visited.add(face.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for edge in cur.edges:
                for lf in edge.link_faces:
                    if lf.index not in visited and (allowed_indices is None or lf.index in allowed_indices):
                        visited.add(lf.index)
                        stack.append(lf)
        components.append(comp)
    return components


def _boundary_edge_loops(comp_edges: set[bmesh.types.BMEdge]) -> list[list[bmesh.types.BMVert]]:
    """Trace distinct boundary vertex loops on an open shell."""
    b_edges = [e for e in comp_edges if e.is_boundary or len([f for f in e.link_faces]) == 1]
    if not b_edges:
        return []
    adj: dict[bmesh.types.BMVert, list[bmesh.types.BMVert]] = {}
    for e in b_edges:
        v0, v1 = e.verts[0], e.verts[1]
        adj.setdefault(v0, []).append(v1)
        adj.setdefault(v1, []).append(v0)

    visited: set[bmesh.types.BMVert] = set()
    loops: list[list[bmesh.types.BMVert]] = []
    for start in adj:
        if start in visited:
            continue
        loop: list[bmesh.types.BMVert] = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            loop.append(cur)
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        loops.append(loop)
    return loops


def _mark_bfs_seam_between_sets(
    start_verts: set[bmesh.types.BMVert],
    goal_verts: set[bmesh.types.BMVert],
    comp_edges: set[bmesh.types.BMEdge],
    comp_center: Vector,
) -> int:
    """Find a continuous seam path (BFS biased toward +Y back) connecting two vertex sets."""
    if not start_verts or not goal_verts:
        return 0
    # Start from the most +Y back vertex in start_verts
    src = max(start_verts, key=lambda v: (v.co.y - comp_center.y, -abs(v.co.x - comp_center.x)))

    adj: dict[bmesh.types.BMVert, list[tuple[bmesh.types.BMVert, bmesh.types.BMEdge]]] = {}
    for e in comp_edges:
        if e.is_boundary:
            continue
        v0, v1 = e.verts[0], e.verts[1]
        adj.setdefault(v0, []).append((v1, e))
        adj.setdefault(v1, []).append((v0, e))

    # Sort neighbor traversal to favor +Y back side so seam stays on the back
    for v in adj:
        adj[v].sort(key=lambda item: item[0].co.y, reverse=True)

    parent: dict[bmesh.types.BMVert, tuple[bmesh.types.BMVert | None, bmesh.types.BMEdge | None]] = {src: (None, None)}
    q = deque([src])
    hit: bmesh.types.BMVert | None = None
    while q:
        cur = q.popleft()
        if cur in goal_verts and cur != src:
            hit = cur
            break
        for nxt, edge in adj.get(cur, ()):
            if nxt not in parent:
                parent[nxt] = (cur, edge)
                q.append(nxt)

    if hit is None:
        return 0
    marked = 0
    cur = hit
    while cur is not None:
        prev_v, edge = parent[cur]
        if edge is not None and not edge.seam:
            edge.seam = True
            marked += 1
        cur = prev_v
    return marked


def _split_shell_into_normal_halves(
    comp_faces: list[bmesh.types.BMFace],
    comp_edges: set[bmesh.types.BMEdge],
    split_axis: Vector,
) -> int:
    """Split a closed or deeply folded shell into 2 smooth normal-hemisphere islands."""
    face_set = set(comp_faces)
    side: dict[int, int] = {}
    for f in comp_faces:
        side[f.index] = 1 if f.normal.dot(split_axis) >= 0.0 else -1

    # Smooth isolated 1-2 face normal pockets so shells split cleanly into 2 large islands
    for _ in range(3):
        new_side = dict(side)
        for f in comp_faces:
            nbr_sides = [
                side[lf.index]
                for e in f.edges
                for lf in e.link_faces
                if lf in face_set and lf.index != f.index
            ]
            if not nbr_sides:
                continue
            same = sum(1 for s in nbr_sides if s == side[f.index])
            if same == 0 or (len(nbr_sides) >= 3 and same <= 1):
                new_side[f.index] = -side[f.index]
        side = new_side

    marked = 0
    for e in comp_edges:
        linked = [lf for lf in e.link_faces if lf in face_set]
        if len(linked) == 2 and side[linked[0].index] != side[linked[1].index]:
            if not e.seam:
                e.seam = True
                marked += 1
    return marked


def _mark_shell_clean_seams(
    comp_faces: list[bmesh.types.BMFace],
    angle_limit_rad: float,
    mark_sharp: bool,
) -> int:
    """Mark clean seams on a single connected shell without fragmenting into tiny pieces."""
    face_set = set(comp_faces)
    comp_edges = {e for f in comp_faces for e in f.edges}
    comp_verts = {v for f in comp_faces for v in f.verts}
    if not comp_edges:
        return 0

    xs = [v.co.x for v in comp_verts]
    ys = [v.co.y for v in comp_verts]
    zs = [v.co.z for v in comp_verts]
    span = Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    comp_center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))

    marked = 0
    b_loops = _boundary_edge_loops(comp_edges)

    if len(b_loops) >= 2:
        # Open cylindrical/tubular shell (open at >=2 ends): connect boundary loops with 1 +Y back BFS seam
        base_set = set(b_loops[0])
        for other_loop in b_loops[1:]:
            marked += _mark_bfs_seam_between_sets(base_set, set(other_loop), comp_edges, comp_center)
    elif len(b_loops) == 0:
        # Closed shell: split along thinnest/front-back normal hemisphere to get 2 clean islands
        if span.z < 0.35 * max(span.x, span.y, 1e-6):
            split_axis = Vector((0.0, 0.0, 1.0))
        elif span.x < 0.35 * max(span.y, span.z, 1e-6):
            split_axis = Vector((1.0, 0.0, 0.0))
        else:
            split_axis = Vector((0.0, 1.0, 0.0))
        marked += _split_shell_into_normal_halves(comp_faces, comp_edges, split_axis)

        # If hemisphere split still left 0 seams (e.g., all normals aligned), use BFS pole-to-pole cut
        if marked == 0:
            if span.z >= span.x and span.z >= span.y:
                key_fn = lambda v: v.co.z
            elif span.x >= span.y:
                key_fn = lambda v: v.co.x
            else:
                key_fn = lambda v: v.co.y
            vmin = min(comp_verts, key=key_fn)
            vmax = max(comp_verts, key=key_fn)
            marked += _mark_bfs_seam_between_sets({vmin}, {vmax}, comp_edges, comp_center)

    # Optional sharp-angle seams only for genuinely hard mechanical corners (disabled on organic hair)
    if mark_sharp:
        for e in comp_edges:
            linked = [lf for lf in e.link_faces if lf in face_set]
            if len(linked) == 2:
                ang = linked[0].normal.angle(linked[1].normal, 0.0)
                if ang >= angle_limit_rad and not e.seam:
                    e.seam = True
                    marked += 1

    return marked


def mark_clean_seams(
    mesh_obj: bpy.types.Object,
    category: str = "clothes",
    angle_limit_deg: float = 65.0,
) -> dict:
    """Mark clean UV seams on non-face meshes while preserving face & structured-tube UVs."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        return make_report(
            "lida.retopo.uv_seams.v1",
            status="error",
            warnings=["mesh_obj must be a valid MESH object"],
            object=getattr(mesh_obj, "name", None),
            category=category,
            seams_marked=0,
        )

    mesh = mesh_obj.data
    _ensure_uv_layer(mesh, UV_LAYER_NAME)

    if _is_face_obj(mesh_obj, category):
        return make_report(
            "lida.retopo.uv_seams.v1",
            status="ok",
            object=mesh_obj.name,
            category=category,
            seams_marked=0,
            preserved_template_uv=True,
        )

    pre_polys = _get_preunwrapped_poly_set(mesh_obj)
    all_poly_indices = {p.index for p in mesh.polygons}
    free_polys = all_poly_indices - pre_polys
    if not free_polys:
        return make_report(
            "lida.retopo.uv_seams.v1",
            status="ok",
            object=mesh_obj.name,
            category=category,
            seams_marked=0,
            preserved_template_uv=True,
        )

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Clear seams only on freeform polygons; preserve boundary seams around pre-unwrapped tube parts
    for e in bm.edges:
        in_free = any(f.index in free_polys for f in e.link_faces)
        in_pre = any(f.index in pre_polys for f in e.link_faces)
        if in_free and in_pre:
            e.seam = True
        elif in_free:
            e.seam = False

    # Avoid sharp-edge shattering on organic meshes; only split genuine >120 deg creases on clothes/shoes
    mark_sharp = category in ("clothes", "shoes_socks")
    effective_angle = max(float(angle_limit_deg), 120.0)
    angle_limit_rad = math.radians(max(5.0, min(175.0, effective_angle)))

    seams_marked = 0
    for comp in _connected_face_components(bm, allowed_indices=free_polys):
        seams_marked += _mark_shell_clean_seams(comp, angle_limit_rad, mark_sharp=mark_sharp)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    return make_report(
        "lida.retopo.uv_seams.v1",
        status="ok",
        object=mesh_obj.name,
        category=category,
        seams_marked=seams_marked,
        preserved_template_uv=False,
    )


def _get_face_region_polygon_masks(mesh_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean polygon masks (skin_mask, interior_mask, tongue_mask) for a face mesh."""
    mesh = mesh_obj.data
    n_polys = len(mesh.polygons)
    interior_mask = np.zeros(n_polys, dtype=bool)
    tongue_mask = np.zeros(n_polys, dtype=bool)

    mat_names = [slot.material.name if slot.material else "" for slot in mesh_obj.material_slots]
    interior_slots = {i for i, n in enumerate(mat_names) if n == MAT_MOUTH_INTERIOR}
    tongue_slots = {i for i, n in enumerate(mat_names) if n == MAT_MOUTH_TONGUE}

    vg_cavity = mesh_obj.vertex_groups.get(VG_MOUTH_CAVITY)
    vg_tongue = mesh_obj.vertex_groups.get(VG_MOUTH_TONGUE)
    cavity_verts = set()
    tongue_verts = set()
    if vg_cavity is not None or vg_tongue is not None:
        cav_idx = vg_cavity.index if vg_cavity is not None else -1
        ton_idx = vg_tongue.index if vg_tongue is not None else -1
        for v in mesh.vertices:
            for g in v.groups:
                if g.group == cav_idx and g.weight > 0.5:
                    cavity_verts.add(v.index)
                elif g.group == ton_idx and g.weight > 0.5:
                    tongue_verts.add(v.index)

    for poly in mesh.polygons:
        if poly.material_index in tongue_slots or (tongue_verts and all(vi in tongue_verts for vi in poly.vertices)):
            tongue_mask[poly.index] = True
        elif poly.material_index in interior_slots or (cavity_verts and all(vi in cavity_verts for vi in poly.vertices)):
            interior_mask[poly.index] = True

    skin_mask = ~(interior_mask | tongue_mask)
    return skin_mask, interior_mask, tongue_mask


def _normalize_face_uv_atlas(face_obj: bpy.types.Object, margin: float = 0.015) -> dict:
    """Keep V1/V2 face template UVs symmetric and non-overlapping inside [0, 1]."""
    mesh = face_obj.data
    uv_layer = _ensure_uv_layer(mesh, UV_LAYER_NAME)
    n_loops = len(uv_layer.data)
    if n_loops == 0 or len(mesh.polygons) == 0:
        return {"adjusted": False, "reason": "empty_uv"}

    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape(-1, 2)

    # Check if everything already fits cleanly inside [0.01, 0.99]
    u_min, v_min = float(uvs[:, 0].min()), float(uvs[:, 1].min())
    u_max, v_max = float(uvs[:, 0].max()), float(uvs[:, 1].max())
    if u_min >= 0.01 and u_max <= 0.99 and v_min >= 0.01 and v_max <= 0.99:
        return {"adjusted": False, "preserved_v2_layout": True}

    # Otherwise safely rescale into [m, 1-m] preserving symmetry around u=0.5
    m = max(0.01, min(0.05, float(margin)))
    half_u = max(abs(u_max - 0.5), abs(0.5 - u_min), 1e-5)
    scale_u = min(1.0, (0.5 - m) / half_u)
    span_v = max(v_max - v_min, 1e-5)
    scale_v = min(1.0, (1.0 - 2.0 * m) / span_v)
    s = min(scale_u, scale_v)
    uvs[:, 0] = 0.5 + (uvs[:, 0] - 0.5) * s
    v_mid = (v_min + v_max) * 0.5
    uvs[:, 1] = 0.5 + (uvs[:, 1] - v_mid) * s
    uv_layer.data.foreach_set("uv", uvs.astype(np.float32).ravel())
    mesh.update()
    return {"adjusted": True}


def _poly_signed_uv_area(uvs: np.ndarray, start: int, count: int) -> float:
    p0 = uvs[start]
    area = 0.0
    for k in range(1, count - 1):
        d1 = uvs[start + k] - p0
        d2 = uvs[start + k + 1] - p0
        area += 0.5 * float(d1[0] * d2[1] - d1[1] * d2[0])
    return area


def _project_poly_positive_uv(
    mesh: bpy.types.Mesh,
    poly: bpy.types.MeshPolygon,
    uv_layer: bpy.types.MeshUVLoopLayer,
    uv_center: tuple[float, float] = (0.5, 0.5),
    uv_scale: float = 0.004,
) -> None:
    """Assign guaranteed positive-area local planar UV coordinates for a single polygon."""
    n = poly.loop_total
    s = poly.loop_start
    if n < 3:
        return
    verts = [mesh.vertices[vi].co for vi in poly.vertices]
    normal = poly.normal.copy()
    if normal.length < 1e-8:
        normal = Vector((0.0, 0.0, 1.0))
    else:
        normal.normalize()
    edge_ref = verts[1] - verts[0]
    if edge_ref.length < 1e-8:
        edge_ref = Vector((1.0, 0.0, 0.0)) if abs(normal.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    t_axis = edge_ref - normal * edge_ref.dot(normal)
    if t_axis.length < 1e-8:
        t_axis = Vector((1.0, 0.0, 0.0)) if abs(normal.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        t_axis = t_axis - normal * t_axis.dot(normal)
    t_axis.normalize()
    b_axis = normal.cross(t_axis).normalized()

    center = sum(verts, Vector((0.0, 0.0, 0.0))) / float(n)
    pts2d = np.array([[float((v - center).dot(t_axis)), float((v - center).dot(b_axis))] for v in verts], dtype=np.float64)
    span = max(float(np.max(np.abs(pts2d))), 1e-6)
    rad = max(0.0015, min(0.02, float(uv_scale)))
    pts2d = pts2d / span * (0.5 * rad)
    pts2d[:, 0] += float(uv_center[0])
    pts2d[:, 1] += float(uv_center[1])

    if _poly_signed_uv_area(pts2d, 0, n) <= 1e-12:
        pts2d = np.array(
            [
                [
                    float(uv_center[0]) + 0.5 * rad * math.cos(2.0 * math.pi * k / n),
                    float(uv_center[1]) + 0.5 * rad * math.sin(2.0 * math.pi * k / n),
                ]
                for k in range(n)
            ],
            dtype=np.float64,
        )

    for k in range(n):
        uv_layer.data[s + k].uv = (float(pts2d[k, 0]), float(pts2d[k, 1]))


def _count_vertex_shells(bm: bmesh.types.BMesh, allowed_indices: set[int]) -> int:
    """Count vertex-connected polygon shells inside allowed_indices."""
    v_to_f: dict[int, list[int]] = {}
    for fi in allowed_indices:
        for v in bm.faces[fi].verts:
            v_to_f.setdefault(v.index, []).append(fi)
    visited: set[int] = set()
    count = 0
    for fi in allowed_indices:
        if fi in visited:
            continue
        count += 1
        stack = [fi]
        visited.add(fi)
        while stack:
            cur = stack.pop()
            for v in bm.faces[cur].verts:
                for nf in v_to_f.get(v.index, ()):
                    if nf not in visited:
                        visited.add(nf)
                        stack.append(nf)
    return count


def _build_freeform_charts(bm: bmesh.types.BMesh, free_polys: set[int]) -> list[list[int]]:
    """Segment freeform shells into large contiguous normal-cone charts without fragmentation."""
    shells = _connected_face_components(bm, allowed_indices=free_polys)
    if not shells:
        return []
    n_free = len(free_polys)
    v_shells = _count_vertex_shells(bm, free_polys)
    if v_shells <= 5 and n_free > 6000:
        max_faces, min_patch, cap_faces, min_dot = 750, 55, 1150, 0.25
    elif n_free > 8000:
        max_faces, min_patch, cap_faces, min_dot = 650, 30, 950, 0.20
    else:
        max_faces, min_patch, cap_faces, min_dot = 480, 30, 750, 0.25

    charts: list[list[int]] = []
    for shell in shells:
        shell_set = set(shell)
        unassigned = set(shell)
        sc: list[list[bmesh.types.BMFace]] = []
        while unassigned:
            seed = max(unassigned, key=lambda f: f.calc_area())
            unassigned.remove(seed)
            sn = seed.normal.normalized() if seed.normal.length > 1e-8 else Vector((0.0, 0.0, 1.0))
            ch = [seed]
            q = deque([seed])
            while q and len(ch) < max_faces:
                cur = q.popleft()
                for e in cur.edges:
                    if len([lf for lf in e.link_faces if lf in shell_set]) != 2:
                        continue
                    for lf in e.link_faces:
                        if lf in unassigned and lf.normal.dot(sn) > min_dot:
                            unassigned.remove(lf)
                            ch.append(lf)
                            q.append(lf)
                            if len(ch) >= max_faces:
                                break
                    if len(ch) >= max_faces:
                        break
            sc.append(ch)

        f2c = {f.index: ci for ci, ch in enumerate(sc) for f in ch}
        c_norms = [
            sum((f.normal * max(f.calc_area(), 1e-8) for f in ch), Vector((0.0, 0.0, 0.0))).normalized()
            if ch else Vector((0.0, 0.0, 1.0))
            for ch in sc
        ]
        for _ in range(len(sc)):
            small = [ci for ci, ch in enumerate(sc) if 0 < len(ch) < min_patch]
            if not small:
                break
            small.sort(key=lambda ci: len(sc[ci]))
            merged = False
            for ci in small:
                nbrs: dict[int, int] = {}
                for f in sc[ci]:
                    for e in f.edges:
                        for lf in e.link_faces:
                            if lf in shell_set:
                                nc = f2c[lf.index]
                                if nc != ci and sc[nc] and len(sc[nc]) + len(sc[ci]) <= cap_faces:
                                    nbrs[nc] = nbrs.get(nc, 0) + 1
                if not nbrs:
                    continue
                best_nc = max(nbrs.keys(), key=lambda nc: (c_norms[ci].dot(c_norms[nc]), -len(sc[nc])))
                for f in sc[ci]:
                    f2c[f.index] = best_nc
                    sc[best_nc].append(f)
                sc[ci] = []
                merged = True
                break
            if not merged:
                break
        charts.extend([[f.index for f in ch] for ch in sc if ch])
    return charts


def _mark_chart_seams(bm: bmesh.types.BMesh, free_polys: set[int], charts: list[list[int]]) -> None:
    """Mark seams strictly along chart boundaries inside free_polys while preserving tube boundaries."""
    f2c = {fi: ci for ci, ch in enumerate(charts) for fi in ch}
    for e in bm.edges:
        in_free = [lf for lf in e.link_faces if lf.index in free_polys]
        if not in_free:
            continue
        if len(in_free) == 2 and len(e.link_faces) == 2:
            e.seam = f2c.get(in_free[0].index) != f2c.get(in_free[1].index)
        else:
            e.seam = True


def _chart_uv_metrics(mesh: bpy.types.Mesh, uvs: np.ndarray, chart_pids: list[int]) -> tuple[int, float, float]:
    """Compute (flipped_count, max_area_distortion, self_overlap_ratio) for a single chart."""
    fl = 0
    a3s: list[float] = []
    auvs: list[float] = []
    pts: list[np.ndarray] = []
    for pid in chart_pids:
        p = mesh.polygons[pid]
        a3s.append(max(float(p.area), 1e-12))
        sa = _poly_signed_uv_area(uvs, p.loop_start, p.loop_total)
        if sa <= -1e-10:
            fl += 1
        auvs.append(max(abs(sa), 1e-12))
        pts.append(uvs[p.loop_start : p.loop_start + p.loop_total])
    a3 = np.asarray(a3s, dtype=np.float64)
    auv = np.asarray(auvs, dtype=np.float64)
    n3 = a3 / max(a3.sum(), 1e-12)
    nuv = auv / max(auv.sum(), 1e-12)
    rel = np.abs(nuv - n3) / np.maximum(n3, 1e-12)
    max_rel = float(np.max(rel)) if rel.size > 0 else 0.0

    ov = 0.0
    if len(chart_pids) >= 4:
        all_p = np.concatenate(pts, axis=0)
        mn = all_p.min(axis=0)
        mx = all_p.max(axis=0)
        sp = np.maximum(mx - mn, 1e-6)
        res = 48
        occ = np.zeros((res, res), dtype=np.int32)
        tot = 0.0
        for pid in chart_pids:
            p = mesh.polygons[pid]
            s = p.loop_start
            n = p.loop_total
            q = (uvs[s : s + n] - mn) / sp
            for k in range(1, n - 1):
                a, b, c = q[0], q[k], q[k + 1]
                tot += 0.5 * abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
                umin = max(0, int(math.floor(min(a[0], b[0], c[0]) * res)))
                umax = min(res - 1, int(math.floor(max(a[0], b[0], c[0]) * res)))
                vmin = max(0, int(math.floor(min(a[1], b[1], c[1]) * res)))
                vmax = min(res - 1, int(math.floor(max(a[1], b[1], c[1]) * res)))
                denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                if abs(denom) < 1e-12:
                    continue
                gx = (np.arange(umin, umax + 1) + 0.5) / res
                gy = (np.arange(vmin, vmax + 1) + 0.5) / res
                w1 = ((b[1] - c[1]) * (gx[None, :] - c[0]) + (c[0] - b[0]) * (gy[:, None] - c[1])) / denom
                w2 = ((c[1] - a[1]) * (gx[None, :] - c[0]) + (a[0] - c[0]) * (gy[:, None] - c[1])) / denom
                w3 = 1.0 - w1 - w2
                occ[vmin : vmax + 1, umin : umax + 1] += ((w1 >= 0.0) & (w2 >= 0.0) & (w3 >= 0.0)).astype(np.int32)
        u_area = float(np.sum(occ > 0)) / (res * res)
        if tot > 1e-4:
            ov = (tot / max(u_area, 1e-6)) - 1.0
    return fl, max_rel, ov


def _split_folded_chart_hemispheres(bm: bmesh.types.BMesh, chart_pids: list[int]) -> list[list[int]]:
    """Split a high-curvature/self-overlapping chart into front/back normal-hemisphere sub-charts."""
    fset = set(chart_pids)
    faces = [bm.faces[i] for i in chart_pids]
    avg_n = sum((f.normal * max(f.calc_area(), 1e-8) for f in faces), Vector((0.0, 0.0, 0.0)))
    axis = avg_n.normalized() if avg_n.length > 1e-8 else Vector((0.0, 0.0, 1.0))
    side = {f.index: (0 if float(f.normal.dot(axis)) >= 0.08 else 1) for f in faces}

    def get_subs() -> list[tuple[int, list[bmesh.types.BMFace]]]:
        vis: set[int] = set()
        subs: list[tuple[int, list[bmesh.types.BMFace]]] = []
        for f in faces:
            if f.index in vis:
                continue
            s = side[f.index]
            st = [f]
            vis.add(f.index)
            sub: list[bmesh.types.BMFace] = []
            while st:
                cur = st.pop()
                sub.append(cur)
                for e in cur.edges:
                    for lf in e.link_faces:
                        if lf.index in fset and lf.index not in vis and side[lf.index] == s:
                            vis.add(lf.index)
                            st.append(lf)
            subs.append((s, sub))
        return subs

    subs = get_subs()
    if len(subs) > 2:
        f2sub = {f.index: si for si, (_, sub) in enumerate(subs) for f in sub}
        for si, (_s, sub) in enumerate(subs):
            if len(sub) <= 3:
                nbrs: dict[int, int] = {}
                for cf in sub:
                    for e in cf.edges:
                        for lf in e.link_faces:
                            if lf.index in fset:
                                nsi = f2sub.get(lf.index)
                                if nsi is not None and nsi != si and len(subs[nsi][1]) > 3:
                                    nbrs[nsi] = nbrs.get(nsi, 0) + 1
                if nbrs:
                    best = max(nbrs.keys(), key=lambda nsi: len(subs[nsi][1]))
                    ts = subs[best][0]
                    for cf in sub:
                        side[cf.index] = ts
        subs = get_subs()
    return [[f.index for f in sub] for _, sub in subs]


def _project_chart_ortho_1to1(bm: bmesh.types.BMesh, uv_bm, chart_pids: list[int], scale: float = 1.0) -> None:
    """Assign distortion-safe tangent-plane UVs scaled by `scale` to a chart that folded under ABF/LSCM."""
    faces = [bm.faces[i] for i in chart_pids]
    avg_n = sum((f.normal * max(f.calc_area(), 1e-8) for f in faces), Vector((0.0, 0.0, 0.0)))
    axis = avg_n.normalized() if avg_n.length > 1e-8 else Vector((0.0, 0.0, 1.0))
    up = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((0.0, 1.0, 0.0))
    t_ax = up.cross(axis).normalized() * float(scale)
    b_ax = axis.cross(t_ax).normalized() * float(scale)
    for f in faces:
        for lp in f.loops:
            lp[uv_bm].uv = (float(lp.vert.co.dot(t_ax)), float(lp.vert.co.dot(b_ax)))


def _unwrap_freeform_polys_edit_mode(
    obj: bpy.types.Object,
    poly_set: set[int],
    margin: float,
    method: str = "ANGLE_BASED",
) -> None:
    """Unwrap only poly_set via ANGLE_BASED/CONFORMAL (no minimize_stretch fill_holes) keeping tubes intact."""
    if not poly_set:
        return
    view_layer = bpy.context.view_layer
    scene = bpy.context.scene
    prev_active = view_layer.objects.active
    prev_selected = [o for o in view_layer.objects if o.select_get()]
    prev_mode = prev_active.mode if prev_active is not None else "OBJECT"
    prev_sync = scene.tool_settings.use_uv_select_sync

    try:
        if prev_active is not None and prev_active.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        view_layer.objects.active = obj

        mesh = obj.data
        _ensure_uv_layer(mesh, UV_LAYER_NAME)
        for v in mesh.vertices:
            v.select = False
        for e in mesh.edges:
            e.select = False
        for p in mesh.polygons:
            p.select = p.index in poly_set

        scene.tool_settings.use_uv_select_sync = False
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.uv.unwrap(method=method, no_flip=True, margin=float(margin))
        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        try:
            scene.tool_settings.use_uv_select_sync = prev_sync
        except Exception:
            pass
        try:
            if view_layer.objects.active and view_layer.objects.active.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        bpy.ops.object.select_all(action="DESELECT")
        for o in prev_selected:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active is not None and prev_active.name in bpy.data.objects:
            view_layer.objects.active = prev_active
            if prev_mode != "OBJECT":
                try:
                    bpy.ops.object.mode_set(mode=prev_mode)
                except Exception:
                    pass


def _untangle_uv_bounded(
    mesh: bpy.types.Mesh,
    poly_indices: list[int],
    passes: int = 18,
    area_thresh: float = 1e-9,
) -> list[int]:
    """Resolve inverted UV triangles/quads in-place via bounded local 2D coordinate descent."""
    uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
    if uv_layer is None or not poly_indices:
        return []
    n_loops = len(uv_layer.data)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape(-1, 2).astype(np.float64)

    uv_vert_map: dict[tuple[int, int, int], int] = {}
    uv_verts_loops: list[list[int]] = []
    uv_vert_coords: list[list[float]] = []
    poly_uvvs: dict[int, list[int]] = {}
    uvv_polys: dict[int, set[int]] = {}

    for pid in poly_indices:
        p = mesh.polygons[pid]
        s = p.loop_start
        pv: list[int] = []
        for k, vi in enumerate(p.vertices):
            li = s + k
            u, v = float(uvs[li, 0]), float(uvs[li, 1])
            key = (vi, round(u * 100000), round(v * 100000))
            if key not in uv_vert_map:
                uvv = len(uv_verts_loops)
                uv_vert_map[key] = uvv
                uv_verts_loops.append([])
                uv_vert_coords.append([u, v])
                uvv_polys[uvv] = set()
            uvv = uv_vert_map[key]
            uv_verts_loops[uvv].append(li)
            pv.append(uvv)
            uvv_polys[uvv].add(pid)
        poly_uvvs[pid] = pv

    coords = np.asarray(uv_vert_coords, dtype=np.float64)
    if coords.shape[0] == 0:
        return []

    def _pa(pid: int) -> float:
        vs = poly_uvvs[pid]
        p0 = coords[vs[0]]
        return sum(
            0.5 * (
                (coords[vs[k]][0] - p0[0]) * (coords[vs[k + 1]][1] - p0[1])
                - (coords[vs[k]][1] - p0[1]) * (coords[vs[k + 1]][0] - p0[0])
            )
            for k in range(1, len(vs) - 1)
        )

    pos_ratios = [
        _pa(pid) / max(float(mesh.polygons[pid].area), 1e-12)
        for pid in poly_indices
        if len(poly_uvvs[pid]) >= 3 and _pa(pid) > 1e-10
    ]
    med_uv_per_3d = float(np.median(pos_ratios)) if pos_ratios else 1.0
    target_uv = {
        pid: max(float(mesh.polygons[pid].area), 1e-12) * med_uv_per_3d
        for pid in poly_indices
    }

    dirs = [(math.cos(a), math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)]
    for it in range(passes):
        bad_polys = [pid for pid in poly_indices if len(poly_uvvs[pid]) >= 3 and _pa(pid) <= area_thresh]
        if not bad_polys:
            break
        if it % 3 == 0:
            for pid in bad_polys:
                vs = poly_uvvs[pid]
                for k in range(len(vs)):
                    u0, u1 = vs[k], vs[(k + 1) % len(vs)]
                    inc = list(uvv_polys[u0] | uvv_polys[u1])
                    before = (
                        sum(1 for q in inc if _pa(q) <= area_thresh),
                        sum(max(0.0, area_thresh - _pa(q)) for q in inc),
                    )
                    coords[u0], coords[u1] = coords[u1].copy(), coords[u0].copy()
                    after = (
                        sum(1 for q in inc if _pa(q) <= area_thresh),
                        sum(max(0.0, area_thresh - _pa(q)) for q in inc),
                    )
                    if after >= before:
                        coords[u0], coords[u1] = coords[u1].copy(), coords[u0].copy()

        bad = {uvv for pid in bad_polys for uvv in poly_uvvs[pid]}
        if it >= passes // 2:
            ring = set(bad)
            for uvv in bad:
                for pid in uvv_polys[uvv]:
                    for ov in poly_uvvs[pid]:
                        ring.add(ov)
            target_vs = ring
        else:
            target_vs = bad

        changed = False
        for uvv in target_vs:
            inc = list(uvv_polys[uvv])
            nbrs = [ov for pid in inc for ov in poly_uvvs[pid] if ov != uvv]
            if not nbrs:
                continue
            nbr_pts = coords[nbrs]
            avg = np.mean(nbr_pts, axis=0)
            dists_n = np.linalg.norm(nbr_pts - avg, axis=1)
            med_r = max(float(np.median(dists_n)), 1e-6)
            min_r = max(float(np.min(dists_n)), 1e-6)
            max_r = max(float(np.max(dists_n)), med_r)
            orig = coords[uvv].copy()
            best_pos = orig

            area_floor = min(1e-7, 0.05 * med_r * med_r)

            def _obj(pos: np.ndarray) -> tuple[int, float, float, float, float]:
                fl_c = 0
                neg_sum = 0.0
                over_stretch = 0.0
                min_a = 1e9
                for pid in inc:
                    a = _pa(pid)
                    if a <= area_thresh:
                        fl_c += 1
                        neg_sum += area_thresh - a
                    t_uv = max(target_uv.get(pid, 1e-12), 1e-12)
                    over_stretch = max(over_stretch, max(0.0, (abs(a) / t_uv) - 4.0))
                    if a < min_a:
                        min_a = a
                deficit = max(0.0, area_floor - min_a)
                dist_sq = float(np.sum((pos - avg) ** 2))
                return (fl_c, neg_sum, over_stretch, deficit, dist_sq)

            best_sc = _obj(orig)
            cands = [avg] + [orig + t * (avg - orig) for t in (-1.2, -0.7, -0.35, -0.1, 0.1, 0.35, 0.7, 1.2, 1.8)]
            for pid in inc:
                if _pa(pid) <= area_thresh:
                    vs = poly_uvvs[pid]
                    if len(vs) == 3 and uvv in vs:
                        idx = vs.index(uvv)
                        p_next = coords[vs[(idx + 1) % 3]]
                        p_prev = coords[vs[(idx + 2) % 3]]
                        edge_vec = p_next - p_prev
                        elen = float(np.linalg.norm(edge_vec))
                        if elen > 1e-9:
                            perp = np.array([-edge_vec[1], edge_vec[0]]) / elen
                            mid = 0.5 * (p_next + p_prev)
                            for h in (0.05 * elen, 0.2 * elen, 0.5 * elen, 0.8 * elen):
                                hc = min(h, 2.0 * max_r)
                                cands.append(mid + perp * hc)
                                cands.append(mid - perp * hc)
            for base, sc_list in (
                (avg, (0.02 * min_r, 0.1 * min_r, 0.35 * med_r, 0.85 * med_r)),
                (orig, (0.05 * min_r, 0.25 * min_r, 0.65 * med_r, 1.3 * med_r)),
            ):
                for scale in sc_list:
                    for dx, dy in dirs:
                        cands.append(base + np.array([dx * scale, dy * scale]))

            max_step = 2.5 * max_r
            for cand in cands:
                if float(np.linalg.norm(cand - avg)) > max_step:
                    continue
                coords[uvv] = cand
                sc = _obj(cand)
                if sc < best_sc:
                    best_sc = sc
                    best_pos = cand.copy()
            if not np.allclose(best_pos, orig):
                changed = True
            coords[uvv] = best_pos
        if not changed and it >= passes // 2:
            break

    for uvv, lps in enumerate(uv_verts_loops):
        for li in lps:
            uvs[li] = coords[uvv]
    uv_layer.data.foreach_set("uv", uvs.astype(np.float32).ravel())
    mesh.update()
    return [pid for pid in poly_indices if len(poly_uvvs[pid]) >= 3 and _pa(pid) <= area_thresh]


def _hinge_unfold_flipped(
    obj: bpy.types.Object,
    poly_indices: set[int],
    area_thresh: float = 1e-9,
    clamp_uv: bool = False,
) -> None:
    """Unfold remaining flipped polygons across one welded positive neighbor edge without creating new islands."""
    mesh = obj.data
    uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
    if uv_layer is None or not poly_indices:
        return
    uv_flat = np.empty(len(uv_layer.data) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape(-1, 2).astype(np.float64)

    pos_ratios = [
        _poly_signed_uv_area(uvs, mesh.polygons[pid].loop_start, mesh.polygons[pid].loop_total)
        / max(float(mesh.polygons[pid].area), 1e-12)
        for pid in poly_indices
        if mesh.polygons[pid].loop_total >= 3
        and _poly_signed_uv_area(uvs, mesh.polygons[pid].loop_start, mesh.polygons[pid].loop_total) > 1e-10
    ]
    med_uv_per_3d = float(np.median(pos_ratios)) if pos_ratios else 1.0

    for _round in range(6):
        bad_set = {
            pid for pid in poly_indices
            if mesh.polygons[pid].loop_total >= 3
            and _poly_signed_uv_area(uvs, mesh.polygons[pid].loop_start, mesh.polygons[pid].loop_total) <= area_thresh
        }
        if not bad_set:
            break

        edge_map: dict[tuple[int, int], list[tuple[int, int, int, int, np.ndarray, np.ndarray]]] = {}
        for pid in poly_indices:
            p = mesh.polygons[pid]
            s = p.loop_start
            n = p.loop_total
            for k in range(n):
                v0 = p.vertices[k]
                v1 = p.vertices[(k + 1) % n]
                ek = (min(v0, v1), max(v0, v1))
                edge_map.setdefault(ek, []).append((pid, k, v0, v1, uvs[s + k].copy(), uvs[s + (k + 1) % n].copy()))

        progress = 0
        for pid in sorted(bad_set):
            p = mesh.polygons[pid]
            s = p.loop_start
            n = p.loop_total
            best_hinge = None
            for k in range(n):
                v0 = p.vertices[k]
                v1 = p.vertices[(k + 1) % n]
                ek = (min(v0, v1), max(v0, v1))
                for npid, _nk, nv0, _nv1, nuv0, nuv1 in edge_map.get(ek, ()):
                    if npid == pid or npid in bad_set:
                        continue
                    u_a = nuv0 if nv0 == v0 else nuv1
                    u_b = nuv1 if nv0 == v0 else nuv0
                    elen = float(np.linalg.norm(u_b - u_a))
                    if elen > 1e-7:
                        match_dist = float(np.linalg.norm(uvs[s + k] - u_a) + np.linalg.norm(uvs[s + (k + 1) % n] - u_b))
                        cand = (match_dist, k, u_a, u_b, elen)
                        if best_hinge is None or cand[0] < best_hinge[0]:
                            best_hinge = cand
            if best_hinge is None:
                continue

            _, k, u_a, u_b, elen = best_hinge
            d = (u_b - u_a) / elen
            left = np.array([-d[1], d[0]], dtype=np.float64)
            p3d_0 = mesh.vertices[p.vertices[k]].co
            p3d_1 = mesh.vertices[p.vertices[(k + 1) % n]].co
            e3d = max((p3d_1 - p3d_0).length, 1e-8)
            area3d = max(p.area, 1e-12)
            # Keep hinged area strictly bounded to 3D-proportional target UV area
            h_prop = (2.0 * area3d / (e3d * e3d)) * elen
            h_cap = (2.0 * 4.0 * area3d * med_uv_per_3d) / max(elen, 1e-8)
            h_uv = max(0.01 * elen, min(1.2 * elen, h_prop, h_cap))

            uvs[s + k] = u_a
            uvs[s + (k + 1) % n] = u_b
            if n == 3:
                k2 = (k + 2) % 3
                p3d_2 = mesh.vertices[p.vertices[k2]].co
                t_frac = max(0.20, min(0.80, float((p3d_2 - p3d_0).dot(p3d_1 - p3d_0)) / (e3d * e3d)))
                pt = u_a + (u_b - u_a) * t_frac + left * h_uv
                if clamp_uv:
                    pt = np.clip(pt, 0.001, 0.999)
                uvs[s + k2] = pt
            else:
                rem_indices = [(k + step) % n for step in range(2, n)]
                m = len(rem_indices)
                for r_i, idx in enumerate(rem_indices):
                    frac = 0.85 - 0.70 * (r_i / max(m - 1, 1)) if m > 1 else 0.5
                    pt = u_a + (u_b - u_a) * frac + left * h_uv
                    if clamp_uv:
                        pt = np.clip(pt, 0.001, 0.999)
                    uvs[s + idx] = pt
            if _poly_signed_uv_area(uvs, s, n) > area_thresh:
                progress += 1
        if progress == 0:
            break

    uv_layer.data.foreach_set("uv", uvs.astype(np.float32).ravel())
    mesh.update()


def _fix_flipped_uv_faces(objects: list[bpy.types.Object]) -> list[str]:
    """Repair any remaining individual flipped/bow-tie polygons in-place without fragmenting islands."""
    fixed_notes: list[str] = []
    for obj in objects:
        mesh = obj.data
        uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
        if uv_layer is None or len(mesh.polygons) == 0:
            continue
        n_loops = len(uv_layer.data)
        uv_flat = np.empty(n_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv_flat)
        uvs = uv_flat.reshape(-1, 2)

        bad_poly_indices: list[int] = [
            poly.index
            for poly in mesh.polygons
            if poly.loop_total >= 3 and _poly_signed_uv_area(uvs, poly.loop_start, poly.loop_total) <= -1e-10
        ]
        if not bad_poly_indices:
            continue

        for idx in bad_poly_indices:
            poly = mesh.polygons[idx]
            s = poly.loop_start
            n = poly.loop_total
            poly_uv = uvs[s : s + n]
            if np.all(np.isfinite(poly_uv)):
                cu = max(0.004, min(0.996, float(np.mean(poly_uv[:, 0]))))
                cv = max(0.004, min(0.996, float(np.mean(poly_uv[:, 1]))))
                span = max(float(np.ptp(poly_uv[:, 0])), float(np.ptp(poly_uv[:, 1])), 0.002)
            else:
                cu, cv, span = 0.5, 0.5, 0.004
            _project_poly_positive_uv(mesh, poly, uv_layer, uv_center=(cu, cv), uv_scale=min(span, 0.004))

        mesh.update()
        fixed_notes.append(f"{obj.name}: planar-repaired {len(bad_poly_indices)} polygon(s)")
    return fixed_notes


def _min_bbox_rotation(pts: np.ndarray) -> float:
    """Find rotation angle (radians) that minimizes AABB area and orients tallest axis vertical."""
    if len(pts) < 3:
        return 0.0
    best_area = float("inf")
    best_ang = 0.0
    for k in range(18):
        ang = k * (math.pi / 36.0)
        c, s = math.cos(ang), math.sin(ang)
        rx = pts[:, 0] * c - pts[:, 1] * s
        ry = pts[:, 0] * s + pts[:, 1] * c
        w = max(float(rx.max() - rx.min()), 1e-9)
        h = max(float(ry.max() - ry.min()), 1e-9)
        area = w * h
        if area < best_area:
            best_area = area
            best_ang = ang
    c, s = math.cos(best_ang), math.sin(best_ang)
    rx = pts[:, 0] * c - pts[:, 1] * s
    ry = pts[:, 0] * s + pts[:, 1] * c
    if float(rx.max() - rx.min()) > float(ry.max() - ry.min()):
        best_ang += math.pi * 0.5
    return best_ang


def _skyline_pack_rects(
    rects: list[tuple[int, float, float]],
    box_w: float,
    box_h: float,
    pad: float,
    allow_rot: bool = True,
) -> dict[int, tuple[float, float, bool]] | None:
    """Deterministic Skyline Bottom-Left 2D rectangle packer with optional 90-degree rotation."""
    items = sorted(rects, key=lambda r: max(r[1], r[2]), reverse=True)
    sky: list[list[float]] = [[0.0, 0.0, box_w]]
    placed: dict[int, tuple[float, float, bool]] = {}
    rot_choices = (False, True) if allow_rot else (False,)

    for rid, rw0, rh0 in items:
        best_score = None
        for rot in rot_choices:
            rw = (rh0 if rot else rw0) + pad
            rh = (rw0 if rot else rh0) + pad
            if rw > box_w + 1e-9 or rh > box_h + 1e-9:
                continue
            for idx in range(len(sky)):
                x = sky[idx][0]
                if x + rw > box_w + 1e-9:
                    break
                rem_w = rw
                j = idx
                max_y = 0.0
                while j < len(sky) and rem_w > 1e-9:
                    if sky[j][1] > max_y:
                        max_y = sky[j][1]
                    rem_w -= sky[j][2]
                    j += 1
                if rem_w > 1e-9:
                    continue
                top_y = max_y + rh
                if top_y <= box_h + 1e-9:
                    sc = (top_y, x)
                    if best_score is None or sc < (best_score[0], best_score[1]):
                        best_score = (top_y, x, idx, rot, rw, rh, max_y)
        if best_score is None:
            return None

        _, x, idx, rot, rw, rh, base_y = best_score
        placed[rid] = (x + 0.5 * pad, base_y + 0.5 * pad, rot)
        new_seg = [x, base_y + rh, rw]
        end_x = x + rw
        out_sky = sky[:idx]
        out_sky.append(new_seg)
        k = idx
        while k < len(sky):
            seg_x, seg_y, seg_w = sky[k]
            seg_end = seg_x + seg_w
            if seg_end <= end_x + 1e-9:
                k += 1
                continue
            if seg_x < end_x - 1e-9:
                out_sky.append([end_x, seg_y, seg_end - end_x])
                k += 1
            break
        out_sky.extend(sky[k:])
        merged: list[list[float]] = []
        for seg in out_sky:
            if merged and abs(merged[-1][1] - seg[1]) < 1e-7:
                merged[-1][2] += seg[2]
            else:
                merged.append(seg)
        sky = merged
    return placed


def _pack_uv_islands_python(
    objects: list[bpy.types.Object],
    margin: float = 0.015,
    whole_box_objects: set[int] | None = None,
    object_texel_boosts: dict[int, float] | None = None,
) -> None:
    """Rigidly equalize texel density, align freeform islands, and pack into [0,1]^2 without flips or splits."""
    if not objects:
        return
    whole_set = whole_box_objects or set()
    boost_map = object_texel_boosts or {}

    raw_islands: list[tuple[int, np.ndarray, np.ndarray, float, bool]] = []
    texel_ratios: list[float] = []

    for o_idx, obj in enumerate(objects):
        mesh = obj.data
        uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
        if uv_layer is None or len(mesh.polygons) == 0:
            continue
        uv_flat = np.empty(len(uv_layer.data) * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv_flat)
        uvs = uv_flat.reshape(-1, 2).astype(np.float64)
        n_polys = len(mesh.polygons)

        if o_idx in whole_set:
            a3 = sum(max(float(p.area), 1e-12) for p in mesh.polygons)
            auv = sum(
                max(abs(_poly_signed_uv_area(uvs, p.loop_start, p.loop_total)), 1e-12)
                for p in mesh.polygons
            )
            l_arr = np.arange(len(uv_layer.data), dtype=np.int64)
            ts = math.sqrt(a3 / max(auv, 1e-12)) * float(boost_map.get(o_idx, 1.0))
            texel_ratios.append(ts)
            raw_islands.append((o_idx, l_arr, uvs[l_arr].copy(), ts, False))
            continue

        pre = _get_preunwrapped_poly_set(obj)
        parent = list(range(n_polys))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        seen: dict[tuple[int, int, int], int] = {}
        poly_3d = np.empty(n_polys, dtype=np.float64)
        poly_uv = np.empty(n_polys, dtype=np.float64)
        for p in mesh.polygons:
            pid = p.index
            poly_3d[pid] = max(float(p.area), 1e-12)
            poly_uv[pid] = max(abs(_poly_signed_uv_area(uvs, p.loop_start, p.loop_total)), 1e-12)
            s = p.loop_start
            for k, vi in enumerate(p.vertices):
                li = s + k
                key = (vi, int(round(float(uvs[li, 0]) * 10000.0)), int(round(float(uvs[li, 1]) * 10000.0)))
                prev = seen.get(key)
                if prev is None:
                    seen[key] = pid
                else:
                    union(prev, pid)

        groups: dict[int, list[bpy.types.MeshPolygon]] = {}
        for p in mesh.polygons:
            groups.setdefault(find(p.index), []).append(p)

        for plist in groups.values():
            loop_idxs: list[int] = []
            a3 = 0.0
            auv = 0.0
            is_pre = all(p.index in pre for p in plist)
            for p in plist:
                a3 += poly_3d[p.index]
                auv += poly_uv[p.index]
                loop_idxs.extend(range(p.loop_start, p.loop_start + p.loop_total))
            l_arr = np.asarray(loop_idxs, dtype=np.int64)
            pts = uvs[l_arr].copy()
            if not is_pre and len(pts) >= 3:
                ang = _min_bbox_rotation(pts)
                c, s_ang = math.cos(ang), math.sin(ang)
                cx, cy = pts.mean(axis=0)
                dx = pts[:, 0] - cx
                dy = pts[:, 1] - cy
                pts[:, 0] = dx * c - dy * s_ang
                pts[:, 1] = dx * s_ang + dy * c
            ts = math.sqrt(a3 / max(auv, 1e-12)) * float(boost_map.get(o_idx, 1.0))
            texel_ratios.append(ts)
            raw_islands.append((o_idx, l_arr, pts, ts, True))

    if not raw_islands:
        return

    med_ts = float(np.median(texel_ratios)) if texel_ratios else 1.0
    islands: list[list] = []
    for o_idx, l_arr, pts, ts, allow_rot in raw_islands:
        # Equalize texel density cleanly across islands while preventing degenerate 1e-12 explosions
        if o_idx in whole_set:
            clamped_ts = ts
        else:
            clamped_ts = max(0.05 * med_ts, min(20.0 * med_ts, ts))
        scaled_pts = pts * clamped_ts
        pmin = scaled_pts.min(axis=0)
        scaled_pts = scaled_pts - pmin
        pmax = scaled_pts.max(axis=0)
        w = max(float(pmax[0]), 1e-4)
        h = max(float(pmax[1]), 1e-4)
        islands.append([o_idx, l_arr, scaled_pts, w, h, allow_rot])

    total_bbox_area = sum(isl[3] * isl[4] for isl in islands)
    base_s = math.sqrt(0.65 / max(total_bbox_area, 1e-12))
    for isl in islands:
        isl[2] *= base_s
        isl[3] *= base_s
        isl[4] *= base_s

    outer = max(0.005, min(0.03, float(margin) * 0.5))
    box_w = 1.0 - 2.0 * outer
    box_h = 1.0 - 2.0 * outer
    pad = max(0.002, min(0.006, float(margin) * 0.35))

    lo, hi = 0.05, 1.8
    best_placed = None
    best_scale = lo
    allow_any_rot = len(whole_set) == 0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        rects = [(i, isl[3] * mid, isl[4] * mid) for i, isl in enumerate(islands)]
        res = _skyline_pack_rects(rects, box_w, box_h, pad, allow_rot=allow_any_rot)
        if res is not None:
            best_placed = res
            best_scale = mid
            lo = mid
        else:
            hi = mid

    if best_placed is None:
        rects = [(i, isl[3] * 0.05, isl[4] * 0.05) for i, isl in enumerate(islands)]
        best_placed = _skyline_pack_rects(rects, box_w, box_h, pad, allow_rot=allow_any_rot)
        best_scale = 0.05

    if best_placed is None:
        return

    obj_uvs: dict[int, np.ndarray] = {}
    for o_idx, obj in enumerate(objects):
        uvl = obj.data.uv_layers.get(UV_LAYER_NAME) or obj.data.uv_layers.active
        if uvl is not None:
            arr = np.empty(len(uvl.data) * 2, dtype=np.float32)
            uvl.data.foreach_get("uv", arr)
            obj_uvs[o_idx] = arr.reshape(-1, 2).astype(np.float64)

    for i, (o_idx, l_arr, pts, _w, h, _allow_rot) in enumerate(islands):
        x0, y0, rot = best_placed[i]
        p_scaled = pts * best_scale
        if rot:
            px = (h * best_scale) - p_scaled[:, 1]
            py = p_scaled[:, 0]
        else:
            px = p_scaled[:, 0]
            py = p_scaled[:, 1]
        obj_uvs[o_idx][l_arr] = np.column_stack((outer + x0 + px, outer + y0 + py))

    for o_idx, arr in obj_uvs.items():
        obj = objects[o_idx]
        uvl = obj.data.uv_layers.get(UV_LAYER_NAME) or obj.data.uv_layers.active
        uvl.data.foreach_set("uv", arr.astype(np.float32).ravel())
        obj.data.update()


def _repair_preunwrapped_hand_uvs(
    obj: bpy.types.Object,
    pre_set: set[int],
    margin: float,
) -> str | None:
    """Weld per-face UV splits on pre-unwrapped hand templates into continuous dorsal/palmar/cap sheets."""
    mesh = obj.data
    hand_vg_names = (
        "hand_wrist",
        "hand_palm",
        "finger_thumb",
        "finger_index",
        "finger_middle",
        "finger_ring",
        "finger_pinky",
    )
    hand_verts: set[int] = set()
    for vn in hand_vg_names:
        vg = obj.vertex_groups.get(vn)
        if vg is not None:
            gi = vg.index
            hand_verts |= {v.index for v in mesh.vertices if any(g.group == gi and g.weight > 0.1 for g in v.groups)}
    if not hand_verts:
        return None

    uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
    if uv_layer is None:
        return None
    stats = _compute_uv_island_stats(mesh, uv_layer)
    if stats.get("tiny_fragment_islands", 0) == 0:
        return None

    hand_polys = {
        p.index
        for p in mesh.polygons
        if p.index in pre_set and any(vi in hand_verts for vi in p.vertices)
    }
    if not hand_polys:
        return None

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()

    # Determine wrist-extreme X per side so only genuine wrist end-cap faces become wrist_cap
    side_xs: dict[str, list[float]] = {"l": [], "r": []}
    for pid in hand_polys:
        fc = bm.faces[pid].calc_center_median()
        side_xs["l" if fc.x < 0.0 else "r"].append(float(fc.x))
    wrist_x_cut = {}
    for side_k, xs in side_xs.items():
        if xs:
            x_min, x_max = min(xs), max(xs)
            span_x = max(x_max - x_min, 1e-4)
            wrist_x_cut[side_k] = (x_max - 0.14 * span_x) if side_k == "l" else (x_min + 0.14 * span_x)

    labels: dict[int, str] = {}
    for pid in hand_polys:
        f = bm.faces[pid]
        fc = f.calc_center_median()
        side_k = "l" if fc.x < 0.0 else "r"
        is_wrist_zone = (fc.x >= wrist_x_cut.get(side_k, 0.0)) if side_k == "l" else (fc.x <= wrist_x_cut.get(side_k, 0.0))
        if is_wrist_zone and abs(float(f.normal.x)) > 0.65:
            labels[pid] = "wrist_cap"
        elif float(f.normal.z) >= 0.0:
            labels[pid] = "dorsal"
        else:
            labels[pid] = "palmar"

    # Smooth any isolated 1-face sheet flip caused by side-wall crossing
    for _ in range(2):
        changed = False
        for pid in hand_polys:
            cur = labels[pid]
            if cur == "wrist_cap":
                continue
            f = bm.faces[pid]
            nbr_counts: dict[str, int] = {}
            for e in f.edges:
                for nf in e.link_faces:
                    if nf.index != pid and nf.index in hand_polys:
                        nl = labels[nf.index]
                        if nl != "wrist_cap":
                            nbr_counts[nl] = nbr_counts.get(nl, 0) + 1
            if nbr_counts:
                same_cnt = nbr_counts.get(cur, 0)
                best_lbl, best_cnt = max(nbr_counts.items(), key=lambda kv: kv[1])
                if same_cnt <= 1 and best_lbl != cur and best_cnt >= 2:
                    labels[pid] = best_lbl
                    changed = True
        if not changed:
            break

    # Absorb any tiny (<= 3 faces) 3D-disconnected sheet pocket into its largest neighbor
    visited: set[int] = set()
    comps: list[tuple[str, list[int]]] = []
    for pid in hand_polys:
        if pid in visited:
            continue
        lbl = labels[pid]
        stack = [pid]
        comp: list[int] = []
        visited.add(pid)
        while stack:
            c_id = stack.pop()
            comp.append(c_id)
            for e in bm.faces[c_id].edges:
                for nf in e.link_faces:
                    if nf.index in hand_polys and nf.index not in visited and labels[nf.index] == lbl:
                        visited.add(nf.index)
                        stack.append(nf.index)
        comps.append((lbl, comp))

    for lbl, comp in comps:
        if len(comp) <= 3:
            nbr_lbls: dict[str, int] = {}
            for pid in comp:
                for e in bm.faces[pid].edges:
                    for nf in e.link_faces:
                        if nf.index in hand_polys and labels[nf.index] != lbl:
                            nl = labels[nf.index]
                            nbr_lbls[nl] = nbr_lbls.get(nl, 0) + 1
            if nbr_lbls:
                target_lbl = max(nbr_lbls.items(), key=lambda kv: kv[1])[0]
                for pid in comp:
                    labels[pid] = target_lbl

    # Mark clean seams only along dorsal/palmar/wrist_cap sheet boundaries
    for e in bm.edges:
        in_hand = [f for f in e.link_faces if f.index in hand_polys]
        if not in_hand:
            continue
        if len(e.link_faces) != 2 or len(in_hand) != 2:
            e.seam = True
        else:
            fa, fb = e.link_faces[0], e.link_faces[1]
            e.seam = labels[fa.index] != labels[fb.index]

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    _unwrap_freeform_polys_edit_mode(obj, hand_polys, margin=margin, method="ANGLE_BASED")
    _untangle_uv_bounded(mesh, sorted(hand_polys), passes=2, area_thresh=1e-9)
    _hinge_unfold_flipped(obj, hand_polys, area_thresh=1e-9, clamp_uv=False)
    return f"{obj.name}: welded fragmented pre-unwrapped hand UVs ({stats.get('tiny_fragment_islands', 0)} fragments -> continuous sheets)"


def _unwrap_shells_cleanly(objects: list[bpy.types.Object], margin: float) -> list[str]:
    """Unwrap freeform meshes via chart-segmented ANGLE_BASED + minimize_stretch + bounded untangle + hinge unfold."""
    notes: list[str] = []
    for obj in objects:
        mesh = obj.data
        _ensure_uv_layer(mesh, UV_LAYER_NAME)
        pre_set = _get_preunwrapped_poly_set(obj)
        if pre_set:
            repair_note = _repair_preunwrapped_hand_uvs(obj, pre_set, margin=margin)
            if repair_note:
                notes.append(repair_note)
        free_polys = {p.index for p in mesh.polygons if p.index not in pre_set}
        if not free_polys:
            notes.append(f"{obj.name}: preserved pre-unwrapped tube UVs")
            continue

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        v_shells = _count_vertex_shells(bm, free_polys)
        max_budget = max(76, v_shells * 6 - 4)
        charts = _build_freeform_charts(bm, free_polys)
        _mark_chart_seams(bm, free_polys, charts)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

        _unwrap_freeform_polys_edit_mode(obj, free_polys, margin=margin, method="ANGLE_BASED")
        _untangle_uv_bounded(mesh, sorted(free_polys), passes=16, area_thresh=1e-9)

        uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
        uv_flat = np.empty(len(uv_layer.data) * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv_flat)
        uvs = uv_flat.reshape(-1, 2).astype(np.float64)

        good: list[list[int]] = []
        bad: list[tuple[float, list[int]]] = []
        for ch in charts:
            fl, md, ov = _chart_uv_metrics(mesh, uvs, ch)
            if fl <= 8 and md <= 12.0 and ov <= 0.22:
                good.append(ch)
            else:
                bad.append((ov, ch))

        ortho_count = 0
        if bad:
            bad_polys = {pid for _, ch in bad for pid in ch}
            _unwrap_freeform_polys_edit_mode(obj, bad_polys, margin=margin, method="CONFORMAL")
            _untangle_uv_bounded(mesh, sorted(bad_polys), passes=12, area_thresh=1e-9)

            uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
            uv_flat = np.empty(len(uv_layer.data) * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", uv_flat)
            uvs = uv_flat.reshape(-1, 2).astype(np.float64)

            still_bad: list[tuple[float, list[int]]] = []
            for _, ch in bad:
                fl, md, ov = _chart_uv_metrics(mesh, uvs, ch)
                if fl <= 8 and md <= 12.0 and ov <= 0.22:
                    good.append(ch)
                else:
                    still_bad.append((ov, ch))

            if still_bad:
                bm2 = bmesh.new()
                bm2.from_mesh(mesh)
                bm2.faces.ensure_lookup_table()
                cur_cnt = len(good) + len(still_bad)
                final_sub: list[list[int]] = []
                for ov, ch in sorted(still_bad, key=lambda x: -x[0]):
                    if ov > 0.10 and cur_cnt < max_budget and len(ch) >= 16:
                        subs = _split_folded_chart_hemispheres(bm2, ch)
                        if len(subs) > 1 and cur_cnt + len(subs) - 1 <= max_budget:
                            final_sub.extend(subs)
                            cur_cnt += len(subs) - 1
                            continue
                    final_sub.append(ch)
                charts = good + final_sub
                _mark_chart_seams(bm2, free_polys, charts)
                good_scales = []
                for g_ch in good:
                    a3_g = sum(max(float(mesh.polygons[pid].area), 1e-12) for pid in g_ch)
                    auv_g = sum(
                        max(abs(_poly_signed_uv_area(uvs, mesh.polygons[pid].loop_start, mesh.polygons[pid].loop_total)), 1e-12)
                        for pid in g_ch
                    )
                    if a3_g > 1e-10 and auv_g > 1e-12:
                        good_scales.append(math.sqrt(auv_g / a3_g))
                ortho_scale = float(np.median(good_scales)) if good_scales else 1.0
                uv_bm = bm2.loops.layers.uv.verify()
                for ch in final_sub:
                    _project_chart_ortho_1to1(bm2, uv_bm, ch, scale=ortho_scale)
                    ortho_count += 1
                bm2.to_mesh(mesh)
                bm2.free()
                mesh.update()
                sub_pids = sorted({pid for ch in final_sub for pid in ch})
                _untangle_uv_bounded(mesh, sub_pids, passes=12, area_thresh=1e-9)

        _hinge_unfold_flipped(obj, free_polys, area_thresh=1e-9, clamp_uv=False)
        notes.append(
            f"{obj.name}: unwrapped {len(charts)} chart(s) across {len(free_polys)} freeform poly(s) "
            f"(ortho_fallback={ortho_count})"
        )
    return notes


def _post_pack_uv_cleanup(objects: list[bpy.types.Object]) -> None:
    """Resolve any float32 quantization flips after packing without creating new islands."""
    for obj in objects:
        pre_set = _get_preunwrapped_poly_set(obj)
        free_polys = {p.index for p in obj.data.polygons if p.index not in pre_set}
        if free_polys:
            _hinge_unfold_flipped(obj, free_polys, area_thresh=0.0, clamp_uv=True)
    _fix_flipped_uv_faces(objects)


def _compute_uv_island_stats(mesh: bpy.types.Mesh, uv_layer: bpy.types.MeshUVLoopLayer) -> dict:
    """Count connected UV islands, tiny fragment islands (<=2 faces), and 3D shell count."""
    n_polys = len(mesh.polygons)
    if n_polys == 0 or len(uv_layer.data) == 0:
        return {
            "shell_count": 0,
            "island_count": 0,
            "tiny_fragment_islands": 0,
            "tiny_fragment_ratio": 0.0,
        }

    uv_flat = np.empty(len(uv_layer.data) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape(-1, 2)

    # 3D shells via vertex adjacency
    parent_3d = list(range(n_polys))

    def find_3d(x: int) -> int:
        while parent_3d[x] != x:
            parent_3d[x] = parent_3d[parent_3d[x]]
            x = parent_3d[x]
        return x

    def union_3d(a: int, b: int) -> None:
        ra, rb = find_3d(a), find_3d(b)
        if ra != rb:
            parent_3d[rb] = ra

    # UV islands via (vertex_index, quantized_uv) key
    parent_uv = list(range(n_polys))

    def find_uv(x: int) -> int:
        while parent_uv[x] != x:
            parent_uv[x] = parent_uv[parent_uv[x]]
            x = parent_uv[x]
        return x

    def union_uv(a: int, b: int) -> None:
        ra, rb = find_uv(a), find_uv(b)
        if ra != rb:
            parent_uv[rb] = ra

    vert_first_poly: dict[int, int] = {}
    uv_vert_first_poly: dict[tuple[int, int, int], int] = {}

    for p in mesh.polygons:
        pid = p.index
        s = p.loop_start
        for k, vi in enumerate(p.vertices):
            prev_3d = vert_first_poly.get(vi)
            if prev_3d is None:
                vert_first_poly[vi] = pid
            else:
                union_3d(prev_3d, pid)

            u_q = int(round(float(uvs[s + k, 0]) * 10000.0))
            v_q = int(round(float(uvs[s + k, 1]) * 10000.0))
            key = (vi, u_q, v_q)
            prev_uv = uv_vert_first_poly.get(key)
            if prev_uv is None:
                uv_vert_first_poly[key] = pid
            else:
                union_uv(prev_uv, pid)

    shells = {find_3d(i) for i in range(n_polys)}
    island_sizes: dict[int, int] = {}
    for i in range(n_polys):
        root = find_uv(i)
        island_sizes[root] = island_sizes.get(root, 0) + 1

    island_count = len(island_sizes)
    tiny_fragments = sum(1 for sz in island_sizes.values() if sz <= 2)
    tiny_ratio = (tiny_fragments / island_count) if island_count > 0 else 0.0

    return {
        "shell_count": len(shells),
        "island_count": island_count,
        "tiny_fragment_islands": tiny_fragments,
        "tiny_fragment_ratio": round(tiny_ratio, 4),
    }


def unwrap_and_pack_atlas(
    retopo_objects: dict,
    atlas_mode: str = "BY_PART_ATLAS",
    face_texel_boost: float = 2.0,
    margin: float = 0.015,
    texture_size: int = 2048,
) -> dict:
    """Unwrap and pack retopo meshes into BY_PART_ATLAS (default), TWO_ATLAS, or SINGLE_ATLAS.

    - BY_PART_ATLAS (default):
      * Atlas_Face: face
      * Atlas_Body: body_skin
      * Atlas_Clothes: clothes
      * Atlas_Hair: hair
      * Atlas_Shoes_Acc: shoes_socks + accessories
    - TWO_ATLAS:
      * Atlas_Face: face
      * Atlas_BodyClothes: all non-face objects packed together
    - SINGLE_ATLAS:
      * Atlas_Main: face (boosted by `face_texel_boost`) + all non-face packed together
    """
    if atlas_mode not in ATLAS_MODES:
        return make_report(
            "lida.retopo.uv_pack.v1",
            status="error",
            warnings=[f"Unsupported atlas_mode: {atlas_mode}"],
        )

    pairs = _flatten_retopo_objects(retopo_objects)
    if not pairs:
        return make_report(
            "lida.retopo.uv_pack.v1",
            status="error",
            warnings=["No valid mesh objects provided in retopo_objects"],
        )

    face_objs: list[bpy.types.Object] = []
    non_face_by_cat: dict[str, list[bpy.types.Object]] = {}
    non_face_objs: list[bpy.types.Object] = []
    seam_reports: list[dict] = []

    for cat, obj in pairs:
        eff_cat = _get_category(obj, cat)
        if _is_face_obj(obj, eff_cat):
            face_objs.append(obj)
            seam_reports.append(mark_clean_seams(obj, category="face"))
        else:
            non_face_objs.append(obj)
            non_face_by_cat.setdefault(eff_cat, []).append(obj)
            pre_polys = _get_preunwrapped_poly_set(obj)
            if len(pre_polys) < len(obj.data.polygons) and not any(e.use_seam for e in obj.data.edges):
                seam_reports.append(mark_clean_seams(obj, category=eff_cat))

    for fobj in face_objs:
        _normalize_face_uv_atlas(fobj, margin=margin)

    atlases: dict[str, list[str]] = {}
    unwrap_notes: list[str] = []

    if atlas_mode == "BY_PART_ATLAS":
        if face_objs:
            atlases["Atlas_Face"] = [o.name for o in face_objs]

        part_groups = {
            "Atlas_Body": non_face_by_cat.get("body_skin", []),
            "Atlas_Clothes": non_face_by_cat.get("clothes", []),
            "Atlas_Hair": non_face_by_cat.get("hair", []),
            "Atlas_Shoes_Acc": non_face_by_cat.get("shoes_socks", []) + non_face_by_cat.get("accessories", []),
        }
        mapped_names = {o.name for lst in part_groups.values() for o in lst}
        extra_objs = [o for o in non_face_objs if o.name not in mapped_names]
        if extra_objs:
            part_groups["Atlas_Shoes_Acc"].extend(extra_objs)

        for atlas_name, grp_objs in part_groups.items():
            if not grp_objs:
                continue
            unwrap_notes.extend(_unwrap_shells_cleanly(grp_objs, margin=margin))
            _pack_uv_islands_python(grp_objs, margin=margin)
            _post_pack_uv_cleanup(grp_objs)
            atlases[atlas_name] = [o.name for o in grp_objs]

    elif atlas_mode == "TWO_ATLAS":
        if face_objs:
            atlases["Atlas_Face"] = [o.name for o in face_objs]
        if non_face_objs:
            unwrap_notes.extend(_unwrap_shells_cleanly(non_face_objs, margin=margin))
            _pack_uv_islands_python(non_face_objs, margin=margin)
            _post_pack_uv_cleanup(non_face_objs)
            atlases["Atlas_BodyClothes"] = [o.name for o in non_face_objs]

    else:  # SINGLE_ATLAS
        if non_face_objs:
            unwrap_notes.extend(_unwrap_shells_cleanly(non_face_objs, margin=margin))
        all_objs = face_objs + non_face_objs
        boost = max(0.5, float(face_texel_boost))
        whole_set = set(range(len(face_objs)))
        boost_map = {idx: boost for idx in whole_set}
        _pack_uv_islands_python(
            all_objs,
            margin=margin,
            whole_box_objects=whole_set,
            object_texel_boosts=boost_map,
        )
        _post_pack_uv_cleanup(non_face_objs)
        atlases["Atlas_Main"] = [o.name for o in all_objs]

    all_objs = face_objs + non_face_objs
    uv_audit = audit_uv_quality(all_objs)

    return make_report(
        "lida.retopo.uv_pack.v1",
        status=uv_audit.get("status", "ok"),
        warnings=list(uv_audit.get("warnings", [])),
        unverified=list(uv_audit.get("unverified", [])),
        atlas_mode=atlas_mode,
        texture_size=int(texture_size),
        margin=float(margin),
        face_texel_boost=float(face_texel_boost),
        atlases=atlases,
        seam_reports=seam_reports,
        unwrap_notes=unwrap_notes,
        uv_audit=uv_audit,
    )


def audit_uv_quality(mesh_objects: Iterable[bpy.types.Object]) -> dict:
    """Compute UV quality metrics, island fragmentation stats, and anti-sand-grain warnings."""
    objs = [o for o in mesh_objects if o is not None and getattr(o, "type", None) == "MESH"]
    if not objs:
        return make_report(
            "lida.retopo.uv_audit.v1",
            status="warning",
            warnings=["No mesh objects supplied for UV audit"],
            meshes={},
        )

    per_mesh: dict[str, dict] = {}
    warnings: list[str] = []
    total_flipped = 0
    max_oob_rate = 0.0
    max_tiny_ratio = 0.0

    for obj in objs:
        mesh = obj.data
        uv_layer = mesh.uv_layers.get(UV_LAYER_NAME) or mesh.uv_layers.active
        if uv_layer is None or len(uv_layer.data) == 0:
            warnings.append(f"{obj.name}: UV layer missing or empty")
            per_mesh[obj.name] = {
                "uv_missing": True,
                "out_of_bounds_rate": 1.0,
                "flipped_faces": 0,
                "distortion": None,
                "uv_coverage": 0.0,
                "shell_count": 0,
                "island_count": 0,
                "tiny_fragment_islands": 0,
                "tiny_fragment_ratio": 0.0,
            }
            continue

        n_verts = len(mesh.vertices)
        verts_3d = np.empty(n_verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", verts_3d)
        verts_3d = verts_3d.reshape(-1, 3)

        n_loops = len(uv_layer.data)
        loop_uvs = np.empty(n_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", loop_uvs)
        loop_uvs = loop_uvs.astype(np.float64).reshape(-1, 2)

        polys = [tuple(p.vertices) for p in mesh.polygons]
        metrics = math_utils.compute_uv_metrics(verts_3d, polys, loop_uvs)
        island_stats = _compute_uv_island_stats(mesh, uv_layer)
        per_mesh[obj.name] = {"uv_missing": False, **metrics, **island_stats}

        oob = float(metrics.get("out_of_bounds_rate", metrics.get("outside_rate", 0.0)))
        flipped = int(metrics.get("flipped_faces", metrics.get("flipped_count", 0)))
        max_oob_rate = max(max_oob_rate, oob)
        total_flipped += flipped
        max_tiny_ratio = max(max_tiny_ratio, float(island_stats["tiny_fragment_ratio"]))

        if oob > 1e-4:
            warnings.append(f"{obj.name}: UV out-of-bounds rate {oob:.4f}")
        if flipped > 0:
            warnings.append(f"{obj.name}: {flipped} flipped UV faces")

        if not _is_face_obj(obj):
            isl = island_stats["island_count"]
            sh = island_stats["shell_count"]
            tr = island_stats["tiny_fragment_ratio"]
            if isl > max(80, sh * 6):
                warnings.append(f"{obj.name}: excessive UV fragmentation (island_count={isl}, shells={sh})")
            if tr > 0.25:
                warnings.append(f"{obj.name}: tiny_fragment_ratio {tr:.3f} > 0.25")

    status = "warning" if warnings else "ok"
    return make_report(
        "lida.retopo.uv_audit.v1",
        status=status,
        warnings=warnings,
        meshes=per_mesh,
        summary={
            "object_count": len(objs),
            "total_flipped_faces": total_flipped,
            "max_out_of_bounds_rate": max_oob_rate,
            "max_tiny_fragment_ratio": max_tiny_ratio,
        },
    )


def _get_or_create_checker_material() -> bpy.types.Material:
    img = bpy.data.images.get(_CHECKER_IMAGE_NAME)
    if img is None:
        img = bpy.data.images.new(_CHECKER_IMAGE_NAME, width=1024, height=1024, alpha=False)
        img.generated_type = "COLOR_GRID"

    mat = bpy.data.materials.get(_CHECKER_MAT_NAME)
    if mat is None:
        mat = bpy.data.materials.new(_CHECKER_MAT_NAME)
    tree = _ensure_node_tree(mat)
    tree.nodes.clear()

    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tex = tree.nodes.new("ShaderNodeTexImage")
    uv_node = tree.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = UV_LAYER_NAME
    tex.image = img

    bsdf.inputs["Roughness"].default_value = 0.7
    tree.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def toggle_uv_checker(mesh_objects: Iterable[bpy.types.Object], enable: bool = True) -> dict:
    """Toggle a non-destructive UV color-grid checker material on mesh_objects."""
    objs = [o for o in mesh_objects if o is not None and getattr(o, "type", None) == "MESH"]
    affected: list[str] = []

    if enable:
        checker_mat = _get_or_create_checker_material()
        for obj in objs:
            if _CHECKER_BACKUP_PROP not in obj:
                orig = [slot.material.name if slot.material else None for slot in obj.material_slots]
                obj[_CHECKER_BACKUP_PROP] = json.dumps(orig)
            if len(obj.material_slots) == 0:
                obj.data.materials.append(checker_mat)
            else:
                for slot in obj.material_slots:
                    slot.material = checker_mat
            affected.append(obj.name)
    else:
        for obj in objs:
            if _CHECKER_BACKUP_PROP in obj:
                try:
                    orig = json.loads(obj[_CHECKER_BACKUP_PROP])
                except Exception:
                    orig = []
                if len(orig) == 0:
                    obj.data.materials.clear()
                else:
                    for idx, mat_name in enumerate(orig):
                        if idx < len(obj.material_slots):
                            obj.material_slots[idx].material = bpy.data.materials.get(mat_name) if mat_name else None
                del obj[_CHECKER_BACKUP_PROP]
                affected.append(obj.name)

    return make_report(
        "lida.retopo.uv_checker.v1",
        status="ok",
        enabled=bool(enable),
        affected_objects=affected,
    )
