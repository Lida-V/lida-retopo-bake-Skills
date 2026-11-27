# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""V2 mouth & eye topology construction, biharmonic U-shape/blink shape keys, and validation."""

from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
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
    VG_SW_MOUTH_RIM,
    VG_SW_PROTECT,
    make_report,
)
from .math_utils import biharmonic_interpolate, ellipse_mouth_profile, gaussian_width_warp


def _vg_index_set(mesh_obj, group_name: str) -> set[int]:
    """Return set of vertex indices belonging to ``group_name`` with weight > 0."""
    vg = mesh_obj.vertex_groups.get(group_name)
    if vg is None:
        return set()
    g_idx = vg.index
    return {
        i
        for i, v in enumerate(mesh_obj.data.vertices)
        if any(g.group == g_idx and g.weight > 0.0 for g in v.groups)
    }


def _ensure_material_slot(mesh_obj, mat_name: str, default_color: tuple[float, float, float, float]) -> int:
    """Return material slot index for ``mat_name``, creating material/slot if absent."""
    for idx, m in enumerate(mesh_obj.data.materials):
        if m is not None and m.name == mat_name:
            return idx
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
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
        bsdf.inputs["Base Color"].default_value = default_color
    mesh_obj.data.materials.append(mat)
    return len(mesh_obj.data.materials) - 1


def _order_boundary_loop(edges: list[bmesh.types.BMEdge]) -> list[bmesh.types.BMVert]:
    """Order connected boundary edges into a closed CCW vertex loop from -Y."""
    if not edges:
        return []
    adj: dict[bmesh.types.BMVert, list[bmesh.types.BMVert]] = {}
    for e in edges:
        v0, v1 = e.verts[0], e.verts[1]
        adj.setdefault(v0, []).append(v1)
        adj.setdefault(v1, []).append(v0)

    start = min(adj.keys(), key=lambda v: (v.co.x, v.co.z))
    loop = [start]
    prev = None
    cur = start
    for _ in range(len(edges)):
        nbrs = [n for n in adj[cur] if n != prev]
        if not nbrs:
            break
        nxt = nbrs[0]
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt

    area2 = 0.0
    n = len(loop)
    for k in range(n):
        a = loop[k].co
        b = loop[(k + 1) % n].co
        area2 += a.x * b.z - b.x * a.z
    if area2 < 0.0:
        loop.reverse()
    return loop


def _add_quad_tongue(
    bm: bmesh.types.BMesh,
    cx: float,
    mouth_y: float,
    mouth_z: float,
    mouth_hw: float,
    fold_depth: float,
    cavity_depth: float,
    mat_idx: int,
    uv_layer,
) -> set[bmesh.types.BMVert]:
    """Create a closed-manifold 100%-quad 3D dome tongue inside ``bm``."""
    t_nx, t_ny = 4, 3
    t_rx = 0.56 * max(mouth_hw, 0.005)
    t_y0 = mouth_y + fold_depth + 0.0045
    t_y1 = mouth_y + fold_depth + max(cavity_depth, 0.012) - 0.003
    t_z_base = mouth_z - 0.0040
    t_z_thick = 0.0026

    t_top: dict[tuple[int, int], bmesh.types.BMVert] = {}
    t_bot: dict[tuple[int, int], bmesh.types.BMVert] = {}
    tongue_verts: set[bmesh.types.BMVert] = set()

    for j in range(t_ny + 1):
        vf = j / t_ny
        y_p = (1.0 - vf) * t_y0 + vf * t_y1
        w_taper = 0.72 + 0.28 * math.sin(0.5 * math.pi * min(1.0, 0.35 + 0.65 * vf))
        for i in range(t_nx + 1):
            uf = (i / t_nx) * 2.0 - 1.0
            x_p = cx + uf * t_rx * w_taper
            dome = max(0.0, 1.0 - uf * uf) * math.sin(math.pi * (0.15 + 0.70 * vf))
            vt = bm.verts.new((x_p, y_p, t_z_base + 0.001 + t_z_thick * dome))
            vb = bm.verts.new((x_p, y_p, t_z_base - 0.0012 * (0.4 + 0.6 * dome)))
            t_top[(i, j)] = vt
            t_bot[(i, j)] = vb
            tongue_verts.add(vt)
            tongue_verts.add(vb)

    for j in range(t_ny):
        for i in range(t_nx):
            u0 = 0.845 + 0.11 * (i / t_nx)
            u1 = 0.845 + 0.11 * ((i + 1) / t_nx)
            v0 = 0.13 + 0.065 * (j / t_ny)
            v1 = 0.13 + 0.065 * ((j + 1) / t_ny)
            ft = bm.faces.new((t_top[(i, j)], t_top[(i + 1, j)], t_top[(i + 1, j + 1)], t_top[(i, j + 1)]))
            ft.material_index = mat_idx
            for lp, uv in zip(ft.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv

            vb0 = 0.045 + 0.055 * (j / t_ny)
            vb1 = 0.045 + 0.055 * ((j + 1) / t_ny)
            fb = bm.faces.new((t_bot[(i, j)], t_bot[(i, j + 1)], t_bot[(i + 1, j + 1)], t_bot[(i + 1, j)]))
            fb.material_index = mat_idx
            for lp, uv in zip(fb.loops, ((u1, vb0), (u1, vb1), (u0, vb1), (u0, vb0))):
                lp[uv_layer].uv = uv

    perim = (
        [(i, 0) for i in range(t_nx)]
        + [(t_nx, j) for j in range(t_ny)]
        + [(i, t_ny) for i in range(t_nx, 0, -1)]
        + [(0, j) for j in range(t_ny, 0, -1)]
    )
    plen = len(perim)
    for k in range(plen):
        a = perim[k]
        b = perim[(k + 1) % plen]
        fs = bm.faces.new((t_bot[a], t_bot[b], t_top[b], t_top[a]))
        fs.material_index = mat_idx
        u0 = 0.845 + 0.11 * (k / plen)
        u1 = 0.845 + 0.11 * ((k + 1) / plen)
        for lp, uv in zip(fs.loops, ((u0, 0.105), (u1, 0.105), (u1, 0.122), (u0, 0.122))):
            lp[uv_layer].uv = uv

    return tongue_verts


def build_mouth_cavity_on_edges(
    mesh_obj,
    mouth_edge_indices: list[int] | None = None,
    fold_depth: float = 0.004,
    cavity_depth: float = 0.020,
    add_tongue: bool = True,
) -> dict:
    """Build or verify a 2-stage mouth inner pocket + 3D dome tongue on ``mesh_obj``."""
    existing_cav = _vg_index_set(mesh_obj, VG_MOUTH_CAVITY)
    existing_fold = _vg_index_set(mesh_obj, VG_MOUTH_INNER_FOLD)
    existing_tongue = _vg_index_set(mesh_obj, VG_MOUTH_TONGUE)

    if existing_cav and existing_fold:
        bm = bmesh.new()
        bm.from_mesh(mesh_obj.data)
        wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
        bm.free()
        return make_report(
            "lida_retopo_bake.mouth_build.v1",
            status="ok",
            object_name=mesh_obj.name,
            already_present=True,
            inner_fold_verts=len(existing_fold),
            cavity_verts=len(existing_cav),
            tongue_verts=len(existing_tongue),
            wire_edges=wire_edges,
        )

    mat_skin_idx = _ensure_material_slot(mesh_obj, MAT_FACE_SKIN, (0.85, 0.72, 0.68, 1.0))
    mat_cav_idx = _ensure_material_slot(mesh_obj, MAT_MOUTH_INTERIOR, (0.16, 0.05, 0.06, 1.0))
    mat_tongue_idx = _ensure_material_slot(mesh_obj, MAT_MOUTH_TONGUE, (0.72, 0.36, 0.38, 1.0))

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.get(UV_LAYER_NAME) or bm.loops.layers.uv.new(UV_LAYER_NAME)

    if mouth_edge_indices:
        slit_edges = [bm.edges[i] for i in mouth_edge_indices if 0 <= int(i) < len(bm.edges)]
    else:
        xs = [v.co.x for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        cx = 0.5 * (min(xs) + max(xs))
        w = max(max(xs) - min(xs), 1e-4)
        z0, z1 = min(zs), max(zs)
        h = max(z1 - z0, 1e-4)
        y0, y1 = min(ys), max(ys)
        d = max(y1 - y0, 1e-4)
        target_z = z0 + 0.28 * h
        slit_edges = [
            e
            for e in bm.edges
            if len(e.link_faces) == 2
            and abs(0.5 * (e.verts[0].co.x + e.verts[1].co.x) - cx) <= 0.18 * w
            and abs(0.5 * (e.verts[0].co.z + e.verts[1].co.z) - target_z) <= 0.06 * h
            and 0.5 * (e.verts[0].co.y + e.verts[1].co.y) <= y0 + 0.38 * d
            and abs(e.verts[0].co.z - e.verts[1].co.z) <= 0.5 * abs(e.verts[0].co.x - e.verts[1].co.x) + 1e-5
        ]

    if not slit_edges:
        bm.free()
        return make_report(
            "lida_retopo_bake.mouth_build.v1",
            status="warning",
            warnings=["No mouth slit edges found to open cavity."],
            object_name=mesh_obj.name,
            already_present=False,
        )

    old_bnd_edges = {e for e in bm.edges if len(e.link_faces) == 1}
    bmesh.ops.split_edges(bm, edges=slit_edges)

    wire = [e for e in bm.edges if len(e.link_faces) == 0]
    if wire:
        bmesh.ops.delete(bm, geom=wire, context="EDGES")
    loose = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    new_bnd_edges = [e for e in bm.edges if len(e.link_faces) == 1 and e not in old_bnd_edges]
    rim_loop = _order_boundary_loop(new_bnd_edges)
    if len(rim_loop) < 4:
        bm.free()
        return make_report(
            "lida_retopo_bake.mouth_build.v1",
            status="warning",
            warnings=["Split mouth slit did not form a valid closed boundary loop."],
            object_name=mesh_obj.name,
        )

    cx = float(np.mean([v.co.x for v in rim_loop]))
    mouth_y = float(np.mean([v.co.y for v in rim_loop]))
    mouth_z = float(np.mean([v.co.z for v in rim_loop]))
    mouth_hw = float(max(abs(v.co.x - cx) for v in rim_loop))

    fold_verts: set[bmesh.types.BMVert] = set()
    cav_verts: set[bmesh.types.BMVert] = set()
    rim_verts: set[bmesh.types.BMVert] = set(rim_loop)

    m_len = len(rim_loop)
    prev_loop = rim_loop
    fold_loop: list[bmesh.types.BMVert] = []
    for v in prev_loop:
        side = 1.0 if v.co.z >= mouth_z else -1.0
        nv = bm.verts.new((v.co.x * 0.98 + cx * 0.02, v.co.y + fold_depth, v.co.z + side * 0.0012))
        fold_verts.add(nv)
        fold_loop.append(nv)
    for k in range(m_len):
        kn = (k + 1) % m_len
        f = bm.faces.new((prev_loop[k], prev_loop[kn], fold_loop[kn], fold_loop[k]))
        f.material_index = mat_skin_idx
        ang0 = (k / m_len) * 2.0 * math.pi
        ang1 = ((k + 1) / m_len) * 2.0 * math.pi
        for lp, uv in zip(
            f.loops,
            (
                (0.52 + 0.09 * math.cos(ang0), 0.12 + 0.07 * math.sin(ang0)),
                (0.52 + 0.09 * math.cos(ang1), 0.12 + 0.07 * math.sin(ang1)),
                (0.52 + 0.06 * math.cos(ang1), 0.12 + 0.05 * math.sin(ang1)),
                (0.52 + 0.06 * math.cos(ang0), 0.12 + 0.05 * math.sin(ang0)),
            ),
        ):
            lp[uv_layer].uv = uv
    prev_loop = fold_loop

    for step, (df, ws, zs) in enumerate(((0.4, 0.90, 0.0035), (1.0, 0.72, 0.0065))):
        cur_loop: list[bmesh.types.BMVert] = []
        for v in prev_loop:
            side = 1.0 if v.co.z >= mouth_z else -1.0
            nv = bm.verts.new(
                (cx + (v.co.x - cx) * ws, mouth_y + fold_depth + cavity_depth * df, mouth_z + side * zs)
            )
            cav_verts.add(nv)
            cur_loop.append(nv)
        for k in range(m_len):
            kn = (k + 1) % m_len
            f = bm.faces.new((prev_loop[k], prev_loop[kn], cur_loop[kn], cur_loop[k]))
            f.material_index = mat_cav_idx
            ang0 = (k / m_len) * 2.0 * math.pi
            ang1 = ((k + 1) / m_len) * 2.0 * math.pi
            r0 = 0.07 - 0.02 * step
            r1 = 0.05 - 0.02 * step
            for lp, uv in zip(
                f.loops,
                (
                    (0.73 + r0 * math.cos(ang0), 0.12 + r0 * math.sin(ang0)),
                    (0.73 + r0 * math.cos(ang1), 0.12 + r0 * math.sin(ang1)),
                    (0.73 + r1 * math.cos(ang1), 0.12 + r1 * math.sin(ang1)),
                    (0.73 + r1 * math.cos(ang0), 0.12 + r1 * math.sin(ang0)),
                ),
            ):
                lp[uv_layer].uv = uv
        prev_loop = cur_loop

    back_center = bm.verts.new((cx, mouth_y + fold_depth + cavity_depth + 0.002, mouth_z))
    cav_verts.add(back_center)
    if m_len >= 6 and m_len % 2 == 0:
        half = m_len // 2
        for k in range(1, half - 1):
            a = prev_loop[k]
            b = prev_loop[k + 1]
            c = prev_loop[m_len - 1 - k]
            d = prev_loop[m_len - k]
            if len({a, b, c, d}) == 4:
                fc = bm.faces.new((a, b, c, d))
                fc.material_index = mat_cav_idx
                for lp in fc.loops:
                    lp[uv_layer].uv = (0.73, 0.12)
        bmesh.ops.delete(bm, geom=[back_center], context="VERTS")
        cav_verts.discard(back_center)
    else:
        for k in range(m_len):
            kn = (k + 1) % m_len
            fc = bm.faces.new((prev_loop[k], prev_loop[kn], back_center))
            fc.material_index = mat_cav_idx
            for lp in fc.loops:
                lp[uv_layer].uv = (0.73, 0.12)

    tongue_verts: set[bmesh.types.BMVert] = set()
    if add_tongue:
        tongue_verts = _add_quad_tongue(
            bm, cx, mouth_y, mouth_z, mouth_hw, fold_depth, cavity_depth, mat_tongue_idx, uv_layer
        )

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.normal_update()
    vert_to_idx = {v: v.index for v in bm.verts}
    wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)

    bm.to_mesh(mesh_obj.data)
    bm.free()
    mesh_obj.data.update()

    def _assign_vg(vg_name: str, v_indices: list[int]) -> None:
        vg = mesh_obj.vertex_groups.get(vg_name) or mesh_obj.vertex_groups.new(name=vg_name)
        if v_indices:
            vg.add(v_indices, 1.0, "REPLACE")

    _assign_vg(VG_SW_MOUTH_RIM, sorted(vert_to_idx[v] for v in rim_verts if v in vert_to_idx))
    _assign_vg(VG_MOUTH_INNER_FOLD, sorted(vert_to_idx[v] for v in fold_verts if v in vert_to_idx))
    _assign_vg(VG_MOUTH_CAVITY, sorted(vert_to_idx[v] for v in cav_verts if v in vert_to_idx))
    _assign_vg(VG_MOUTH_TONGUE, sorted(vert_to_idx[v] for v in tongue_verts if v in vert_to_idx))
    _assign_vg(
        VG_SW_PROTECT,
        sorted(vert_to_idx[v] for v in (fold_verts | cav_verts | tongue_verts) if v in vert_to_idx),
    )

    return make_report(
        "lida_retopo_bake.mouth_build.v1",
        status="ok",
        object_name=mesh_obj.name,
        already_present=False,
        inner_fold_verts=len(fold_verts),
        cavity_verts=len(cav_verts),
        tongue_verts=len(tongue_verts),
        wire_edges=wire_edges,
    )


def _outer_surface_bvh_from_coords(me, coords: np.ndarray, exclude_verts: set[int]) -> BVHTree | None:
    """Build a local-space BVHTree of outer skin polygons using ``coords``."""
    bm = bmesh.new()
    v_map: dict[int, bmesh.types.BMVert] = {}
    for p in me.polygons:
        if any(vi in exclude_verts for vi in p.vertices):
            continue
        f_verts = []
        for vi in p.vertices:
            if vi not in v_map:
                v_map[vi] = bm.verts.new(coords[vi].tolist())
            f_verts.append(v_map[vi])
        try:
            bm.faces.new(f_verts)
        except ValueError:
            pass
    if len(bm.faces) == 0:
        bm.free()
        return None
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _extract_outer_skin_graph(me, basis_coords: np.ndarray, interior_all: set[int]):
    """Extract outer skin subgraph (vertices, faces, perimeter vertex indices)."""
    n_verts = len(basis_coords)
    outer_indices = [i for i in range(n_verts) if i not in interior_all]
    global_to_outer = {g: loc for loc, g in enumerate(outer_indices)}
    outer_verts = basis_coords[outer_indices]
    outer_faces: list[tuple[int, ...]] = []
    outer_bnd_edges: dict[tuple[int, int], int] = {}
    for p in me.polygons:
        if any(vi in interior_all for vi in p.vertices):
            continue
        mapped = tuple(global_to_outer[int(vi)] for vi in p.vertices)
        outer_faces.append(mapped)
        m_n = len(mapped)
        for k in range(m_n):
            a, b = mapped[k], mapped[(k + 1) % m_n]
            ek = (a, b) if a < b else (b, a)
            outer_bnd_edges[ek] = outer_bnd_edges.get(ek, 0) + 1
    outer_perimeter = {v for ek, cnt in outer_bnd_edges.items() if cnt == 1 for v in ek}
    return outer_indices, global_to_outer, outer_verts, outer_faces, outer_perimeter


def create_mouth_test_shapekeys(
    face_obj,
    landmarks: dict,
    keys: tuple[str, ...] = ("mouth_open_aa", "mouth_open_ou", "mouth_smile_test"),
) -> dict:
    """Create V2 biharmonic U-shaped mouth shape keys with zero jaw displacement and zero V-kink."""
    me = face_obj.data
    if not me.shape_keys or not me.shape_keys.key_blocks:
        face_obj.shape_key_add(name="Basis", from_mix=False)

    basis_kb = me.shape_keys.key_blocks[0]
    basis_coords = np.array([kb.co[:] for kb in basis_kb.data], dtype=np.float64)
    n_verts = len(basis_coords)

    upper_set = _vg_index_set(face_obj, VG_MOUTH_UPPER)
    lower_set = _vg_index_set(face_obj, VG_MOUTH_LOWER)
    corner_l_set = _vg_index_set(face_obj, VG_MOUTH_CORNER_L)
    corner_r_set = _vg_index_set(face_obj, VG_MOUTH_CORNER_R)
    eye_rim_l = _vg_index_set(face_obj, VG_EYE_RIM_L)
    eye_rim_r = _vg_index_set(face_obj, VG_EYE_RIM_R)
    eye_wall_set = _vg_index_set(face_obj, VG_EYE_INNER_WALL)
    eye_ball_l = _vg_index_set(face_obj, VG_EYE_BALL_L)
    eye_ball_r = _vg_index_set(face_obj, VG_EYE_BALL_R)

    mouth_rim_all = _vg_index_set(face_obj, VG_SW_MOUTH_RIM) - eye_rim_l - eye_rim_r
    fold_set = _vg_index_set(face_obj, VG_MOUTH_INNER_FOLD)
    cav_set = _vg_index_set(face_obj, VG_MOUTH_CAVITY)
    tongue_set = _vg_index_set(face_obj, VG_MOUTH_TONGUE)
    jaw_set = _vg_index_set(face_obj, VG_JAW_FIXED)

    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for p in me.polygons:
        pverts = list(p.vertices)
        for a in pverts:
            for b in pverts:
                if a != b:
                    adj[a].add(b)
    bevel_set = {i for i in mouth_rim_all if adj[i] & fold_set}

    interior_all = fold_set | cav_set | tongue_set | eye_wall_set | eye_ball_l | eye_ball_r
    outer_indices, global_to_outer, outer_verts, outer_faces, outer_perimeter = _extract_outer_skin_graph(
        me, basis_coords, interior_all
    )

    inv_mat = np.array(face_obj.matrix_world.inverted(), dtype=np.float64)
    mc_loc = (inv_mat @ np.array(landmarks["mouth_center"] + [1.0], dtype=np.float64))[:3]
    chin_loc = (inv_mat @ np.array(landmarks["chin"] + [1.0], dtype=np.float64))[:3]
    nose_loc = (inv_mat @ np.array(landmarks["nose_tip"] + [1.0], dtype=np.float64))[:3]
    cx, mouth_y, mouth_z = float(mc_loc[0]), float(mc_loc[1]), float(mc_loc[2])
    hw = max(float(landmarks["mouth_half_width"]), 0.005)
    chin_z = float(chin_loc[2])
    nose_z = float(nose_loc[2])
    h_mc = max(mouth_z - chin_z, 0.012)

    # Fix ONLY actual lower jaw contour VG_JAW_FIXED, upper face, wide cheeks, eye rims, and outer perimeter
    # (removed old mouth_z - 0.56*(mouth_z-chin_z) freeze that caused lower-lip V-kink)
    zero_fixed_outer: set[int] = set()
    for loc_i, g_i in enumerate(outer_indices):
        if g_i in mouth_rim_all:
            continue
        x_i, _, z_i = outer_verts[loc_i]
        if (
            g_i in jaw_set
            or g_i in eye_rim_l
            or g_i in eye_rim_r
            or loc_i in outer_perimeter
            or z_i >= nose_z - 0.04 * max(nose_z - mouth_z, 1e-4)
            or abs(x_i - cx) >= max(2.4 * hw, 0.028)
        ):
            zero_fixed_outer.add(loc_i)

    key_presets = {
        "mouth_open_aa": {
            "upper_open": 0.16 * h_mc,
            "lower_open": -0.44 * h_mc,
            "corner_lift": 0.0,
            "width_scale": 0.96,
            "protrude_y": -0.10 * h_mc,
            "power": 0.75,
        },
        "mouth_open_ou": {
            "upper_open": 0.12 * h_mc,
            "lower_open": -0.34 * h_mc,
            "corner_lift": 0.0,
            "width_scale": 0.62,
            "protrude_y": -0.18 * h_mc,
            "power": 0.90,
        },
        "mouth_smile_test": {
            "upper_open": 0.06 * h_mc,
            "lower_open": -0.16 * h_mc,
            "corner_lift": 0.22 * h_mc,
            "width_scale": 1.15,
            "protrude_y": 0.08 * h_mc,
            "power": 0.90,
        },
    }

    created_stats: dict[str, dict] = {}
    for key_name in keys:
        cfg = key_presets.get(
            key_name,
            {
                "upper_open": 0.15 * h_mc,
                "lower_open": -0.40 * h_mc,
                "corner_lift": 0.0,
                "width_scale": 0.94,
                "protrude_y": -0.10 * h_mc,
                "power": 0.80,
            },
        )

        fixed_idx_list: list[int] = []
        fixed_disp_list: list[list[float]] = []

        for g_i in sorted(mouth_rim_all):
            if g_i not in global_to_outer:
                continue
            loc_i = global_to_outer[g_i]
            bx, by, bz = basis_coords[g_i]
            rel_x = bx - cx
            s_val = max(-1.0, min(1.0, rel_x / hw))
            prof = float(ellipse_mouth_profile(np.array([s_val]), power=cfg["power"])[0])
            x_new = float(gaussian_width_warp(np.array([rel_x]), hw, cfg["width_scale"], sigma=0.35)[0]) + cx
            dx = x_new - bx

            if g_i in corner_l_set or g_i in corner_r_set:
                dz = cfg["corner_lift"]
                dy = 0.25 * cfg["protrude_y"]
            elif g_i in upper_set:
                dz = cfg["upper_open"] * prof + cfg["corner_lift"] * (s_val ** 2)
                dy = cfg["protrude_y"] * prof
            elif g_i in lower_set or bz <= mouth_z:
                dz = cfg["lower_open"] * prof + cfg["corner_lift"] * (s_val ** 2)
                dy = cfg["protrude_y"] * prof
            else:
                dz = cfg["upper_open"] * prof
                dy = cfg["protrude_y"] * prof

            if g_i in bevel_set and (cfg["upper_open"] - cfg["lower_open"]) > 1e-4:
                dy += 0.0012 * prof
                dz *= 0.96

            fixed_idx_list.append(loc_i)
            fixed_disp_list.append([dx, dy, dz])

        for loc_i in sorted(zero_fixed_outer):
            fixed_idx_list.append(loc_i)
            fixed_disp_list.append([0.0, 0.0, 0.0])

        outer_disp = biharmonic_interpolate(
            outer_verts,
            outer_faces,
            np.asarray(fixed_idx_list, dtype=np.int64),
            np.asarray(fixed_disp_list, dtype=np.float64),
            reg=1e-3,
        )

        deformed = basis_coords.copy()
        for loc_i, g_i in enumerate(outer_indices):
            if g_i in jaw_set:
                continue
            deformed[g_i] = basis_coords[g_i] + outer_disp[loc_i]

        # Anti-self-intersection Z-order guard on lower lip outer skin vertices
        if cfg["lower_open"] < -1e-4:
            lip_lower_center_z = min(deformed[g_i, 2] for g_i in (lower_set & bevel_set) or lower_set) if lower_set else mouth_z
            for loc_i, g_i in enumerate(outer_indices):
                if g_i in jaw_set or g_i in mouth_rim_all or loc_i in zero_fixed_outer:
                    continue
                bx, _, bz = basis_coords[g_i]
                if bz < mouth_z and abs(bx - cx) <= 1.2 * hw:
                    # Any free lower-chin vertex strictly below the lower lip in Basis must stay below the deformed lower lip
                    max_allowed_z = lip_lower_center_z - 0.0005 * max(0.0, (mouth_z - bz) / h_mc)
                    if deformed[g_i, 2] > max_allowed_z:
                        deformed[g_i, 2] = max_allowed_z

        outer_bvh = _outer_surface_bvh_from_coords(me, deformed, interior_all)

        for g_i in sorted(fold_set):
            bx, by, bz = basis_coords[g_i]
            rel_x = bx - cx
            s_val = max(-1.0, min(1.0, rel_x / hw))
            prof = float(ellipse_mouth_profile(np.array([s_val]), power=cfg["power"])[0])
            x_new = float(gaussian_width_warp(np.array([rel_x]), hw, cfg["width_scale"], sigma=0.35)[0]) + cx
            side_open = cfg["upper_open"] if bz >= mouth_z else cfg["lower_open"]
            deformed[g_i, 0] = x_new
            deformed[g_i, 1] = max(by, mouth_y + 0.0022 + 0.0014 * prof)
            deformed[g_i, 2] = bz + 0.88 * side_open * prof + cfg["corner_lift"] * (s_val ** 2)

        target_hw = hw * min(1.0, cfg["width_scale"]) + 0.0018
        z_ceil = mouth_z + max(0.001, 0.72 * cfg["upper_open"])
        z_floor = mouth_z + min(-0.001, 0.72 * cfg["lower_open"])
        for g_i in sorted(cav_set):
            bx, by, bz = basis_coords[g_i]
            rel_x = bx - cx
            s_val = max(-1.0, min(1.0, rel_x / max(hw, 1e-4)))
            nx_p = cx + max(-target_hw, min(target_hw, rel_x * min(1.0, cfg["width_scale"])))
            nz_p = max(
                z_floor,
                min(
                    z_ceil,
                    bz + (0.35 * cfg["lower_open"] if bz < mouth_z else 0.25 * cfg["upper_open"]) * (1.0 - 0.5 * s_val * s_val),
                ),
            )
            ny_p = max(by, mouth_y + 0.0045)
            deformed[g_i] = (nx_p, ny_p, nz_p)

        for g_i in sorted(tongue_set):
            bx, by, bz = basis_coords[g_i]
            t_scale = max(0.55, min(1.05, cfg["width_scale"]))
            deformed[g_i] = (cx + (bx - cx) * t_scale, max(by, mouth_y + 0.0085), bz + 0.35 * cfg["lower_open"])

        if outer_bvh is not None:
            for g_i in sorted(fold_set | cav_set | tongue_set):
                co = Vector(deformed[g_i].tolist())
                hit_front = outer_bvh.ray_cast(co + Vector((0.0, -0.0002, 0.0)), Vector((0.0, -1.0, 0.0)), 0.10)
                hit_back = outer_bvh.ray_cast(co + Vector((0.0, 0.0002, 0.0)), Vector((0.0, 1.0, 0.0)), 0.10)
                if hit_front[0] is None and hit_back[0] is not None:
                    deformed[g_i, 1] = float(hit_back[0].y) + 0.0030

        existing_kb = me.shape_keys.key_blocks.get(key_name)
        if existing_kb is not None:
            face_obj.shape_key_remove(existing_kb)
        kb = face_obj.shape_key_add(name=key_name, from_mix=False)
        kb.value = 0.0
        for i in range(n_verts):
            kb.data[i].co = Vector(deformed[i].tolist())

        jaw_disp = (
            max(float(np.linalg.norm(deformed[i] - basis_coords[i])) for i in jaw_set)
            if jaw_set
            else 0.0
        )
        created_stats[key_name] = {
            "jaw_max_disp": jaw_disp,
            "max_vert_disp": float(np.max(np.linalg.norm(deformed - basis_coords, axis=1))),
        }

    me.update()
    return make_report(
        "lida_retopo_bake.mouth_shapekeys.v2",
        status="ok",
        object_name=face_obj.name,
        keys=list(keys),
        key_stats=created_stats,
    )


def create_eye_test_shapekeys(
    face_obj,
    landmarks: dict,
    keys: tuple[str, ...] = ("eye_blink", "eye_wink_l", "eye_wink_r"),
) -> dict:
    """Create biharmonic eyelid blink/wink shape keys clearing eyeball domes with zero penetration."""
    me = face_obj.data
    if not me.shape_keys or not me.shape_keys.key_blocks:
        face_obj.shape_key_add(name="Basis", from_mix=False)

    basis_kb = me.shape_keys.key_blocks[0]
    basis_coords = np.array([kb.co[:] for kb in basis_kb.data], dtype=np.float64)
    n_verts = len(basis_coords)

    eye_rim_l = _vg_index_set(face_obj, VG_EYE_RIM_L)
    eye_rim_r = _vg_index_set(face_obj, VG_EYE_RIM_R)
    eye_up_l = _vg_index_set(face_obj, VG_EYE_UPPER_L)
    eye_lo_l = _vg_index_set(face_obj, VG_EYE_LOWER_L)
    eye_up_r = _vg_index_set(face_obj, VG_EYE_UPPER_R)
    eye_lo_r = _vg_index_set(face_obj, VG_EYE_LOWER_R)
    eye_wall_set = _vg_index_set(face_obj, VG_EYE_INNER_WALL)
    eye_ball_l = _vg_index_set(face_obj, VG_EYE_BALL_L)
    eye_ball_r = _vg_index_set(face_obj, VG_EYE_BALL_R)

    fold_set = _vg_index_set(face_obj, VG_MOUTH_INNER_FOLD)
    cav_set = _vg_index_set(face_obj, VG_MOUTH_CAVITY)
    tongue_set = _vg_index_set(face_obj, VG_MOUTH_TONGUE)
    mouth_rim_all = _vg_index_set(face_obj, VG_SW_MOUTH_RIM) - eye_rim_l - eye_rim_r
    jaw_set = _vg_index_set(face_obj, VG_JAW_FIXED)

    if not (eye_rim_l and eye_rim_r):
        return make_report(
            "lida_retopo_bake.eye_shapekeys.v2",
            status="warning",
            warnings=["Eye rim vertex groups missing; skipping eye shape keys."],
            object_name=face_obj.name,
            keys=[],
        )

    interior_all = fold_set | cav_set | tongue_set | eye_wall_set | eye_ball_l | eye_ball_r
    outer_indices, global_to_outer, outer_verts, outer_faces, outer_perimeter = _extract_outer_skin_graph(
        me, basis_coords, interior_all
    )

    cx = float(landmarks["mouth_center"][0])
    nose_z = float(landmarks["nose_tip"][2])
    eye_rx = max(float(landmarks["eye_rx"]), 0.008)
    eye_rz = max(float(landmarks["eye_rz"]), 0.008)

    # Precompute eyeball front BVH (in local space) so closing eyelids clear the dome smoothly
    def _ball_front_y(ball_indices: set[int], x: float, z: float, fallback_y: float) -> float:
        if not ball_indices:
            return fallback_y
        b_pts = basis_coords[sorted(ball_indices)]
        # Nearest vertices in XZ give front eyeball surface Y at (x, z)
        d2 = (b_pts[:, 0] - x) ** 2 + (b_pts[:, 2] - z) ** 2
        nearest = np.argsort(d2)[:4]
        return float(np.min(b_pts[nearest, 1]))

    created_stats: dict[str, dict] = {}
    for key_name in keys:
        if key_name == "eye_wink_l":
            active_sides = ("L",)
        elif key_name == "eye_wink_r":
            active_sides = ("R",)
        else:
            active_sides = ("L", "R")

        fixed_idx_list: list[int] = []
        fixed_disp_list: list[list[float]] = []
        active_rim_all: set[int] = set()

        for side in active_sides:
            rim_s = eye_rim_l if side == "L" else eye_rim_r
            up_s = eye_up_l if side == "L" else eye_up_r
            lo_s = eye_lo_l if side == "L" else eye_lo_r
            ball_s = eye_ball_l if side == "L" else eye_ball_r
            active_rim_all |= rim_s

            e_pts = basis_coords[sorted(rim_s)]
            ex_c = float(0.5 * (e_pts[:, 0].min() + e_pts[:, 0].max()))
            ez_min = float(e_pts[:, 2].min())
            ez_max = float(e_pts[:, 2].max())
            brow_anchor_z = ez_max + 0.42 * eye_rz
            # Lower lid rises only slightly (10%) and upper lid sweeps completely down over it
            # to eliminate any white sclera / iris sliver at the bottom of the closed eye.
            lo_pts = basis_coords[sorted(lo_s)]
            z_meet_center = float(lo_pts[:, 2].min()) + 0.12 * (ez_max - ez_min)
            z_corner_avg = float(
                np.mean([basis_coords[j, 2] for j in rim_s if j not in up_s and j not in lo_s] or [z_meet_center])
            )

            for g_i in sorted(rim_s):
                if g_i not in global_to_outer:
                    continue
                loc_i = global_to_outer[g_i]
                bx, by, bz = basis_coords[g_i]
                s_x = max(-1.0, min(1.0, (bx - ex_c) / max(0.95 * eye_rx, 1e-4)))
                arch = max(0.0, 1.0 - s_x * s_x)
                z_target = (1.0 - arch) * z_corner_avg + arch * z_meet_center

                if g_i in up_s:
                    # Upper rim slightly overlaps lower rim (-0.0004m in Z and -Y) for airtight blink
                    dz = (z_target - 0.0004 * arch) - bz
                    y_extra = -0.0005 * arch
                elif g_i in lo_s:
                    dz = (z_target - bz) * 0.90
                    y_extra = 0.0002 * arch
                else:
                    dz = 0.0
                    y_extra = 0.0

                y_ball = _ball_front_y(ball_s, bx, z_target, by + 0.0020)
                y_target = min(by, y_ball - 0.0015) + y_extra
                dy = y_target - by

                fixed_idx_list.append(loc_i)
                fixed_disp_list.append([0.0, dy, dz])

        active_ez_max = max(float(basis_coords[sorted(eye_rim_l if s == "L" else eye_rim_r), 2].max()) for s in active_sides)
        brow_anchor_z = active_ez_max + 0.42 * eye_rz

        # Fix non-active regions (brows/forehead, opposite eye, mouth, jaw, nose bridge, outer perimeter) at 0.0
        for loc_i, g_i in enumerate(outer_indices):
            if g_i in active_rim_all:
                continue
            x_i, _, z_i = outer_verts[loc_i]
            in_inactive_eye = (
                ("L" not in active_sides and x_i < cx - 0.006)
                or ("R" not in active_sides and x_i > cx + 0.006)
            )
            if (
                g_i in jaw_set
                or g_i in mouth_rim_all
                or g_i in eye_rim_l
                or g_i in eye_rim_r
                or loc_i in outer_perimeter
                or z_i <= nose_z
                or z_i >= brow_anchor_z
                or abs(x_i - cx) <= 0.010
                or in_inactive_eye
            ):
                fixed_idx_list.append(loc_i)
                fixed_disp_list.append([0.0, 0.0, 0.0])

        outer_disp = biharmonic_interpolate(
            outer_verts,
            outer_faces,
            np.asarray(fixed_idx_list, dtype=np.int64),
            np.asarray(fixed_disp_list, dtype=np.float64),
            reg=1e-3,
        )

        deformed = basis_coords.copy()
        for loc_i, g_i in enumerate(outer_indices):
            if g_i in jaw_set:
                continue
            deformed[g_i] = basis_coords[g_i] + outer_disp[loc_i]

        # Push any skin vertex in the active eye lid zone cleanly in front of the eyeball dome
        for side in active_sides:
            ball_s = eye_ball_l if side == "L" else eye_ball_r
            rim_s = eye_rim_l if side == "L" else eye_rim_r
            e_pts = basis_coords[sorted(rim_s)]
            ex_c = float(0.5 * (e_pts[:, 0].min() + e_pts[:, 0].max()))
            ez_c = float(0.5 * (e_pts[:, 2].min() + e_pts[:, 2].max()))
            for g_i in outer_indices:
                if g_i in jaw_set:
                    continue
                x_d, y_d, z_d = deformed[g_i]
                if abs(x_d - ex_c) <= eye_rx * 1.18 and abs(z_d - ez_c) <= eye_rz * 1.18:
                    y_ball = _ball_front_y(ball_s, x_d, z_d, y_d + 0.003)
                    if y_d > y_ball - 0.0022:
                        deformed[g_i, 1] = y_ball - 0.0022

            # Tuck active eyelid inner wall behind the closed eyelid
            for g_i in sorted(eye_wall_set):
                bx, by, bz = basis_coords[g_i]
                if (side == "L" and bx < cx) or (side == "R" and bx > cx):
                    if bz >= ez_c:
                        deformed[g_i, 2] = max(ez_c - 0.001, bz - 0.45 * eye_rz)
                    deformed[g_i, 1] = max(by, _ball_front_y(ball_s, bx, deformed[g_i, 2], by) + 0.0005)

        # Final BVH safety pass: ensure closed eyelid completely covers active eyeball vertices
        outer_bvh_eye = _outer_surface_bvh_from_coords(me, deformed, interior_all)
        if outer_bvh_eye is not None:
            for side in active_sides:
                ball_s = eye_ball_l if side == "L" else eye_ball_r
                for g_i in sorted(ball_s):
                    co = Vector(deformed[g_i].tolist())
                    hf = outer_bvh_eye.ray_cast(co + Vector((0.0, -0.0002, 0.0)), Vector((0.0, -1.0, 0.0)), 0.10)
                    hb = outer_bvh_eye.ray_cast(co + Vector((0.0, 0.0002, 0.0)), Vector((0.0, 1.0, 0.0)), 0.10)
                    if hf[0] is None and hb[0] is not None:
                        deformed[g_i, 1] = float(hb[0].y) + 0.0016

        existing_kb = me.shape_keys.key_blocks.get(key_name)
        if existing_kb is not None:
            face_obj.shape_key_remove(existing_kb)
        kb = face_obj.shape_key_add(name=key_name, from_mix=False)
        kb.value = 0.0
        for i in range(n_verts):
            kb.data[i].co = Vector(deformed[i].tolist())

        jaw_disp = (
            max(float(np.linalg.norm(deformed[i] - basis_coords[i])) for i in jaw_set)
            if jaw_set
            else 0.0
        )
        created_stats[key_name] = {
            "active_sides": list(active_sides),
            "jaw_max_disp": jaw_disp,
            "max_vert_disp": float(np.max(np.linalg.norm(deformed - basis_coords, axis=1))),
        }

    me.update()
    return make_report(
        "lida_retopo_bake.eye_shapekeys.v2",
        status="ok",
        object_name=face_obj.name,
        keys=list(keys),
        key_stats=created_stats,
    )


def validate_mouth_topology(face_obj) -> dict:
    """Validate mouth & eye topology: zero wire/non-manifold/corner-dups/V-kink/eyeball protrusion."""
    me = face_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    non_manifold_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    non_manifold_verts = sum(1 for v in bm.verts if (not v.is_manifold and not v.is_boundary))
    tri_count = sum(1 for f in bm.faces if len(f.verts) == 3)
    quad_count = sum(1 for f in bm.faces if len(f.verts) == 4)
    ngon_count = len(bm.faces) - tri_count - quad_count
    bm.free()

    jaw_set = _vg_index_set(face_obj, VG_JAW_FIXED)
    fold_set = _vg_index_set(face_obj, VG_MOUTH_INNER_FOLD)
    cav_set = _vg_index_set(face_obj, VG_MOUTH_CAVITY)
    tongue_set = _vg_index_set(face_obj, VG_MOUTH_TONGUE)
    lower_set = _vg_index_set(face_obj, VG_MOUTH_LOWER)
    corner_l_set = _vg_index_set(face_obj, VG_MOUTH_CORNER_L)
    corner_r_set = _vg_index_set(face_obj, VG_MOUTH_CORNER_R)

    eye_rim_l = _vg_index_set(face_obj, VG_EYE_RIM_L)
    eye_rim_r = _vg_index_set(face_obj, VG_EYE_RIM_R)
    eye_wall_set = _vg_index_set(face_obj, VG_EYE_INNER_WALL)
    eye_ball_l = _vg_index_set(face_obj, VG_EYE_BALL_L)
    eye_ball_r = _vg_index_set(face_obj, VG_EYE_BALL_R)

    has_eye_loops = bool(eye_rim_l and eye_rim_r and eye_wall_set)
    has_eyeballs = bool(eye_ball_l and eye_ball_r)

    mouth_interior_all = fold_set | cav_set | tongue_set
    eye_interior_all = eye_wall_set | eye_ball_l | eye_ball_r
    interior_all = mouth_interior_all | eye_interior_all

    # Check mouth rim & corner duplicate/stacked vertices
    corner_duplicates = 0
    rim_check = sorted(
        (_vg_index_set(face_obj, VG_SW_MOUTH_RIM) - eye_rim_l - eye_rim_r) | corner_l_set | corner_r_set
    )
    if rim_check:
        coords_b = (
            np.array([d.co[:] for d in me.shape_keys.key_blocks[0].data], dtype=np.float64)
            if (me.shape_keys and me.shape_keys.key_blocks)
            else np.array([v.co[:] for v in me.vertices], dtype=np.float64)
        )
        for a_idx in range(len(rim_check)):
            for b_idx in range(a_idx + 1, len(rim_check)):
                if np.linalg.norm(coords_b[rim_check[a_idx]] - coords_b[rim_check[b_idx]]) < 1e-5:
                    corner_duplicates += 1

    jaw_max_disp = 0.0
    protrusion_count = 0
    protrusion_details: dict[str, int] = {}
    eye_blink_protrusion_count = 0
    lower_lip_v_kink = False

    if me.shape_keys and me.shape_keys.key_blocks:
        kbs = list(me.shape_keys.key_blocks)
        basis = np.array([d.co[:] for d in kbs[0].data], dtype=np.float64)
        for kb in kbs:
            coords = np.array([d.co[:] for d in kb.data], dtype=np.float64)
            if jaw_set and kb.name != kbs[0].name:
                d_jaw = max(float(np.linalg.norm(coords[i] - basis[i])) for i in jaw_set)
                jaw_max_disp = max(jaw_max_disp, d_jaw)

            outer_bvh = _outer_surface_bvh_from_coords(me, coords, interior_all)
            key_prot = 0
            if outer_bvh is not None:
                for vi in (cav_set | tongue_set):
                    co = Vector(coords[vi].tolist())
                    hit_front = outer_bvh.ray_cast(co + Vector((0.0, -0.0002, 0.0)), Vector((0.0, -1.0, 0.0)), 0.10)
                    hit_back = outer_bvh.ray_cast(co + Vector((0.0, 0.0002, 0.0)), Vector((0.0, 1.0, 0.0)), 0.10)
                    if hit_front[0] is None and hit_back[0] is not None:
                        key_prot += 1
            protrusion_details[kb.name] = key_prot
            protrusion_count += key_prot

            # Check eyeball protrusion on blink/wink shape keys
            if kb.name.startswith("eye_") and outer_bvh is not None and (eye_ball_l or eye_ball_r):
                check_balls = set()
                if kb.name == "eye_wink_l":
                    check_balls = eye_ball_l
                elif kb.name == "eye_wink_r":
                    check_balls = eye_ball_r
                else:
                    check_balls = eye_ball_l | eye_ball_r
                for vi in check_balls:
                    co = Vector(coords[vi].tolist())
                    hit_front = outer_bvh.ray_cast(co + Vector((0.0, -0.0002, 0.0)), Vector((0.0, -1.0, 0.0)), 0.10)
                    hit_back = outer_bvh.ray_cast(co + Vector((0.0, 0.0002, 0.0)), Vector((0.0, 1.0, 0.0)), 0.10)
                    if hit_front[0] is None and hit_back[0] is not None:
                        eye_blink_protrusion_count += 1

            # Check mouth_open_aa lower lip U-curve smoothness (no V-kink / Z reversal)
            if kb.name == "mouth_open_aa" and lower_set:
                # Filter innermost rim ring verts in lower_set (those adjacent to fold_set)
                adj_f: set[int] = set()
                for p in me.polygons:
                    pv = set(int(vi) for vi in p.vertices)
                    if pv & fold_set:
                        adj_f |= pv
                inner_lower = sorted(lower_set & adj_f) or sorted(lower_set)
                pts = sorted([(float(coords[i, 0]), float(coords[i, 2])) for i in inner_lower], key=lambda t: t[0])
                if len(pts) >= 5:
                    zs = [p[1] for p in pts]
                    min_idx = int(np.argmin(zs))
                    # Must decrease monotonically from left to bottom center, then increase to right
                    for k in range(min_idx):
                        if zs[k + 1] > zs[k] + 5e-4:
                            lower_lip_v_kink = True
                    for k in range(min_idx, len(zs) - 1):
                        if zs[k + 1] < zs[k] - 5e-4:
                            lower_lip_v_kink = True
                    # Check sharp V-cusp ratio at bottom center
                    if 0 < min_idx < len(zs) - 1:
                        d2_center = (zs[min_idx - 1] + zs[min_idx + 1] - 2.0 * zs[min_idx])
                        total_drop = max(max(zs) - zs[min_idx], 1e-5)
                        if (d2_center / total_drop) > 0.65:
                            lower_lip_v_kink = True

    warnings: list[str] = []
    if wire_edges > 0:
        warnings.append(f"Found {wire_edges} isolated wire edges.")
    if non_manifold_edges > 0 or non_manifold_verts > 0:
        warnings.append(f"Found non-manifold geometry (edges={non_manifold_edges}, verts={non_manifold_verts}).")
    if corner_duplicates > 0:
        warnings.append(f"Found {corner_duplicates} stacked/degenerate mouth corner vertices.")
    if jaw_max_disp >= 1e-6:
        warnings.append(f"Jaw fixed group moved by {jaw_max_disp:.6g} (>= 1e-6).")
    if protrusion_count > 0:
        warnings.append(f"Mouth interior protruded through outer skin ({protrusion_count} hits).")
    if lower_lip_v_kink:
        warnings.append("Detected sharp V-kink or Z reversal on lower lip in 'mouth_open_aa'.")
    if not cav_set or not tongue_set:
        warnings.append("Mouth cavity or tongue vertex group is empty.")
    if not has_eye_loops:
        warnings.append("Eye concentric rim/inner-wall vertex groups missing.")
    if not has_eyeballs:
        warnings.append("Eyeball dome vertex groups missing.")
    if eye_blink_protrusion_count > 0:
        warnings.append(f"Eyeball protruded through closed eyelid ({eye_blink_protrusion_count} hits).")

    status = "ok" if not warnings else "warning"
    return make_report(
        "lida_retopo_bake.mouth_validate.v2",
        status=status,
        warnings=warnings,
        object_name=face_obj.name,
        wire_edges=wire_edges,
        non_manifold_edges=non_manifold_edges,
        non_manifold_verts=non_manifold_verts,
        corner_duplicates=corner_duplicates,
        tri_count=tri_count,
        quad_count=quad_count,
        ngon_count=ngon_count,
        jaw_max_disp=jaw_max_disp,
        protrusion_count=protrusion_count,
        protrusion_by_key=protrusion_details,
        lower_lip_v_kink=lower_lip_v_kink,
        has_cavity=bool(cav_set),
        has_tongue=bool(tongue_set),
        has_eye_loops=has_eye_loops,
        has_eyeballs=has_eyeballs,
        eye_blink_protrusion_count=eye_blink_protrusion_count,
    )


__all__ = [
    "build_mouth_cavity_on_edges",
    "create_mouth_test_shapekeys",
    "create_eye_test_shapekeys",
    "validate_mouth_topology",
]
