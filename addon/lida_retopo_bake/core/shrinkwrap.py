# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""Controlled surface projection (shrinkwrap) with FRONT_Y/NORMAL_HYBRID modes and protection."""

from __future__ import annotations

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import VG_SKIP_SHRINKWRAP, VG_SW_MOUTH_RIM, VG_SW_PROTECT, VG_UV_PREUNWRAPPED, make_report
from .math_utils import compute_projection_stats


def _build_combined_bvh(target_objects: list) -> BVHTree | None:
    """Build a single world-space BVHTree from a list of mesh target objects."""
    targets = [o for o in target_objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not targets:
        return None

    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    try:
        for obj in targets:
            eval_obj = obj.evaluated_get(depsgraph)
            mesh_eval = eval_obj.to_mesh()
            try:
                tmp_bm = bmesh.new()
                tmp_bm.from_mesh(mesh_eval)
                tmp_bm.transform(obj.matrix_world)
                vert_map = {v.index: bm.verts.new(v.co) for v in tmp_bm.verts}
                bm.verts.ensure_lookup_table()
                for f in tmp_bm.faces:
                    try:
                        bm.faces.new([vert_map[v.index] for v in f.verts])
                    except ValueError:
                        pass
                tmp_bm.free()
            finally:
                eval_obj.to_mesh_clear()
        bm.normal_update()
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def _get_group_weights(mesh_obj, group_name: str) -> np.ndarray:
    """Return per-vertex weight array in [0, 1] for ``group_name`` (zeros if missing)."""
    n_verts = len(mesh_obj.data.vertices)
    weights = np.zeros(n_verts, dtype=np.float64)
    vg = mesh_obj.vertex_groups.get(group_name)
    if vg is None:
        return weights
    vg_idx = vg.index
    for v_idx, v in enumerate(mesh_obj.data.vertices):
        for g in v.groups:
            if g.group == vg_idx:
                weights[v_idx] = float(g.weight)
                break
    return weights


def _get_basis_coords_world(mesh_obj) -> np.ndarray:
    """Read Basis (or mesh) vertex coordinates in world space."""
    me = mesh_obj.data
    n = len(me.vertices)
    if me.shape_keys and me.shape_keys.key_blocks:
        basis = me.shape_keys.key_blocks[0]
        local = np.array([kb.co[:] for kb in basis.data], dtype=np.float64)
    else:
        local = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    if n == 0:
        return local.reshape(0, 3)
    mat = np.array(mesh_obj.matrix_world, dtype=np.float64)
    hom = np.concatenate([local, np.ones((n, 1), dtype=np.float64)], axis=1)
    return (hom @ mat.T)[:, :3]


def _set_basis_coords_world(mesh_obj, world_coords: np.ndarray) -> None:
    """Write world-space coordinates back to Basis shape key (if present) and mesh data."""
    me = mesh_obj.data
    mat_inv = np.array(mesh_obj.matrix_world.inverted(), dtype=np.float64)
    n = len(me.vertices)
    if n == 0:
        return
    hom = np.concatenate([world_coords, np.ones((n, 1), dtype=np.float64)], axis=1)
    local = (hom @ mat_inv.T)[:, :3]
    if me.shape_keys and me.shape_keys.key_blocks:
        basis = me.shape_keys.key_blocks[0]
        for i, co in enumerate(local):
            basis.data[i].co = Vector(co.tolist())
    for i, co in enumerate(local):
        me.vertices[i].co = Vector(co.tolist())
    me.update()


def measure_surface_error(
    retopo_obj,
    target_objects: list,
    ignore_group: str = VG_SW_PROTECT,
) -> dict:
    """Measure surface projection distance from ``retopo_obj`` to ``target_objects``."""
    bvh = _build_combined_bvh(target_objects)
    if bvh is None:
        return make_report(
            "lida_retopo_bake.surface_error.v1",
            status="warning",
            warnings=["No valid target geometry for surface error measurement."],
            **compute_projection_stats(np.zeros(0)),
            ignored_vertices=0,
        )

    coords = _get_basis_coords_world(retopo_obj)
    ignore_w = _get_group_weights(retopo_obj, ignore_group)
    active_mask = ignore_w < 0.5
    distances: list[float] = []
    for idx in np.flatnonzero(active_mask):
        loc, _, _, dist = bvh.find_nearest(Vector(coords[idx].tolist()))
        if loc is not None and dist is not None:
            distances.append(float(dist))

    stats = compute_projection_stats(np.asarray(distances, dtype=np.float64))
    return make_report(
        "lida_retopo_bake.surface_error.v1",
        status="ok",
        object_name=retopo_obj.name,
        ignored_vertices=int(np.sum(~active_mask)),
        **stats,
    )


def apply_controlled_shrinkwrap(
    retopo_obj,
    target_objects: list,
    protect_group: str = VG_SW_PROTECT,
    rim_group: str = VG_SW_MOUTH_RIM,
    max_distance: float = 0.025,
    smooth_iterations: int = 2,
    spike_threshold: float = 0.012,
    mode: str = "NORMAL_HYBRID",
) -> dict:
    """Project non-protected vertices toward target meshes with FRONT_Y/NORMAL_HYBRID modes."""
    bvh = _build_combined_bvh(target_objects)
    if bvh is None:
        return make_report(
            "lida_retopo_bake.shrinkwrap.v1",
            status="warning",
            warnings=["No valid target meshes; shrinkwrap skipped."],
            object_name=retopo_obj.name,
            mode=mode,
            moved_vertices=0,
            suppressed_spikes=0,
        )

    before_stats = measure_surface_error(retopo_obj, target_objects, ignore_group=protect_group)
    err_before_dict = {k: before_stats[k] for k in ("count", "min", "median", "mean", "p95", "max")}

    has_structured = bool(retopo_obj.get("lida_uv_preunwrapped")) or (
        retopo_obj.vertex_groups.get(VG_UV_PREUNWRAPPED) is not None
    )
    skip_thresh = 1e-3 if has_structured else 1e-4
    if before_stats["count"] > 0 and before_stats["max"] <= skip_thresh:
        return make_report(
            "lida_retopo_bake.shrinkwrap.v1",
            status="ok",
            object_name=retopo_obj.name,
            mode=mode,
            moved_vertices=0,
            clamped_vertices=0,
            suppressed_spikes=0,
            skipped_reason="already_on_surface",
            error_before=err_before_dict,
            error_after=err_before_dict,
        )

    coords = _get_basis_coords_world(retopo_obj)
    n_verts = len(coords)
    if n_verts == 0:
        return make_report(
            "lida_retopo_bake.shrinkwrap.v1",
            status="warning",
            warnings=["Retopo mesh has 0 vertices."],
            object_name=retopo_obj.name,
            mode=mode,
        )

    protect_w = _get_group_weights(retopo_obj, protect_group)
    rim_w = _get_group_weights(retopo_obj, rim_group)
    struct_w = _get_group_weights(retopo_obj, VG_UV_PREUNWRAPPED)
    skip_sw_w = _get_group_weights(retopo_obj, VG_SKIP_SHRINKWRAP)

    retopo_obj.data.polygons.foreach_set("use_smooth", [True] * len(retopo_obj.data.polygons))
    retopo_obj.data.update()
    rot_mat = retopo_obj.matrix_world.to_3x3()
    vert_normals = [
        (rot_mat @ v.normal).normalized() if v.normal.length > 1e-8 else Vector((0.0, -1.0, 0.0))
        for v in retopo_obj.data.vertices
    ]

    neighbors: list[list[int]] = [[] for _ in range(n_verts)]
    for edge in retopo_obj.data.edges:
        a, b = int(edge.vertices[0]), int(edge.vertices[1])
        neighbors[a].append(b)
        neighbors[b].append(a)

    pre_lap = np.zeros(n_verts, dtype=np.float64)
    for i in range(n_verts):
        if neighbors[i]:
            nbr_mean = np.mean(coords[neighbors[i]], axis=0)
            pre_lap[i] = float(np.linalg.norm(coords[i] - nbr_mean))

    req_mode = str(mode).upper()
    projected = coords.copy()
    moved_vertices = 0
    clamped_vertices = 0

    for i in range(n_verts):
        pw = max(protect_w[i], struct_w[i], skip_sw_w[i])
        if pw >= 0.999:
            continue
        rw = rim_w[i]
        is_front_rim = req_mode == "FRONT_Y" and rw >= 0.5
        strength = (1.0 - pw) if is_front_rim else (1.0 - pw) * (1.0 - 0.55 * rw)
        dist_cap = float(max_distance) * (1.0 if is_front_rim else (0.55 if rw >= 0.5 else 1.0))
        v_co = Vector(coords[i].tolist())
        v_nrm = vert_normals[i]

        loc = None
        nrm = None
        dist = None

        if req_mode == "FRONT_Y" and v_nrm.y < -0.25:
            # Cast strictly along +-Y to lock X/Z of eye & mouth loops and prevent wavy sliding
            best_hit = None
            best_nrm = None
            best_d = float(max_distance)
            for ray_dir in (Vector((0.0, -1.0, 0.0)), Vector((0.0, 1.0, 0.0))):
                h_loc, h_nrm, _, h_dist = bvh.ray_cast(
                    v_co - ray_dir * 0.002, ray_dir, float(max_distance) + 0.002
                )
                if h_loc is not None and h_nrm is not None and h_nrm.y < 0.0:
                    real_d = (h_loc - v_co).length
                    if real_d < best_d:
                        best_hit = h_loc
                        best_nrm = h_nrm
                        best_d = real_d
            if best_hit is not None:
                loc, nrm, dist = best_hit, best_nrm, best_d

        if loc is None:
            loc, nrm, _, dist = bvh.find_nearest(v_co)
            if loc is None or dist is None or dist <= 1e-6:
                continue
            if nrm is not None and v_nrm.dot(nrm) < -0.15:
                best_hit = None
                best_d = float(max_distance)
                for ray_dir in (-v_nrm, v_nrm):
                    h_loc, h_nrm, _, h_dist = bvh.ray_cast(v_co, ray_dir, float(max_distance))
                    if h_loc is not None and h_nrm is not None and v_nrm.dot(h_nrm) > 0.1 and h_dist < best_d:
                        best_hit = h_loc
                        best_d = h_dist
                if best_hit is None:
                    continue
                loc = best_hit
                dist = best_d

        if dist is None or dist <= 1e-6:
            continue
        if dist > float(max_distance) * 1.5:
            clamped_vertices += 1
            continue

        delta = np.array(loc[:], dtype=np.float64) - coords[i]
        if req_mode == "FRONT_Y" and rw >= 0.5:
            # Lock eye/mouth rim X and Z strictly while adapting full Y depth to eliminate steps
            delta[0] *= 0.05
            delta[2] *= 0.05

        d_norm = float(np.linalg.norm(delta))
        if d_norm > dist_cap and d_norm > 1e-12:
            delta = delta * (dist_cap / d_norm)
            clamped_vertices += 1
        projected[i] = coords[i] + strength * delta
        if d_norm > 1e-7:
            moved_vertices += 1

    # Spike suppression
    suppressed_spikes = 0
    for i in range(n_verts):
        if max(protect_w[i], struct_w[i]) >= 0.999 or not neighbors[i]:
            continue
        nbr_mean = np.mean(projected[neighbors[i]], axis=0)
        lap_norm = float(np.linalg.norm(projected[i] - nbr_mean))
        if lap_norm - pre_lap[i] > float(spike_threshold):
            projected[i] = 0.7 * nbr_mean + 0.3 * projected[i]
            suppressed_spikes += 1

    # Gentle smoothing + light re-projection on free non-structured vertices
    for _ in range(max(0, int(smooth_iterations))):
        smoothed = projected.copy()
        for i in range(n_verts):
            if max(protect_w[i], struct_w[i]) >= 0.999 or rim_w[i] >= 0.5 or not neighbors[i]:
                continue
            nbr_mean = np.mean(projected[neighbors[i]], axis=0)
            candidate = 0.70 * projected[i] + 0.30 * nbr_mean
            v_nrm = vert_normals[i]
            if req_mode == "FRONT_Y" and v_nrm.y < -0.25:
                # Re-project smoothed candidate along Y only
                cand_v = Vector(candidate.tolist())
                best_hit = None
                best_d = float(max_distance)
                for ray_dir in (Vector((0.0, -1.0, 0.0)), Vector((0.0, 1.0, 0.0))):
                    h_loc, h_nrm, _, _ = bvh.ray_cast(
                        cand_v - ray_dir * 0.002, ray_dir, float(max_distance) + 0.002
                    )
                    if h_loc is not None and h_nrm is not None and h_nrm.y < 0.0:
                        rd = (h_loc - cand_v).length
                        if rd < best_d:
                            best_hit = h_loc
                            best_d = rd
                if best_hit is not None:
                    smoothed[i] = np.array([candidate[0], best_hit.y, candidate[2]], dtype=np.float64)
                else:
                    smoothed[i] = candidate
            else:
                loc, nrm, _, dist = bvh.find_nearest(Vector(candidate.tolist()))
                if (
                    loc is not None
                    and dist is not None
                    and dist <= float(max_distance)
                    and (nrm is None or v_nrm.dot(nrm) >= -0.15)
                ):
                    smoothed[i] = 0.5 * candidate + 0.5 * np.array(loc[:], dtype=np.float64)
                elif dist is not None and dist <= float(max_distance):
                    smoothed[i] = projected[i]
                else:
                    smoothed[i] = candidate
        projected = smoothed

    _set_basis_coords_world(retopo_obj, projected)
    after_stats = measure_surface_error(retopo_obj, target_objects, ignore_group=protect_group)

    warnings: list[str] = []
    if suppressed_spikes > 0:
        warnings.append(f"Suppressed {suppressed_spikes} shrinkwrap spikes on '{retopo_obj.name}'.")

    return make_report(
        "lida_retopo_bake.shrinkwrap.v1",
        status="warning" if warnings else "ok",
        warnings=warnings,
        object_name=retopo_obj.name,
        mode=req_mode,
        moved_vertices=moved_vertices,
        clamped_vertices=clamped_vertices,
        suppressed_spikes=suppressed_spikes,
        error_before=err_before_dict,
        error_after={k: after_stats[k] for k in ("count", "min", "median", "mean", "p95", "max")},
    )


__all__ = [
    "apply_controlled_shrinkwrap",
    "measure_surface_error",
]
