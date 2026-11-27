# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""V4 character retopology orchestration (diamond/fan joints, full torso+sleeves+cuffs, 5-finger hands, L-boots)."""

from __future__ import annotations

import json

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import CATEGORIES, RETOPO_COLLECTION, VG_SKIP_SHRINKWRAP, make_report
from .face_template import build_parametric_anime_face, estimate_face_landmarks, fit_face_template_to_target
from .hand_template import (
    build_parametric_anime_hand,
    create_hand_test_shapekey,
    estimate_hand_landmarks,
    fit_hand_template_to_target,
)
from .io_inspect import classify_parts
from .joint_topology import (
    build_structured_boot_mesh,
    build_structured_limb_tube,
    build_structured_torso_mesh,
    detect_knee_fraction,
    stitch_torso_and_sleeves,
)


def _get_or_create_collection(name: str):
    """Get or create a scene collection by name."""
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _world_bbox(obj) -> tuple[Vector, Vector]:
    """Compute world-space axis-aligned bounding box (min, max)."""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    mx = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    return mn, mx


def _duplicate_and_join(source_objects: list, name: str, collection) -> object:
    """Duplicate ``source_objects`` without modifying originals and join into one mesh object."""
    valid = [o for o in source_objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not valid:
        raise ValueError(f"No valid mesh objects to duplicate for '{name}'.")

    copies = []
    for src in valid:
        dup = src.copy()
        dup.data = src.data.copy()
        dup.animation_data_clear()
        collection.objects.link(dup)
        copies.append(dup)

    if len(copies) == 1:
        joined = copies[0]
        joined.name = name
        joined.data.name = name
    else:
        bpy.ops.object.select_all(action="DESELECT")
        for c in copies:
            c.select_set(True)
        bpy.context.view_layer.objects.active = copies[0]
        bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active
        joined.name = name
        joined.data.name = name

    bpy.ops.object.select_all(action="DESELECT")
    joined.select_set(True)
    bpy.context.view_layer.objects.active = joined
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return joined


def _join_existing_objects(objects: list, name: str, collection) -> object:
    """Join already-created retopo sub-objects into one object preserving VG_UV_PREUNWRAPPED & shape keys."""
    valid = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not valid:
        raise ValueError(f"No valid objects to join for '{name}'.")

    joint_meta = []
    hand_landmarks_list = []
    all_preunwrapped = True
    any_stitched = False
    for o in valid:
        if not o.get("lida_uv_preunwrapped"):
            all_preunwrapped = False
        if o.get("lida_stitched_armholes"):
            any_stitched = True
        if "lida_joint_rings" in o:
            try:
                parsed = json.loads(o["lida_joint_rings"])
                if isinstance(parsed, list):
                    joint_meta.extend(parsed)
                elif isinstance(parsed, dict):
                    joint_meta.append(parsed)
            except Exception:
                pass
        if "lida_hand_landmarks" in o:
            try:
                hand_landmarks_list.append(json.loads(o["lida_hand_landmarks"]))
            except Exception:
                pass

    # Ensure if any sub-object has shape keys (e.g. hand_fist_test), all sub-objects have matching Basis
    has_sk = any(o.data.shape_keys and o.data.shape_keys.key_blocks for o in valid)
    if has_sk:
        for o in valid:
            if not (o.data.shape_keys and o.data.shape_keys.key_blocks):
                o.shape_key_add(name="Basis", from_mix=False)

    if len(valid) == 1:
        out = valid[0]
        out.name = name
        out.data.name = name
        if out.name not in collection.objects:
            collection.objects.link(out)
    else:
        bpy.ops.object.select_all(action="DESELECT")
        for o in valid:
            o.select_set(True)
        bpy.context.view_layer.objects.active = valid[0]
        bpy.ops.object.join()
        out = bpy.context.view_layer.objects.active
        out.name = name
        out.data.name = name

    if all_preunwrapped:
        out["lida_uv_preunwrapped"] = True
    if any_stitched:
        out["lida_stitched_armholes"] = True
    if joint_meta:
        out["lida_joint_rings"] = json.dumps(joint_meta)
    if hand_landmarks_list:
        out["lida_hand_landmarks"] = json.dumps(hand_landmarks_list)
    return out


def _poly_stats(me) -> dict:
    """Count tris, quads, ngons on a Blender mesh."""
    tris = sum(1 for p in me.polygons if len(p.vertices) == 3)
    quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
    total = len(me.polygons)
    return {
        "verts": len(me.vertices),
        "faces": total,
        "tri_count": tris,
        "quad_count": quads,
        "ngon_count": total - tris - quads,
        "quad_ratio": round(quads / max(total, 1), 4),
    }


def _build_source_bvh(source_objects: list) -> BVHTree | None:
    """Build world-space BVHTree from ``source_objects`` for outward normal verification."""
    valid = [o for o in source_objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not valid:
        return None
    bm = bmesh.new()
    try:
        for obj in valid:
            tmp = bmesh.new()
            tmp.from_mesh(obj.data)
            tmp.transform(obj.matrix_world)
            v_map = {v.index: bm.verts.new(v.co) for v in tmp.verts}
            for f in tmp.faces:
                try:
                    bm.faces.new([v_map[v.index] for v in f.verts])
                except ValueError:
                    pass
            tmp.free()
        bm.normal_update()
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def _align_shell_normals_to_source(obj, src_bvh: BVHTree | None, recalc: bool = False) -> int:
    """Align connected face shells with ``src_bvh`` without breaking contiguous winding."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    flipped_count = 0
    visited: set[bmesh.types.BMFace] = set()
    for seed in bm.faces:
        if seed in visited:
            continue
        shell: list[bmesh.types.BMFace] = []
        stack = [seed]
        visited.add(seed)
        while stack:
            cur = stack.pop()
            shell.append(cur)
            for edge in cur.edges:
                for nb in edge.link_faces:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)

        if recalc or src_bvh is None:
            bmesh.ops.recalc_face_normals(bm, faces=shell)
            bm.normal_update()

        if src_bvh is not None:
            dot_sum = 0.0
            for f in shell:
                center = f.calc_center_median()
                _, src_nrm, _, _ = src_bvh.find_nearest(center)
                if src_nrm is not None:
                    dot_sum += f.normal.dot(src_nrm) * max(f.calc_area(), 1e-12)
            if dot_sum < 0.0:
                bmesh.ops.reverse_faces(bm, faces=shell)
                flipped_count += len(shell)

    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return flipped_count


def _apply_clean_quad(obj, target_faces: int | None, src_bvh: BVHTree | None = None) -> None:
    """Convert triangles to quads while preserving seams/UVs/materials and source normal direction."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if target_faces is not None and target_faces > 0 and len(obj.data.polygons) > int(target_faces * 1.25):
        mod = obj.modifiers.new(name="RetopoDecimate", type="DECIMATE")
        mod.ratio = max(0.05, min(1.0, float(target_faces) / max(len(obj.data.polygons), 1)))
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.tris_convert_to_quads(
            face_threshold=0.785398,
            shape_threshold=0.785398,
            uvs=True,
            vcols=False,
            seam=False,
            sharp=False,
            materials=True,
        )
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    _align_shell_normals_to_source(obj, src_bvh, recalc=False)

    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.update()


def _retopo_clean_quad_single(source_objects: list, name: str, collection, target_faces: int | None = None):
    """Helper to produce a single CLEAN_QUAD object from ``source_objects``."""
    src_bvh = _build_source_bvh(source_objects)
    obj = _duplicate_and_join(source_objects, name, collection)
    _apply_clean_quad(obj, target_faces=target_faces, src_bvh=src_bvh)
    return obj


def _cleanup_manifold_bmesh_shells(obj) -> list:
    """Clean non-manifold verts and return connected closed/manifold shells as separate objects if >1."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    nm_verts = [v for v in bm.verts if not v.is_manifold]
    if nm_verts:
        bmesh.ops.delete(bm, geom=nm_verts, context="VERTS")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    # Collect edge-connected face components
    vis: set[int] = set()
    comps: list[list[bmesh.types.BMFace]] = []
    for f in bm.faces:
        if f.index in vis:
            continue
        st = [f]
        comp: list[bmesh.types.BMFace] = []
        vis.add(f.index)
        while st:
            cur = st.pop()
            comp.append(cur)
            for e in cur.edges:
                for lf in e.link_faces:
                    if lf.index not in vis:
                        vis.add(lf.index)
                        st.append(lf)
        comps.append(comp)

    if not comps:
        bm.free()
        return []

    max_len = max(len(c) for c in comps)
    keep_comps = [c for c in comps if len(c) >= max(16, int(0.03 * max_len))]
    if not keep_comps:
        keep_comps = [max(comps, key=len)]

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    if len(keep_comps) == 1 and len(keep_comps) == len(comps):
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        return [obj]

    col = obj.users_collection[0] if obj.users_collection else bpy.context.scene.collection
    out_objs = []
    for idx_s, comp in enumerate(keep_comps):
        sub_bm = bmesh.new()
        v_map: dict[int, bmesh.types.BMVert] = {}
        for f in comp:
            new_vs = []
            for v in f.verts:
                if v.index not in v_map:
                    v_map[v.index] = sub_bm.verts.new(v.co)
                new_vs.append(v_map[v.index])
            try:
                sub_bm.faces.new(new_vs)
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(sub_bm, faces=list(sub_bm.faces))
        me_s = bpy.data.meshes.new(f"{obj.name}_sh{idx_s}")
        sub_bm.to_mesh(me_s)
        sub_bm.free()
        for m in obj.data.materials:
            me_s.materials.append(m)
        sh_obj = bpy.data.objects.new(f"{obj.name}_sh{idx_s}", me_s)
        col.objects.link(sh_obj)
        out_objs.append(sh_obj)
    bm.free()
    bpy.data.objects.remove(obj, do_unlink=True)
    return out_objs


def _retopo_manifold_quadriflow(source_objects: list, name: str, collection, target_faces: int = 300) -> tuple[object, str]:
    """Produce a 100%-quad manifold mesh for complex non-tube parts via solidify -> voxel -> Quadriflow."""
    src_bvh = _build_source_bvh(source_objects)
    obj = _duplicate_and_join(source_objects, name, collection)
    try:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        smod = obj.modifiers.new(name="RetopoSolidify", type="SOLIDIFY")
        smod.thickness = 0.004
        smod.offset = 0.0
        bpy.ops.object.modifier_apply(modifier=smod.name)

        diag = max(float(obj.dimensions.length), 1e-3)
        obj.data.remesh_voxel_size = max(0.0028, min(0.012, diag / 42.0))
        obj.data.use_remesh_fix_poles = True
        rv = bpy.ops.object.voxel_remesh()
        if "FINISHED" not in rv or len(obj.data.polygons) == 0:
            raise RuntimeError(f"voxel_remesh returned {rv}")

        shells = _cleanup_manifold_bmesh_shells(obj)
        if not shells:
            raise RuntimeError("No valid manifold shells after voxel_remesh cleanup")

        tot_polys = max(sum(len(s.data.polygons) for s in shells), 1)
        remeshed_shells = []
        for s_obj in shells:
            tf_s = max(60, int(round(float(target_faces) * (len(s_obj.data.polygons) / tot_polys))))
            bpy.ops.object.select_all(action="DESELECT")
            s_obj.select_set(True)
            bpy.context.view_layer.objects.active = s_obj
            # Check strict manifold precondition before Quadriflow
            bm_chk = bmesh.new()
            bm_chk.from_mesh(s_obj.data)
            is_clean = (
                len(bm_chk.faces) >= 12
                and all(v.is_manifold for v in bm_chk.verts)
                and all(len(e.link_faces) == 2 and e.is_contiguous for e in bm_chk.edges)
            )
            bm_chk.free()
            if is_clean:
                rq = bpy.ops.object.quadriflow_remesh(
                    target_faces=tf_s,
                    use_preserve_sharp=False,
                    use_preserve_boundary=False,
                    use_mesh_symmetry=False,
                )
                if "FINISHED" not in rq or len(s_obj.data.polygons) == 0:
                    # Re-voxel at coarser voxel size so pure-quad manifold voxel mesh stays lightweight without DECIMATE
                    s_obj.data.remesh_voxel_size = max(0.0045, min(0.015, diag / 24.0))
                    s_obj.data.use_remesh_fix_poles = True
                    bpy.ops.object.voxel_remesh()
            remeshed_shells.append(s_obj)

        out = _join_existing_objects(remeshed_shells, name, collection)
        _align_shell_normals_to_source(out, src_bvh, recalc=True)

        # Verify pure/high quad ratio and low surface error
        stats = _poly_stats(out.data)
        dists = []
        if src_bvh is not None:
            for v in out.data.vertices:
                _, _, _, d = src_bvh.find_nearest(v.co)
                if d is not None:
                    dists.append(float(d))
        p95 = float(np.percentile(dists, 95.0)) if dists else 0.0
        if stats["quad_ratio"] < 0.85 or p95 > 0.016 or len(out.data.polygons) == 0:
            raise RuntimeError(f"Quadriflow quality guard triggered (qr={stats['quad_ratio']}, p95={p95:.4f})")

        for poly in out.data.polygons:
            poly.use_smooth = True
        out.data.update()
        vg_skip = out.vertex_groups.get(VG_SKIP_SHRINKWRAP) or out.vertex_groups.new(name=VG_SKIP_SHRINKWRAP)
        if len(out.data.vertices) > 0:
            vg_skip.add(list(range(len(out.data.vertices))), 1.0, "REPLACE")
        return out, "VOXEL_QUADRIFLOW"
    except Exception:
        for cand in list(bpy.data.objects):
            if cand.name == name or cand.name.startswith(f"{name}_sh"):
                bpy.data.objects.remove(cand, do_unlink=True)
        fb = _retopo_clean_quad_single(source_objects, name, collection)
        return fb, "CLEAN_QUAD_FALLBACK"


def _try_structured_tube_or_clean(
    src_list: list,
    sub_name: str,
    axis: str,
    joint_fractions: tuple[float, ...],
    radial_segments: int,
    base_rings: int,
    seam_dir: str,
    collection,
    extend_bot: float = 0.0,
    extend_top: float = 0.0,
    joint_style: str = "DIAMOND_FAN",
    joint_ext_dirs: tuple[str | None, ...] | None = None,
    cap_end_lip: str | None = None,
    joint_band_halves: tuple[float | None, ...] | None = None,
    joint_ring_band: int = 5,
) -> tuple[object, dict]:
    """Attempt ``build_structured_limb_tube`` and fall back to CLEAN_QUAD if error exceeds guard."""
    tube_obj, tube_rep = build_structured_limb_tube(
        src_list,
        name=sub_name,
        axis=axis,
        joint_fractions=joint_fractions,
        radial_segments=radial_segments,
        base_rings=base_rings,
        joint_ring_band=joint_ring_band,
        seam_dir=seam_dir,
        collection=collection,
        extend_bot=extend_bot,
        extend_top=extend_top,
        joint_style=joint_style,
        joint_ext_dirs=joint_ext_dirs,
        cap_end_lip=cap_end_lip,
        joint_band_halves=joint_band_halves,
    )
    if tube_obj is not None and not tube_rep.get("fallback_needed", False):
        return tube_obj, tube_rep
    if tube_obj is not None:
        bpy.data.objects.remove(tube_obj, do_unlink=True)
    fb_obj = _retopo_clean_quad_single(src_list, sub_name, collection)
    return fb_obj, {
        "object_name": fb_obj.name,
        "fallback_to_clean_quad": True,
        "reason": tube_rep.get("warnings", []),
    }


def _retopo_structured_hybrid(
    source_objects: list,
    group_name: str,
    collection,
    char_z_range: tuple[float, float] | None = None,
    joint_style: str = "DIAMOND_FAN",
) -> tuple[object, dict]:
    """Build V5 hybrid retopology: DIAMOND_6_2 joints, stitched torso+sleeves+cuffs, 5-finger hands, L-boots."""
    valid = [o for o in source_objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not valid:
        raise ValueError(f"No valid meshes for STRUCTURED_HYBRID '{group_name}'.")

    if char_z_range is None:
        all_objs = [o for o in bpy.data.objects if o.type == "MESH"]
        zs = [(_world_bbox(o)[0].z, _world_bbox(o)[1].z) for o in all_objs]
        z_min = min(a for a, _ in zs)
        z_max = max(b for _, b in zs)
    else:
        z_min, z_max = char_z_range
    ch = max(z_max - z_min, 0.1)

    sub_objs: list[object] = []
    sub_reports: list[dict] = []
    clean_pool: list[object] = []

    if group_name == "body_skin":
        hand_l_srcs: list[object] = []
        hand_r_srcs: list[object] = []
        leg_srcs: list[object] = []
        for src in valid:
            mn, mx = _world_bbox(src)
            c = 0.5 * (mn + mx)
            sz = mx - mn
            z_norm = (c.z - z_min) / ch
            if abs(c.x) <= 0.05 * ch and z_norm >= 0.72 and sz.z >= 0.025 * ch:
                t_obj, t_rep = _try_structured_tube_or_clean(
                    [src], f"Tmp_{group_name}_neck", "Z", (0.50,), 16, 8, "+Y", collection,
                    joint_style="HORIZONTAL_BAND", joint_ext_dirs=(None,),
                )
                sub_objs.append(t_obj)
                sub_reports.append(t_rep)
            elif sz.z >= 0.25 * ch and c.z <= z_min + 0.55 * ch:
                leg_srcs.append(src)
            elif abs(c.x) >= 0.24 * ch and c.z >= z_min + 0.58 * ch:
                if c.x < 0:
                    hand_l_srcs.append(src)
                else:
                    hand_r_srcs.append(src)
            else:
                clean_pool.append(src)

        if leg_srcs:
            leg_info: list[tuple[object, float, float, float]] = []
            for src in leg_srcs:
                mn_l, mx_l = _world_bbox(src)
                span_l = max(mx_l.z - mn_l.z, 1e-4)
                kf = detect_knee_fraction([src], char_z_range=(z_min, z_max))
                leg_info.append((src, mn_l.z, span_l, mn_l.z + kf * span_l))
            if len(leg_info) == 2 and abs(leg_info[0][3] - leg_info[1][3]) <= 0.030 * ch:
                knee_z_sym = 0.5 * (leg_info[0][3] + leg_info[1][3])
                leg_info = [
                    (src, z0, sp, max(z0 + 0.20 * sp, min(z0 + 0.42 * sp, knee_z_sym)))
                    for src, z0, sp, _ in leg_info
                ]
            leg_joint_style = "PATELLA_LOOP" if str(joint_style).upper() != "HORIZONTAL_BAND" else "HORIZONTAL_BAND"
            for src, z0, sp, kz in leg_info:
                mn_l, mx_l = _world_bbox(src)
                side = "l" if 0.5 * (mn_l.x + mx_l.x) < 0 else "r"
                knee_f = (kz - z0) / sp
                t_obj, t_rep = _try_structured_tube_or_clean(
                    [src], f"Tmp_{group_name}_leg_{side}", "Z", (knee_f,), 16, 13, "+Y", collection,
                    extend_bot=0.012,
                    joint_style=leg_joint_style,
                    joint_ext_dirs=("-Y",),
                    joint_band_halves=(0.030 * ch,),
                    joint_ring_band=5,
                )
                sub_objs.append(t_obj)
                sub_reports.append(t_rep)

        for side, h_srcs in (("r", hand_r_srcs), ("l", hand_l_srcs)):
            if not h_srcs:
                continue
            main_hands = [o for o in h_srcs if (_world_bbox(o)[1].x - _world_bbox(o)[0].x) >= 0.08 * ch]
            if not main_hands:
                clean_pool.extend(h_srcs)
                continue
            h_lm = estimate_hand_landmarks(main_hands, side=side)
            h_obj, h_rep = build_parametric_anime_hand(
                h_lm, side=side, name=f"Tmp_Hand_{side.upper()}", collection=collection
            )
            h_fit = fit_hand_template_to_target(h_obj, main_hands, h_lm)
            h_sk = create_hand_test_shapekey(h_obj, h_lm, key_name="hand_fist_test")
            for hs in main_hands:
                if hs.data.materials and hs.data.materials[0] is not None:
                    h_obj.data.materials.append(hs.data.materials[0])
                    break
            sub_objs.append(h_obj)
            sub_reports.append({"template": h_rep, "fit": h_fit, "shapekey": h_sk})
    elif group_name == "clothes":
        arm_l_srcs: list[object] = []
        arm_r_srcs: list[object] = []
        torso_srcs: list[object] = []
        quad_detail_srcs: list[object] = []
        for src in valid:
            mn, mx = _world_bbox(src)
            c = 0.5 * (mn + mx)
            sz = mx - mn
            if abs(c.x) >= 0.12 * ch and c.z >= z_min + 0.62 * ch:
                if c.x < 0:
                    arm_l_srcs.append(src)
                else:
                    arm_r_srcs.append(src)
            elif abs(c.x) < 0.12 * ch and sz.x >= 0.14 * ch and mn.z <= z_min + 0.45 * ch:
                torso_srcs.append(src)
            else:
                quad_detail_srcs.append(src)

        arm_all = arm_l_srcs + arm_r_srcs
        armhole_z_range = None
        if arm_all:
            armhole_z_range = (
                min(_world_bbox(o)[0].z for o in arm_all),
                max(_world_bbox(o)[1].z for o in arm_all),
            )

        torso_obj = None
        torso_rep = None
        if torso_srcs:
            t_obj, t_rep = build_structured_torso_mesh(
                torso_srcs,
                name=f"Tmp_{group_name}_torso",
                collection=collection,
                char_z_range=(z_min, z_max),
                armhole_z_range=armhole_z_range,
                sleeve_objects=arm_all if arm_all else None,
            )
            if t_obj is not None and not t_rep.get("fallback_needed", False):
                torso_obj = t_obj
                torso_rep = t_rep
            else:
                if t_obj is not None:
                    bpy.data.objects.remove(t_obj, do_unlink=True)
                clean_pool.extend(torso_srcs)

        can_stitch = (
            torso_obj is not None
            and "lida_torso_armhole_meta" in torso_obj
            and str(joint_style).upper() == "DIAMOND_FAN"
        )
        sleeve_objs: dict[str, object] = {}
        sleeve_reps: list[dict] = []

        for side, a_srcs in (("l", arm_l_srcs), ("r", arm_r_srcs)):
            if not a_srcs:
                continue
            mn_a = min(_world_bbox(o)[0].x for o in a_srcs)
            mx_a = max(_world_bbox(o)[1].x for o in a_srcs)
            span_a = max(mx_a - mn_a, 1e-4)
            if side == "l":
                raw_j = [(-0.290 * ch, None, None), (-0.205 * ch, "+Y", 0.032 * ch), (-0.122 * ch, "+Z", 0.030 * ch)]
                ext_b, ext_t, lip = 0.0, (0.0 if can_stitch else 0.036), "bot"
            else:
                raw_j = [(0.122 * ch, "+Z", 0.030 * ch), (0.205 * ch, "+Y", 0.032 * ch), (0.290 * ch, None, None)]
                ext_b, ext_t, lip = (0.0 if can_stitch else 0.036), 0.0, "top"
            j_tuples = sorted((max(0.06, min(0.94, (jx - mn_a) / span_a)), ed, bh) for jx, ed, bh in raw_j)
            s_obj, s_rep = _try_structured_tube_or_clean(
                a_srcs,
                f"Tmp_{group_name}_sleeve_{side}",
                "X",
                tuple(jf for jf, _, _ in j_tuples),
                20,
                12,
                "-Z",
                collection,
                extend_bot=ext_b,
                extend_top=ext_t,
                joint_style=joint_style,
                joint_ext_dirs=tuple(ed for _, ed, _ in j_tuples),
                cap_end_lip=lip,
                joint_band_halves=tuple(bh for _, _, bh in j_tuples),
            )
            sleeve_reps.append(s_rep)
            if s_rep.get("fallback_to_clean_quad", False):
                can_stitch = False
                sub_objs.append(s_obj)
            else:
                sleeve_objs[side] = s_obj

        stitched_ok = False
        if can_stitch and torso_obj is not None and sleeve_objs:
            stitched_obj, stitch_rep = stitch_torso_and_sleeves(
                torso_obj,
                sleeve_objs.get("l"),
                sleeve_objs.get("r"),
                torso_srcs + arm_l_srcs + arm_r_srcs,
                name=f"Tmp_{group_name}_torso_sleeves",
                collection=collection,
            )
            if stitched_obj is not None and not stitch_rep.get("fallback_needed", False):
                stitched_ok = True
                sub_objs.append(stitched_obj)
                if torso_rep is not None:
                    sub_reports.append(torso_rep)
                sub_reports.extend(sleeve_reps)
                sub_reports.append(stitch_rep)

        if not stitched_ok:
            if torso_obj is not None:
                sub_objs.append(torso_obj)
                if torso_rep is not None:
                    sub_reports.append(torso_rep)
            for sd in ("l", "r"):
                if sd in sleeve_objs:
                    sub_objs.append(sleeve_objs[sd])
            sub_reports.extend(sleeve_reps)

        for idx_d, src in enumerate(quad_detail_srcs):
            tf = max(140, min(600, int(len(src.data.polygons) * 0.28)))
            q_obj, q_mode = _retopo_manifold_quadriflow([src], f"Tmp_{group_name}_q_{idx_d}", collection, target_faces=tf)
            sub_objs.append(q_obj)
            sub_reports.append({"object_name": src.name, "mode": q_mode})
    elif group_name == "shoes_socks":
        boot_l_srcs: list[object] = []
        boot_r_srcs: list[object] = []
        for src in valid:
            mn, mx = _world_bbox(src)
            c = 0.5 * (mn + mx)
            sz = mx - mn
            if mn.z >= z_min + 0.09 * ch and sz.z >= 0.05 * ch:
                side = "l" if c.x < 0 else "r"
                t_obj, t_rep = _try_structured_tube_or_clean(
                    [src], f"Tmp_{group_name}_sock_{side}", "Z", (), 16, 10, "+Y", collection,
                    extend_top=0.003, joint_style="HORIZONTAL_BAND",
                )
                sub_objs.append(t_obj)
                sub_reports.append(t_rep)
            elif sz.z < 0.08 * ch and c.z > z_min + 0.04 * ch and mn.z > z_min + 0.025 * ch:
                clean_pool.append(src)
            elif c.x < 0:
                boot_l_srcs.append(src)
            else:
                boot_r_srcs.append(src)

        for b_side, b_srcs in (("l", boot_l_srcs), ("r", boot_r_srcs)):
            if not b_srcs:
                continue
            b_obj, b_rep = build_structured_boot_mesh(
                b_srcs, side=b_side, name=f"Tmp_boot_{b_side}", collection=collection
            )
            if b_obj is not None and not b_rep.get("fallback_needed", False):
                sub_objs.append(b_obj)
                sub_reports.append(b_rep)
            else:
                if b_obj is not None:
                    bpy.data.objects.remove(b_obj, do_unlink=True)
                clean_pool.extend(b_srcs)
                sub_reports.append({"object_name": f"boot_{b_side}", "fallback_to_clean_quad": True})
    else:
        clean_pool = list(valid)

    if clean_pool:
        for idx_c, src in enumerate(clean_pool):
            c_obj = _retopo_clean_quad_single([src], f"Tmp_{group_name}_clean_{idx_c}", collection)
            sub_objs.append(c_obj)
            sub_reports.append({"object_name": src.name, "mode": "CLEAN_QUAD"})

    out_name = f"Retopo_{group_name}"
    joined = _join_existing_objects(sub_objs, out_name, collection)
    return joined, {"sub_parts": sub_reports}


def retopo_part_group(
    source_objects: list,
    group_name: str,
    mode: str = "CLEAN_QUAD",
    target_faces: int | None = None,
    collection=None,
    joint_style: str = "DIAMOND_FAN",
    char_z_range: tuple[float, float] | None = None,
) -> tuple[object, dict]:
    """Retopologize a non-face part group via STRUCTURED_HYBRID, CLEAN_QUAD, or VOXEL_QUADRIFLOW."""
    target_col = collection if collection is not None else bpy.context.scene.collection
    out_name = f"Retopo_{group_name}"
    req_mode = str(mode).upper()
    actual_mode = req_mode
    fallback_used = False
    warnings: list[str] = []
    extra_meta: dict = {}

    if req_mode == "STRUCTURED_HYBRID":
        obj, hybrid_info = _retopo_structured_hybrid(
            source_objects, group_name, target_col, char_z_range=char_z_range, joint_style=joint_style
        )
        extra_meta["hybrid"] = hybrid_info
        actual_mode = "STRUCTURED_HYBRID"
    elif req_mode == "VOXEL_QUADRIFLOW":
        src_bvh = _build_source_bvh(source_objects)
        obj = _duplicate_and_join(source_objects, out_name, target_col)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        dims = obj.dimensions
        diag = max(float(dims.length), 1e-3)
        t_faces = int(target_faces) if (target_faces and target_faces > 0) else max(400, min(4000, len(obj.data.polygons) // 2))
        voxel_size = max(0.0025, min(0.025, diag / max(20.0, (t_faces ** 0.5) * 2.2)))

        try:
            obj.data.remesh_voxel_size = voxel_size
            res_v = bpy.ops.object.voxel_remesh()
            if "FINISHED" not in res_v:
                raise RuntimeError(f"voxel_remesh returned {res_v}")

            _align_shell_normals_to_source(obj, src_bvh, recalc=True)

            res_q = bpy.ops.object.quadriflow_remesh(
                target_faces=t_faces,
                use_preserve_sharp=False,
                use_preserve_boundary=False,
                use_mesh_symmetry=False,
            )
            if "FINISHED" not in res_q or len(obj.data.polygons) == 0:
                raise RuntimeError(f"quadriflow_remesh returned {res_q}")
            _align_shell_normals_to_source(obj, src_bvh, recalc=True)
            actual_mode = "VOXEL_QUADRIFLOW"
        except Exception as exc:
            fallback_used = True
            actual_mode = "CLEAN_QUAD_FALLBACK"
            warnings.append(
                f"VOXEL_QUADRIFLOW failed on '{group_name}' ({exc}); fell back to CLEAN_QUAD."
            )
            bpy.data.objects.remove(obj, do_unlink=True)
            obj = _duplicate_and_join(source_objects, out_name, target_col)
            _apply_clean_quad(obj, target_faces=target_faces, src_bvh=src_bvh)
    elif req_mode == "CLEAN_QUAD":
        src_bvh = _build_source_bvh(source_objects)
        obj = _duplicate_and_join(source_objects, out_name, target_col)
        _apply_clean_quad(obj, target_faces=target_faces, src_bvh=src_bvh)
        actual_mode = "CLEAN_QUAD"
    else:
        warnings.append(f"Unknown mode '{mode}'; using CLEAN_QUAD.")
        src_bvh = _build_source_bvh(source_objects)
        obj = _duplicate_and_join(source_objects, out_name, target_col)
        _apply_clean_quad(obj, target_faces=target_faces, src_bvh=src_bvh)
        actual_mode = "CLEAN_QUAD"

    obj["lida_category"] = group_name
    stats = _poly_stats(obj.data)
    report = make_report(
        "lida_retopo_bake.retopo_part.v4",
        status="warning" if warnings else "ok",
        warnings=warnings,
        group_name=group_name,
        object_name=obj.name,
        requested_mode=req_mode,
        actual_mode=actual_mode,
        fallback_used=fallback_used,
        source_names=[o.name for o in source_objects if o is not None],
        **stats,
        **extra_meta,
    )
    return obj, report


def retopo_character(
    source_objects: list,
    part_plan: dict | None = None,
    landmarks: dict | None = None,
    non_face_mode: str = "STRUCTURED_HYBRID",
    collection_name: str = RETOPO_COLLECTION,
    joint_style: str = "DIAMOND_FAN",
) -> tuple[dict, dict]:
    """Retopologize a full character (V4 face + diamond/fan joints + torso/sleeves/cuffs + hands + L-boots)."""
    mesh_objs = [o for o in source_objects if o is not None and o.type == "MESH"]
    obj_by_name = {o.name: o for o in mesh_objs}

    plan = part_plan if part_plan is not None else classify_parts(mesh_objs)
    groups = plan.get("groups", {})
    col = _get_or_create_collection(collection_name)

    zs = [(_world_bbox(o)[0].z, _world_bbox(o)[1].z) for o in mesh_objs] if mesh_objs else [(0.0, 1.0)]
    char_z_range = (min(a for a, _ in zs), max(b for _, b in zs))

    retopo_map: dict[str, object] = {}
    pair_map: dict[str, list[str]] = {}
    part_reports: dict[str, dict] = {}
    warnings: list[str] = list(plan.get("warnings", []))

    face_names = groups.get("face", [])
    face_objs = [obj_by_name[n] for n in face_names if n in obj_by_name]
    est_landmarks = landmarks
    if face_objs:
        if est_landmarks is None:
            est_landmarks = estimate_face_landmarks(face_objs)
        face_obj, face_tpl_rep = build_parametric_anime_face(
            est_landmarks,
            name="Retopo_Face",
            collection=col,
            eye_rings=3,
            add_eyeballs=True,
        )
        fit_rep = fit_face_template_to_target(face_obj, face_objs, est_landmarks)
        face_obj["lida_category"] = "face"
        retopo_map["face"] = face_obj
        pair_map[face_obj.name] = [o.name for o in face_objs]
        part_reports["face"] = {
            "template": face_tpl_rep,
            "fit": fit_rep,
        }
        warnings.extend(fit_rep.get("warnings", []))
    else:
        warnings.append("No face meshes found in part_plan; skipping face retopology.")

    for cat in CATEGORIES:
        if cat in ("face", "debris"):
            continue
        cat_names = groups.get(cat, [])
        cat_objs = [obj_by_name[n] for n in cat_names if n in obj_by_name]
        if not cat_objs:
            continue
        r_obj, r_rep = retopo_part_group(
            cat_objs,
            group_name=cat,
            mode=non_face_mode,
            collection=col,
            joint_style=joint_style,
            char_z_range=char_z_range,
        )
        r_obj["lida_category"] = cat
        retopo_map[cat] = r_obj
        pair_map[r_obj.name] = [o.name for o in cat_objs]
        part_reports[cat] = r_rep
        warnings.extend(r_rep.get("warnings", []))

    debris_names = groups.get("debris", [])
    if debris_names:
        warnings.append(f"Skipped debris parts: {debris_names}")

    status = "warning" if warnings else "ok"
    report = make_report(
        "lida_retopo_bake.retopo_character.v4",
        status=status,
        warnings=warnings,
        collection=col.name,
        non_face_mode=non_face_mode,
        joint_style=joint_style,
        landmarks=est_landmarks,
        pair_map=pair_map,
        retopo_objects={k: v.name for k, v in retopo_map.items()},
        part_reports=part_reports,
    )
    return retopo_map, report


__all__ = [
    "retopo_part_group",
    "retopo_character",
]
