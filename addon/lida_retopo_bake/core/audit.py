# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Mesh topology, UV fragmentation, shrinkwrap, mouth/eye/joint auditing and deterministic snapshots."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import bpy
import bmesh
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import (
    MAT_FACE_SKIN,
    VG_MOUTH_CAVITY,
    VG_MOUTH_INNER_FOLD,
    VG_SW_PROTECT,
    make_report,
)
from . import uv_layout


UNVERIFIED_DEFAULT = [
    "visual appearance and silhouette fidelity in target shader without human inspection",
    "evaluated deformation under full-body animation outside tested mouth/eye/joint checks",
    "target VRM/FBX export re-import parity",
]


def _stable_json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": "NaN" if math.isnan(value) else "+Inf" if value > 0 else "-Inf"}
    if isinstance(value, dict):
        return {str(k): _stable_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stable_json_value(v) for v in value]
    return value


def _sha256_json(value) -> str:
    payload = json.dumps(
        _stable_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_face_mesh(obj: bpy.types.Object) -> bool:
    if obj.get("lida_category") == "face":
        return True
    if any(s.material and s.material.name == MAT_FACE_SKIN for s in obj.material_slots):
        return True
    if obj.vertex_groups.get(VG_MOUTH_CAVITY) is not None or obj.vertex_groups.get(VG_MOUTH_INNER_FOLD) is not None:
        return True
    name_l = obj.name.lower()
    return "face" in name_l and "hair" not in name_l


def _inspect_single_mesh_geometry(obj: bpy.types.Object, dup_eps: float = 1e-6, area_eps: float = 1e-12) -> dict:
    """Inspect vertex/face/quad/ngon/manifold/wire/duplicate/flipped-normal metrics via bmesh."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    nonfinite_coords = 0
    for v in mesh.vertices:
        if not all(math.isfinite(c) for c in v.co):
            nonfinite_coords += 1

    triangles = 0
    quads = 0
    ngons = 0
    for poly in mesh.polygons:
        vc = len(poly.vertices)
        if vc == 3:
            triangles += 1
        elif vc == 4:
            quads += 1
        else:
            ngons += 1

    n_faces = len(mesh.polygons)
    quad_ratio = (quads / n_faces) if n_faces > 0 else 0.0

    duplicate_vertices = 0
    if n_verts > 1 and nonfinite_coords == 0:
        kd = KDTree(n_verts)
        for i, v in enumerate(mesh.vertices):
            kd.insert(v.co, i)
        kd.balance()
        for i, v in enumerate(mesh.vertices):
            hits = kd.find_range(v.co, dup_eps)
            if any(idx < i for _, idx, _ in hits):
                duplicate_vertices += 1

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    degenerate_faces = sum(1 for f in bm.faces if f.calc_area() <= area_eps)
    wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    non_manifold_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)

    non_contiguous_edges = sum(1 for e in bm.edges if len(e.link_faces) == 2 and not e.is_contiguous)
    inverted_shells = 0
    visited = set()
    for f in bm.faces:
        if f.index in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f.index)
        is_closed = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                if len(e.link_faces) != 2:
                    is_closed = False
                for lf in e.link_faces:
                    if lf.index not in visited:
                        visited.add(lf.index)
                        stack.append(lf)
        if is_closed and comp:
            vol6 = 0.0
            for cf in comp:
                v0 = cf.verts[0].co
                for i in range(1, len(cf.verts) - 1):
                    v1 = cf.verts[i].co
                    v2 = cf.verts[i + 1].co
                    vol6 += v0.dot(v1.cross(v2))
            if vol6 < -1e-9:
                inverted_shells += 1

    flipped_normals = non_contiguous_edges + inverted_shells
    n_edges = len(bm.edges)
    bm.free()

    return {
        "vertices": n_verts,
        "edges": n_edges,
        "faces": n_faces,
        "triangles": triangles,
        "quads": quads,
        "ngons": ngons,
        "quad_ratio": round(quad_ratio, 6),
        "degenerate_faces": degenerate_faces,
        "nonfinite_coords": nonfinite_coords,
        "non_manifold_edges": non_manifold_edges,
        "non_manifold_verts": non_manifold_verts,
        "boundary_edges": boundary_edges,
        "wire_edges": wire_edges,
        "duplicate_vertices": duplicate_vertices,
        "flipped_normals": flipped_normals,
    }


def _check_highpoly_normal_alignment(
    obj: bpy.types.Object,
    targets: list[bpy.types.Object],
) -> dict:
    """Compare non-protected retopo polygon normals against nearest high-poly normals."""
    mesh = obj.data
    if not targets or len(mesh.polygons) == 0:
        return {"checked": False, "inverted_count": 0, "checked_faces": 0, "mean_normal_dot": 1.0}

    bm_hi = bmesh.new()
    try:
        for t_obj in targets:
            if t_obj is None or t_obj.type != "MESH" or len(t_obj.data.polygons) == 0:
                continue
            tmp = bmesh.new()
            tmp.from_mesh(t_obj.data)
            tmp.transform(t_obj.matrix_world)
            vmap = {v.index: bm_hi.verts.new(v.co) for v in tmp.verts}
            bm_hi.verts.ensure_lookup_table()
            for f in tmp.faces:
                try:
                    bm_hi.faces.new([vmap[v.index] for v in f.verts])
                except ValueError:
                    pass
            tmp.free()
        if len(bm_hi.faces) == 0:
            return {"checked": False, "inverted_count": 0, "checked_faces": 0, "mean_normal_dot": 1.0}
        bm_hi.normal_update()
        bvh = BVHTree.FromBMesh(bm_hi)
    finally:
        bm_hi.free()

    prot_group_names = (
        VG_SW_PROTECT,
        "hand_wrist",
        "hand_palm",
        "finger_thumb",
        "finger_index",
        "finger_middle",
        "finger_ring",
        "finger_pinky",
    )
    prot_idxs = {obj.vertex_groups[g].index for g in prot_group_names if g in obj.vertex_groups}
    prot_verts: set[int] = set()
    if prot_idxs:
        for v in mesh.vertices:
            for g in v.groups:
                if g.group in prot_idxs and g.weight > 0.5:
                    prot_verts.add(v.index)
                    break

    # Identify closed contiguous positive-volume shells (solidified double-walled parts whose back wall opposes open sheets)
    closed_positive_polys: set[int] = set()
    bm_sh = bmesh.new()
    try:
        bm_sh.from_mesh(mesh)
        bm_sh.faces.ensure_lookup_table()
        bm_sh.edges.ensure_lookup_table()
        vis_sh: set[int] = set()
        for f in bm_sh.faces:
            if f.index in vis_sh:
                continue
            st = [f]
            comp = []
            vis_sh.add(f.index)
            is_closed = True
            while st:
                cur = st.pop()
                comp.append(cur)
                for e in cur.edges:
                    if len(e.link_faces) != 2 or not e.is_contiguous:
                        is_closed = False
                    for lf in e.link_faces:
                        if lf.index not in vis_sh:
                            vis_sh.add(lf.index)
                            st.append(lf)
            if is_closed and comp:
                vol6 = 0.0
                for cf in comp:
                    v0 = cf.verts[0].co
                    for i in range(1, len(cf.verts) - 1):
                        v1 = cf.verts[i].co
                        v2 = cf.verts[i + 1].co
                        vol6 += v0.dot(v1.cross(v2))
                if vol6 > 1e-9:
                    closed_positive_polys.update(cf.index for cf in comp)
    finally:
        bm_sh.free()

    mw = obj.matrix_world
    norm_mat = mw.to_3x3().inverted_safe().transposed()
    dots: list[float] = []
    inverted = 0
    for poly in mesh.polygons:
        if poly.index in closed_positive_polys:
            continue
        if prot_verts and all(vi in prot_verts for vi in poly.vertices):
            continue
        w_center = mw @ poly.center
        w_norm = norm_mat @ poly.normal
        if w_norm.length < 1e-8:
            continue
        w_norm.normalize()
        loc, hit_norm, _, _ = bvh.find_nearest(w_center)
        if loc is not None and hit_norm is not None:
            d = float(w_norm.dot(hit_norm))
            dots.append(d)
            if d < -0.1:
                inverted += 1

    mean_dot = (sum(dots) / len(dots)) if dots else 1.0
    return {
        "checked": True,
        "checked_faces": len(dots),
        "inverted_count": inverted,
        "mean_normal_dot": round(mean_dot, 4),
    }


def _resolve_high_poly_targets(obj: bpy.types.Object, high_poly_map: dict | None) -> list[bpy.types.Object]:
    if not high_poly_map:
        return []
    targets = None
    if obj.name in high_poly_map:
        targets = high_poly_map[obj.name]
    else:
        cat = obj.get("lida_category")
        if isinstance(cat, str) and cat in high_poly_map:
            targets = high_poly_map[cat]
        else:
            low_l = obj.name.lower()
            for key, val in high_poly_map.items():
                if key.lower() in low_l:
                    targets = val
                    break
    if not targets:
        return []
    out: list[bpy.types.Object] = []
    for item in targets:
        if isinstance(item, str):
            found = bpy.data.objects.get(item)
            if found is not None and found.type == "MESH":
                out.append(found)
        elif getattr(item, "type", None) == "MESH":
            out.append(item)
    return out


def audit_meshes(mesh_objects: Iterable[bpy.types.Object], high_poly_map: dict | None = None) -> dict:
    """Audit geometry, UV quality/fragmentation, shrinkwrap error, mouth/eye topology, and joint topology."""
    objs = [o for o in mesh_objects if o is not None and getattr(o, "type", None) == "MESH"]
    if not objs:
        return make_report(
            "lida.retopo.audit.v1",
            status="warning",
            warnings=["No mesh objects supplied for audit"],
            unverified=list(UNVERIFIED_DEFAULT),
            meshes={},
        )

    from . import mouth_topology, shrinkwrap

    try:
        from . import joint_topology
    except ImportError:
        joint_topology = None

    uv_report = uv_layout.audit_uv_quality(objs)
    uv_by_name = uv_report.get("meshes", {})

    meshes_report: dict[str, dict] = {}
    warnings: list[str] = list(uv_report.get("warnings", []))
    unverified = list(UNVERIFIED_DEFAULT)

    total_verts = 0
    total_faces = 0
    total_quads = 0
    total_wire_edges = 0
    total_non_manifold = 0
    all_high_objs: list[bpy.types.Object] = []
    seen_high: set[str] = set()

    for obj in objs:
        geom = _inspect_single_mesh_geometry(obj)
        total_verts += geom["vertices"]
        total_faces += geom["faces"]
        total_quads += geom["quads"]
        total_wire_edges += geom["wire_edges"]
        total_non_manifold += geom["non_manifold_edges"]

        if geom["nonfinite_coords"] > 0:
            warnings.append(f"{obj.name}: {geom['nonfinite_coords']} non-finite vertex coordinates")
        if geom["wire_edges"] > 0:
            warnings.append(f"{obj.name}: {geom['wire_edges']} wire_edges detected")
        if geom["non_manifold_edges"] > 0:
            warnings.append(f"{obj.name}: {geom['non_manifold_edges']} non-manifold edges")
        if geom["ngons"] > 0:
            warnings.append(f"{obj.name}: {geom['ngons']} n-gons")
        if geom["degenerate_faces"] > 0:
            warnings.append(f"{obj.name}: {geom['degenerate_faces']} degenerate faces")
        if geom["flipped_normals"] > 0:
            warnings.append(f"{obj.name}: {geom['flipped_normals']} flipped/non-contiguous normals")

        sw_targets = _resolve_high_poly_targets(obj, high_poly_map)
        for h in sw_targets:
            if h.name not in seen_high:
                seen_high.add(h.name)
                all_high_objs.append(h)

        if sw_targets:
            sw_res = shrinkwrap.measure_surface_error(obj, sw_targets)
            if sw_res.get("warnings"):
                warnings.extend(f"{obj.name}: {w}" for w in sw_res["warnings"])
            normal_align = _check_highpoly_normal_alignment(obj, sw_targets)
            inv_cnt = normal_align["inverted_count"]
            chk_cnt = normal_align["checked_faces"]
            if chk_cnt > 0 and (inv_cnt > max(5, int(0.10 * chk_cnt)) or normal_align["mean_normal_dot"] < 0.0):
                geom["flipped_normals"] += inv_cnt
                geom["inverted_vs_highpoly"] = inv_cnt
                geom["mean_normal_dot"] = normal_align["mean_normal_dot"]
                warnings.append(
                    f"{obj.name}: {inv_cnt}/{chk_cnt} faces have inward/inverted normals vs high-poly "
                    f"(mean_dot={normal_align['mean_normal_dot']})"
                )
        else:
            sw_res = {"status": "not_verified", "reason": "No high-poly target mapped"}
            unverified.append(f"{obj.name}: shrinkwrap surface error (no high_poly_map target)")

        mouth_res = None
        if _is_face_mesh(obj):
            mouth_res = mouth_topology.validate_mouth_topology(obj)
            if mouth_res.get("status") != "ok":
                for w in mouth_res.get("warnings", []):
                    warnings.append(f"{obj.name} mouth_topology: {w}")

        meshes_report[obj.name] = {
            "geometry": geom,
            "uv": uv_by_name.get(obj.name, {"uv_missing": True}),
            "shrinkwrap_error": sw_res,
            "mouth_topology": mouth_res,
        }

    # Joint topology audit integration
    joint_res = None
    if joint_topology is not None and hasattr(joint_topology, "audit_joint_topology"):
        joint_res = joint_topology.audit_joint_topology(objs, source_objects=all_high_objs or None)
        if isinstance(joint_res, dict):
            if joint_res.get("warnings"):
                warnings.extend(joint_res["warnings"])
            if joint_res.get("unverified"):
                unverified.extend(joint_res["unverified"])

    overall_quad_ratio = (total_quads / total_faces) if total_faces > 0 else 0.0
    status = "warning" if warnings else "ok"

    ring_tilt_mean = None
    ring_tilt_max = None
    hand_quad_min = None
    min_finger_loops = None
    boot_quad_min = None
    if isinstance(joint_res, dict):
        ring_tilt_mean = joint_res.get("ring_tilt_deg_mean")
        ring_tilt_max = joint_res.get("ring_tilt_deg_max")
        hands_dict = joint_res.get("hands") or {}
        if isinstance(hands_dict, dict) and hands_dict:
            qrs = [h.get("quad_ratio") for h in hands_dict.values() if isinstance(h, dict) and h.get("quad_ratio") is not None]
            fls = [h.get("min_finger_loops") for h in hands_dict.values() if isinstance(h, dict) and h.get("min_finger_loops") is not None]
            if qrs:
                hand_quad_min = min(qrs)
            if fls:
                min_finger_loops = min(fls)
        boots_dict = joint_res.get("boots") or {}
        if isinstance(boots_dict, dict) and boots_dict:
            bqrs = [b.get("quad_ratio") for b in boots_dict.values() if isinstance(b, dict) and b.get("quad_ratio") is not None]
            if bqrs:
                boot_quad_min = min(bqrs)

    return make_report(
        "lida.retopo.audit.v1",
        status=status,
        warnings=warnings,
        unverified=sorted(set(unverified)),
        meshes=meshes_report,
        joint_topology=joint_res,
        summary={
            "object_count": len(objs),
            "total_vertices": total_verts,
            "total_faces": total_faces,
            "overall_quad_ratio": round(overall_quad_ratio, 6),
            "total_wire_edges": total_wire_edges,
            "total_non_manifold_edges": total_non_manifold,
            "max_uv_tiny_fragment_ratio": uv_report.get("summary", {}).get("max_tiny_fragment_ratio", 0.0),
            "ring_tilt_deg_mean": ring_tilt_mean,
            "ring_tilt_deg_max": ring_tilt_max,
            "hand_quad_ratio_min": hand_quad_min,
            "min_finger_loops": min_finger_loops,
            "boot_quad_ratio_min": boot_quad_min,
        },
    )


def snapshot_meshes(mesh_objects: Iterable[bpy.types.Object], input_path: str | None = None) -> dict:
    """Create a deterministic SHA-256 snapshot of mesh geometry, UVs, groups, shape keys, and slots."""
    objs = sorted(
        [o for o in mesh_objects if o is not None and getattr(o, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if not objs:
        return make_report(
            "lida.retopo.snapshot.v1",
            status="error",
            warnings=["No mesh objects supplied for snapshot"],
            meshes={},
        )

    source_info = {"path": None, "sha256": None}
    resolved_path = input_path or (bpy.data.filepath if bpy.data.filepath else None)
    if resolved_path and Path(resolved_path).is_file():
        p = Path(resolved_path)
        source_info = {"path": str(p), "name": p.name, "sha256": _file_sha256(p)}

    meshes_data: dict[str, dict] = {}
    for obj in objs:
        mesh = obj.data
        coords = [tuple(float(c) for c in v.co) for v in mesh.vertices]
        edges = [tuple(int(i) for i in e.vertices) for e in mesh.edges]
        faces = [tuple(int(i) for i in p.vertices) for p in mesh.polygons]

        uv_hashes = {}
        for layer in mesh.uv_layers:
            uv_coords = [tuple(float(val) for val in item.uv) for item in layer.data]
            uv_hashes[layer.name] = {"count": len(uv_coords), "sha256": _sha256_json(uv_coords)}

        group_names = {g.index: g.name for g in obj.vertex_groups}
        weights = [
            sorted((group_names[g.group], float(g.weight)) for g in v.groups if g.group in group_names)
            for v in mesh.vertices
        ]

        shape_keys = {}
        if mesh.shape_keys is not None:
            for kb in mesh.shape_keys.key_blocks:
                kb_pts = [tuple(float(c) for c in item.co) for item in kb.data]
                shape_keys[kb.name] = {
                    "count": len(kb_pts),
                    "relative_key": kb.relative_key.name if kb.relative_key else None,
                    "sha256": _sha256_json(kb_pts),
                }

        mat_slots = {
            "slots": [(s.material.name if s.material else None, s.link) for s in obj.material_slots],
            "polygon_material_indices": [int(p.material_index) for p in mesh.polygons],
        }

        meshes_data[obj.name] = {
            "coordinates": {"count": len(coords), "sha256": _sha256_json(coords)},
            "topology": {
                "vertices": len(coords),
                "edges": len(edges),
                "faces": len(faces),
                "sha256": _sha256_json({"edges": edges, "faces": faces}),
            },
            "uv": uv_hashes,
            "vertex_groups": {"count": len(weights), "sha256": _sha256_json(weights)},
            "shape_keys": shape_keys,
            "material_slots": {"count": len(obj.material_slots), "sha256": _sha256_json(mat_slots)},
        }

    return make_report(
        "lida.retopo.snapshot.v1",
        status="ok",
        unverified=list(UNVERIFIED_DEFAULT),
        source=source_info,
        meshes=meshes_data,
    )


def compare_snapshots(left: dict, right: dict) -> dict:
    """Compare two snapshots produced by `snapshot_meshes` (pure Python compatible)."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("left and right snapshots must be dicts")

    left_meshes = left.get("meshes", {})
    right_meshes = right.get("meshes", {})
    differences: list[dict] = []

    for name in sorted(set(left_meshes.keys()) | set(right_meshes.keys())):
        if name not in left_meshes:
            differences.append({"mesh": name, "field": "object", "change": "added"})
            continue
        if name not in right_meshes:
            differences.append({"mesh": name, "field": "object", "change": "removed"})
            continue
        l_fields = left_meshes[name]
        r_fields = right_meshes[name]
        for field in sorted(set(l_fields.keys()) | set(r_fields.keys())):
            if l_fields.get(field) != r_fields.get(field):
                differences.append({
                    "mesh": name,
                    "field": field,
                    "before": l_fields.get(field),
                    "after": r_fields.get(field),
                })

    equal = len(differences) == 0
    return make_report(
        "lida.retopo.snapshot_compare.v1",
        status="ok" if equal else "warning",
        warnings=[] if equal else [f"{len(differences)} snapshot difference(s) detected"],
        equal=equal,
        differences=differences,
        sources=[left.get("source"), right.get("source")],
    )
