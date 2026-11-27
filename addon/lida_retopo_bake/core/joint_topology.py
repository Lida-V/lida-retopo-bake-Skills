# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""V4 structured limb tubes (strict horizontal rings + 3-to-1 diamond/fan joints), V4 torso, L-shaped quad boots, and auditing."""

from __future__ import annotations

import json
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    UV_LAYER_NAME,
    VG_FINGER_INDEX,
    VG_FINGER_MIDDLE,
    VG_FINGER_PINKY,
    VG_FINGER_RING,
    VG_FINGER_THUMB,
    VG_HAND_PALM,
    VG_HAND_WRIST,
    VG_UV_PREUNWRAPPED,
    make_report,
)
from .math_utils import compute_projection_stats


_AXIS_MAP = {
    "X": (0, 1, 2),
    "Y": (1, 0, 2),
    "Z": (2, 0, 1),
}

_SEAM_DIR_MAP = {
    "+X": Vector((1.0, 0.0, 0.0)),
    "-X": Vector((-1.0, 0.0, 0.0)),
    "+Y": Vector((0.0, 1.0, 0.0)),
    "-Y": Vector((0.0, -1.0, 0.0)),
    "+Z": Vector((0.0, 0.0, 1.0)),
    "-Z": Vector((0.0, 0.0, -1.0)),
}


def _build_bvh_and_verts(source_objects: list) -> tuple[BVHTree | None, np.ndarray]:
    """Build combined world-space BVHTree and vertex cloud from ``source_objects``."""
    valid = [o for o in source_objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not valid:
        return None, np.zeros((0, 3), dtype=np.float64)

    bm = bmesh.new()
    pts: list[np.ndarray] = []
    try:
        for obj in valid:
            tmp = bmesh.new()
            tmp.from_mesh(obj.data)
            tmp.transform(obj.matrix_world)
            pts.append(np.array([v.co[:] for v in tmp.verts], dtype=np.float64))
            v_map = {v.index: bm.verts.new(v.co) for v in tmp.verts}
            for f in tmp.faces:
                try:
                    bm.faces.new([v_map[v.index] for v in f.verts])
                except ValueError:
                    pass
            tmp.free()
        bm.normal_update()
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()

    cloud = np.vstack(pts) if pts else np.zeros((0, 3), dtype=np.float64)
    return bvh, cloud


def _make_world_pt(ax_idx: int, u_idx: int, v_idx: int, t: float, cu: float, cv: float) -> Vector:
    """Assemble 3D world Vector from longitudinal coordinate ``t`` and cross-section ``(cu, cv)``."""
    coords = [0.0, 0.0, 0.0]
    coords[ax_idx] = float(t)
    coords[u_idx] = float(cu)
    coords[v_idx] = float(cv)
    return Vector(coords)


def detect_knee_fraction(
    leg_objects: list,
    char_z_range: tuple[float, float] | None = None,
) -> float:
    """Detect the real knee Z constriction above the calf peak along ``leg_objects``."""
    _, cloud = _build_bvh_and_verts(leg_objects)
    if cloud.shape[0] < 16:
        return 0.28

    z_min = float(np.min(cloud[:, 2]))
    z_max = float(np.max(cloud[:, 2]))
    span = max(z_max - z_min, 1e-4)

    n_slices = 28
    z_grid = np.linspace(z_min + 0.05 * span, z_max - 0.05 * span, n_slices)
    radii = np.zeros(n_slices, dtype=np.float64)
    slab = max(0.015, 0.045 * span)

    for idx, z in enumerate(z_grid):
        m = np.abs(cloud[:, 2] - z) <= slab
        if np.sum(m) < 4:
            radii[idx] = radii[idx - 1] if idx > 0 else 0.03
            continue
        sub = cloud[m, :2]
        c = np.mean(sub, axis=0)
        radii[idx] = float(np.mean(np.linalg.norm(sub - c, axis=1)))

    # Smooth radius profile slightly
    r_smooth = radii.copy()
    for i in range(1, n_slices - 1):
        r_smooth[i] = 0.25 * radii[i - 1] + 0.50 * radii[i] + 0.25 * radii[i + 1]

    fracs = (z_grid - z_min) / span
    calf_band = (fracs >= 0.08) & (fracs <= 0.26)
    if np.any(calf_band):
        calf_indices = np.flatnonzero(calf_band)
        calf_idx = int(calf_indices[np.argmax(r_smooth[calf_indices])])
        calf_frac = float(fracs[calf_idx])
    else:
        calf_frac = 0.14

    knee_band = (fracs >= calf_frac + 0.03) & (fracs <= 0.42)
    if np.any(knee_band):
        knee_indices = np.flatnonzero(knee_band)
        knee_idx = int(knee_indices[np.argmin(r_smooth[knee_indices])])
        knee_f = float(fracs[knee_idx])
    else:
        knee_f = 0.28

    return float(max(0.20, min(0.42, knee_f)))


def _face_uv_area2(uv_pts: list[tuple[float, float]]) -> float:
    """Compute signed 2x area of a 2D UV polygon loop."""
    n = len(uv_pts)
    return sum(
        uv_pts[i][0] * uv_pts[(i + 1) % n][1] - uv_pts[(i + 1) % n][0] * uv_pts[i][1]
        for i in range(n)
    )


def _emit_3to1_quads(
    bm: bmesh.types.BMesh,
    uv_layer,
    dense_verts: tuple,
    coarse_verts: tuple,
    p_co: Vector,
    q_co: Vector,
    dense_uvs: tuple[tuple[float, float], ...],
    coarse_uvs: tuple[tuple[float, float], tuple[float, float]],
    mid_uvs: tuple[tuple[float, float], tuple[float, float]],
    dense_on_left: bool = True,
) -> list[bmesh.types.BMFace]:
    """Emit 4 pure quads converting 3 edge spans on one side to 1 edge span on the other.

    When ``dense_on_left`` is True: ``dense_verts=(L0,L1,L2,L3)`` is on column ``k`` and
    ``coarse_verts=(R0,R3)`` is on column ``k+1``.
    When ``dense_on_left`` is False: ``coarse_verts=(R0,R3)`` is on column ``k`` and
    ``dense_verts=(L0,L1,L2,L3)`` is on column ``k+1``.
    In both cases every face follows consistent CCW winding ``(col_k_lo -> col_kn_lo -> col_kn_hi -> col_k_hi)``
    with positive UV signed area and zero T-junctions.
    """
    p_v = bm.verts.new(p_co)
    q_v = bm.verts.new(q_co)
    l0, l1, l2, l3 = dense_verts
    r0, r3 = coarse_verts
    ul0, ul1, ul2, ul3 = dense_uvs
    ur0, ur3 = coarse_uvs
    up_uv, uq_uv = mid_uvs

    if dense_on_left:
        quad_specs = [
            ((l0, r0, p_v, l1), (ul0, ur0, up_uv, ul1)),
            ((l1, p_v, q_v, l2), (ul1, up_uv, uq_uv, ul2)),
            ((l2, q_v, r3, l3), (ul2, uq_uv, ur3, ul3)),
            ((p_v, r0, r3, q_v), (up_uv, ur0, ur3, uq_uv)),
        ]
    else:
        quad_specs = [
            ((r0, l0, l1, p_v), (ur0, ul0, ul1, up_uv)),
            ((p_v, l1, l2, q_v), (up_uv, ul1, ul2, uq_uv)),
            ((q_v, l2, l3, r3), (uq_uv, ul2, ul3, ur3)),
            ((r0, p_v, q_v, r3), (ur0, up_uv, uq_uv, ur3)),
        ]

    created: list[bmesh.types.BMFace] = []
    for verts_q, uvs_q in quad_specs:
        f = bm.faces.new(verts_q)
        uv_by_v = {v: uv for v, uv in zip(verts_q, uvs_q)}
        for lp in f.loops:
            lp[uv_layer].uv = uv_by_v[lp.vert]
        created.append(f)
    return created


def _assign_diamond_col_tiers(
    n_rad: int,
    k_ext: int,
    allow_5_3_1: bool = True,
) -> tuple[list[int], str]:
    """Assign tier counts {2, 4, 6} per column keeping seam k=0 strictly on tier=2 compression side."""
    tiers = [2] * n_rad
    k_c = int(k_ext) % n_rad
    # Shortest circular distance from k_c to seam k=0 (k=0 and k=n_rad-1 neighbor the seam strip)
    dist_seam = min(k_c, n_rad - k_c)
    if k_c == 0 or dist_seam < 2 or n_rad < 10:
        return tiers, "NONE"

    # Try 2-stage nested 5->3->1 (tiers 2->4->6) if requested and both sides keep >=2 comp1 vertices around k=0
    ext_half = 2 if n_rad >= 18 else 1
    if allow_5_3_1 and n_rad >= 16 and dist_seam >= ext_half + 3:
        # Ensure columns 0 and n_rad-1 stay tier 2 so seam strip (n_rad-1 -> 0) and strip 0 are 2->2
        max_spread = min(dist_seam - 2, ext_half + 2)
        if max_spread >= ext_half + 2:
            for dk in range(-ext_half, ext_half + 1):
                tiers[(k_c + dk) % n_rad] = 6
            for dk in range(-(max_spread), -ext_half):
                tiers[(k_c + dk) % n_rad] = 4
            for dk in range(ext_half + 1, max_spread + 1):
                tiers[(k_c + dk) % n_rad] = 4
            valid = tiers[0] == 2 and tiers[n_rad - 1] == 2 and all(
                abs(tiers[k] - tiers[(k + 1) % n_rad]) in (0, 2) for k in range(n_rad)
            )
            if valid:
                return tiers, "DIAMOND_5_3_1"

    # 1-stage 3->1 diamond (tiers 2->4), usable singly or doubled as DIAMOND_6_2
    tiers = [2] * n_rad
    max_half = (dist_seam - 2) if dist_seam >= 4 else max(1, dist_seam - 1)
    half_4 = max(1, min(max_half, max(2, n_rad // 5)))
    for dk in range(-half_4, half_4 + 1):
        tiers[(k_c + dk) % n_rad] = 4
    tiers[0] = 2
    if k_c == 1:
        tiers[1] = 2
    if k_c == n_rad - 1:
        tiers[n_rad - 1] = 2
    if any(t == 4 for t in tiers) and all(abs(tiers[k] - tiers[(k + 1) % n_rad]) in (0, 2) for k in range(n_rad)):
        return tiers, "DIAMOND_3_1"
    return [2] * n_rad, "NONE"


def build_structured_limb_tube(
    source_objects: list,
    name: str,
    axis: str = "Z",
    joint_fractions: tuple[float, ...] = (0.28,),
    radial_segments: int = 20,
    base_rings: int = 14,
    joint_ring_band: int = 5,
    seam_dir: str = "+Y",
    collection=None,
    extend_bot: float = 0.0,
    extend_top: float = 0.0,
    joint_style: str = "DIAMOND_FAN",
    joint_ext_dirs: tuple[str | None, ...] | None = None,
    cap_end_lip: str | None = None,
    joint_band_halves: tuple[float | None, ...] | None = None,
) -> tuple[object | None, dict]:
    """Build a 100%-quad tube with strictly horizontal rings, sparsity contrast, and optional 3-to-1 diamond joints."""
    ax_key = str(axis).upper()
    if ax_key not in _AXIS_MAP:
        raise ValueError(f"Unsupported axis '{axis}'; expected X, Y, or Z.")
    ax_i, u_i, v_i = _AXIS_MAP[ax_key]

    bvh, cloud = _build_bvh_and_verts(source_objects)
    if bvh is None or cloud.shape[0] < 8:
        return None, make_report(
            "lida_retopo_bake.structured_tube.v4",
            status="warning",
            warnings=[f"Insufficient geometry for structured tube '{name}'."],
            object_name=name,
            fallback_needed=True,
        )

    t_vals_src = cloud[:, ax_i]
    t_min = float(np.min(t_vals_src))
    t_max = float(np.max(t_vals_src))
    span = max(t_max - t_min, 1e-4)

    n_rad = max(8, int(radial_segments))
    n_base = max(6, int(base_rings))
    n_band = max(3, int(joint_ring_band))

    s_vec = _SEAM_DIR_MAP.get(str(seam_dir).upper(), Vector((0.0, 1.0, 0.0)))
    seam_ang = math.atan2(s_vec[v_i], s_vec[u_i])
    thetas = [seam_ang + (2.0 * math.pi * k) / n_rad for k in range(n_rad)]

    u_span = float(np.max(cloud[:, u_i]) - np.min(cloud[:, u_i]))
    v_span = float(np.max(cloud[:, v_i]) - np.min(cloud[:, v_i]))
    max_r_probe = max(0.85 * max(u_span, v_span), 0.06)

    def _cast_ring_ray(center_pt: Vector, cu_val: float, cv_val: float, th: float) -> float | None:
        d_uv = _make_world_pt(ax_i, u_i, v_i, 0.0, math.cos(th), math.sin(th)).normalized()
        h_loc, h_nrm, _, _ = bvh.ray_cast(center_pt + d_uv * max_r_probe, -d_uv, max_r_probe * 0.98)
        if h_loc is None:
            return None
        r_signed = (h_loc[u_i] - cu_val) * d_uv[u_i] + (h_loc[v_i] - cv_val) * d_uv[v_i]
        if r_signed < 0.002 or r_signed > max_r_probe:
            return None
        if h_nrm is not None and h_nrm.dot(d_uv) < -0.15:
            return None
        return float(r_signed)

    def _has_full_ring(t_probe: float) -> bool:
        m_p = np.abs(t_vals_src - t_probe) <= max(0.025 * span, 0.005)
        if np.sum(m_p) < 6:
            return False
        cu_p = float(np.median(cloud[m_p, u_i]))
        cv_p = float(np.median(cloud[m_p, v_i]))
        c_p = _make_world_pt(ax_i, u_i, v_i, t_probe, cu_p, cv_p)
        hit_mask: list[bool] = []
        hit_rs: list[float] = []
        n_pr = max(n_rad, 20)
        probe_thetas = [seam_ang + (2.0 * math.pi * k) / n_pr for k in range(n_pr)]
        for th in probe_thetas:
            rv = _cast_ring_ray(c_p, cu_p, cv_p, th)
            if rv is not None:
                hit_mask.append(True)
                hit_rs.append(rv)
            else:
                hit_mask.append(False)
        n_pr = len(probe_thetas)
        if len(hit_rs) < max(7, int(math.ceil(0.80 * n_pr))):
            return False
        med_hr = float(np.median(hit_rs))
        if max(hit_rs) > 2.3 * med_hr:
            return False
        dbl = hit_mask + hit_mask
        cur_miss = 0
        max_miss = 0
        for hm in dbl:
            cur_miss = 0 if hm else (cur_miss + 1)
            max_miss = max(max_miss, cur_miss)
        if max_miss > max(1, n_pr // 5):
            return False
        return True

    margin_bot = min(0.002 * span, 0.0012)
    for pf in (0.004, 0.010, 0.018, 0.028, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.24, 0.28):
        if _has_full_ring(t_min + pf * span):
            margin_bot = max(margin_bot, pf * span)
            break

    margin_top = min(0.002 * span, 0.0012)
    for pf in (0.996, 0.988, 0.976, 0.96, 0.94, 0.91, 0.88, 0.85, 0.82, 0.78, 0.74, 0.70, 0.65, 0.60, 0.55):
        if _has_full_ring(t_min + pf * span):
            margin_top = max(margin_top, (1.0 - pf) * span)
            break

    t_start = t_min + margin_bot
    t_end = max(t_start + 0.01, t_max - margin_top)

    # Proper joint band width (prevent short-span collapse like neck 3.4mm while keeping clear contrast)
    if span < 0.12:
        band_half = min(0.020, max(0.0085, 0.25 * span))
    else:
        band_half = min(0.028, 0.095 * span)

    use_diamond_style = str(joint_style).upper() == "DIAMOND_FAN" and n_rad >= 12
    use_patella_style = str(joint_style).upper() == "PATELLA_LOOP" and n_rad >= 12 and len(joint_fractions) == 1
    ext_dirs_list = list(joint_ext_dirs) if joint_ext_dirs is not None else [None] * len(joint_fractions)
    while len(ext_dirs_list) < len(joint_fractions):
        ext_dirs_list.append(None)
    band_halves_list = list(joint_band_halves) if joint_band_halves is not None else [None] * len(joint_fractions)
    while len(band_halves_list) < len(joint_fractions):
        band_halves_list.append(None)

    base_ts = np.linspace(t_start, t_end, n_base)
    all_ts: list[float] = [] if use_patella_style else list(base_ts.tolist())
    joint_targets: list[float] = []
    joint_band_halves_used: list[float] = []
    # Store diamond half-band specifications indexed after ring_ts deduplication
    diamond_specs_raw: list[dict] = []
    patella_spec: dict | None = None

    if use_patella_style:
        jf = float(joint_fractions[0])
        bh_raw = band_halves_list[0]
        bh_j = min(0.30 * span, max(0.012, float(bh_raw))) if bh_raw is not None else min(0.30 * span, max(0.014, 0.0625 * span))
        h_k = 0.5 * bh_j
        usable_span = max(t_end - t_start - 0.010, 0.020)
        if 4.0 * h_k > 0.65 * usable_span:
            h_k = max(0.004, 0.1625 * usable_span)
        tj = t_min + jf * span
        tj_c = max(t_start + 2.0 * h_k + 0.005, min(t_end - 2.0 * h_k - 0.005, tj))
        joint_targets.append(float(tj_c))
        joint_band_halves_used.append(float(2.0 * h_k))

        band_ts = [tj_c - 2.0 * h_k, tj_c - h_k, tj_c, tj_c + h_k, tj_c + 2.0 * h_k]
        t_b0, t_b4 = band_ts[0], band_ts[-1]
        span_lo = max(t_b0 - t_start, 0.0)
        span_hi = max(t_end - t_b4, 0.0)
        n_lo = max(1, int(round(span_lo / (1.22 * h_k))))
        n_hi = max(1, int(round(span_hi / (1.32 * h_k))))
        lo_ts = [float(t_b0 - span_lo * ((i / n_lo) ** 1.12)) for i in range(n_lo, 0, -1)]
        hi_ts = [float(t_b4 + span_hi * ((i / n_hi) ** 1.12)) for i in range(1, n_hi + 1)]
        all_ts = lo_ts + band_ts + hi_ts

        ext_d_str = ext_dirs_list[0] or "-Y"
        e_vec = _SEAM_DIR_MAP.get(str(ext_d_str).upper(), Vector((0.0, -1.0, 0.0)))
        e_ang = math.atan2(e_vec[v_i], e_vec[u_i])
        k_ext = min(range(n_rad), key=lambda k: abs(math.atan2(math.sin(thetas[k] - e_ang), math.cos(thetas[k] - e_ang))))
        half_w = 3 if n_rad >= 16 else 2
        if k_ext - half_w > 0 and k_ext + half_w < n_rad:
            patella_spec = {
                "r_lo": int(n_lo + 1),
                "r_mid": int(n_lo + 2),
                "r_hi": int(n_lo + 3),
                "t_mid": float(tj_c),
                "k_ext": int(k_ext),
                "half_w": int(half_w),
                "ext_dir": str(ext_d_str),
            }
    else:
        for j_idx, jf in enumerate(joint_fractions):
            bh_raw = band_halves_list[j_idx]
            bh_j = min(0.38 * span, max(0.0085, float(bh_raw))) if bh_raw is not None else band_half
            tj = t_min + float(jf) * span
            b_lo = max(t_start, tj - bh_j)
            b_hi = min(t_end, tj + bh_j)
            if b_hi - b_lo < max(0.016, 0.0035 * max(n_band - 1, 1)):
                if b_lo <= t_start + 1e-6:
                    b_hi = min(t_end, t_start + max(0.020, 1.4 * bh_j))
                elif b_hi >= t_end - 1e-6:
                    b_lo = max(t_start, t_end - max(0.020, 1.4 * bh_j))
            tj_c = 0.5 * (b_lo + b_hi)
            joint_targets.append(tj_c)
            joint_band_halves_used.append(0.5 * (b_hi - b_lo))

            ext_d_str = ext_dirs_list[j_idx]
            col_tiers = [2] * n_rad
            dia_kind = "NONE"
            k_ext = -1
            if use_diamond_style and ext_d_str is not None:
                e_vec = _SEAM_DIR_MAP.get(str(ext_d_str).upper())
                if e_vec is not None:
                    e_ang = math.atan2(e_vec[v_i], e_vec[u_i])
                    k_ext = min(range(n_rad), key=lambda k: abs(math.atan2(math.sin(thetas[k] - e_ang), math.cos(thetas[k] - e_ang))))
                    col_tiers, dia_kind = _assign_diamond_col_tiers(n_rad, k_ext, allow_5_3_1=False)

            if dia_kind != "NONE":
                # Two consecutive 3-to-1 half-bands [b_lo, tj_c] + [tj_c, b_hi] sharing a full center crease ring (DIAMOND_6_2)
                half_span = max(0.006, 0.5 * (b_hi - b_lo))
                sup_lo = max(t_start, b_lo - 0.50 * half_span)
                sup_hi = min(t_end, b_hi + 0.50 * half_span)
                all_ts = [t for t in all_ts if not (sup_lo - 0.002 <= t <= sup_hi + 0.002)]
                for t_add in (sup_lo, b_lo, tj_c, b_hi, sup_hi):
                    all_ts.append(float(t_add))
                for h_idx, (h_lo, h_hi) in enumerate(((b_lo, tj_c), (tj_c, b_hi))):
                    diamond_specs_raw.append({
                        "t_lo": float(h_lo),
                        "t_hi": float(h_hi),
                        "t_center": float(tj_c),
                        "k_ext": int(k_ext),
                        "kind": "DIAMOND_6_2",
                        "joint_idx": int(j_idx),
                        "half_idx": int(h_idx),
                        "col_tiers": col_tiers,
                        "ext_dir": ext_d_str,
                    })
            else:
                # High-contrast continuous horizontal multi-ring joint band across entire circumference
                step_b = (b_hi - b_lo) / max(n_band - 1, 1)
                pad_b = max(0.004, 0.65 * step_b)
                sup_lo = max(t_start, b_lo - pad_b)
                sup_hi = min(t_end, b_hi + pad_b)
                all_ts = [t for t in all_ts if not (sup_lo <= t <= sup_hi)]
                band_ts = np.linspace(b_lo, b_hi, n_band)
                all_ts.extend(band_ts.tolist())

    all_ts.sort()
    ring_ts: list[float] = []
    min_sep = min(0.0018, 0.002 * span)
    for t in all_ts:
        if not ring_ts or (t - ring_ts[-1]) > min_sep:
            ring_ts.append(float(t))
    if abs(ring_ts[-1] - t_end) > 0.002 * span:
        ring_ts[-1] = float(t_end)

    # Snap diamond endpoints to exact ring_ts indices
    diamond_by_r: dict[int, dict] = {}
    for dspec in diamond_specs_raw:
        r_lo = min(range(len(ring_ts)), key=lambda idx: abs(ring_ts[idx] - dspec["t_lo"]))
        r_hi = min(range(len(ring_ts)), key=lambda idx: abs(ring_ts[idx] - dspec["t_hi"]))
        if r_hi > r_lo:
            # If any accidental intermediate base ring slipped in between r_lo and r_hi, remove it cleanly
            if r_hi - r_lo > 1:
                del ring_ts[r_lo + 1 : r_hi]
                r_hi = r_lo + 1
            diamond_by_r[r_lo] = dict(dspec)

    # Re-index diamond_by_r in case deletions shifted later r_lo indices
    if diamond_specs_raw:
        diamond_by_r = {}
        for dspec in diamond_specs_raw:
            r_lo = min(range(len(ring_ts)), key=lambda idx: abs(ring_ts[idx] - dspec["t_lo"]))
            r_hi = min(range(len(ring_ts)), key=lambda idx: abs(ring_ts[idx] - dspec["t_hi"]))
            if r_hi == r_lo + 1:
                d_copy = dict(dspec)
                d_copy["r_lo"] = r_lo
                d_copy["r_hi"] = r_hi
                d_copy["t0"] = float(ring_ts[r_lo])
                d_copy["t3"] = float(ring_ts[r_hi])
                diamond_by_r[r_lo] = d_copy

    if patella_spec is not None and len(ring_ts) >= 3:
        r_mid_snap = min(range(len(ring_ts)), key=lambda idx: abs(ring_ts[idx] - patella_spec["t_mid"]))
        if 1 <= r_mid_snap <= len(ring_ts) - 2:
            patella_spec["r_mid"] = int(r_mid_snap)
            patella_spec["r_lo"] = int(r_mid_snap - 1)
            patella_spec["r_hi"] = int(r_mid_snap + 1)
        else:
            patella_spec = None

    # Smooth centerline helper along t
    slab = max(0.025 * span, span / max(n_base, 1))
    def _sample_center(t_val: float) -> tuple[float, float]:
        mask = np.abs(t_vals_src - t_val) <= slab
        if np.sum(mask) < 4:
            mask = np.abs(t_vals_src - t_val) <= slab * 2.5
        if np.any(mask):
            return float(np.mean(cloud[mask, u_i])), float(np.mean(cloud[mask, v_i]))
        return float(np.mean(cloud[:, u_i])), float(np.mean(cloud[:, v_i]))

    raw_centers = [_sample_center(tr) for tr in ring_ts]
    smooth_centers = list(raw_centers)
    for _ in range(3):
        nxt = list(smooth_centers)
        for idx in range(1, len(smooth_centers) - 1):
            nxt[idx] = (
                0.25 * smooth_centers[idx - 1][0] + 0.50 * smooth_centers[idx][0] + 0.25 * smooth_centers[idx + 1][0],
                0.25 * smooth_centers[idx - 1][1] + 0.50 * smooth_centers[idx][1] + 0.25 * smooth_centers[idx + 1][1],
            )
        smooth_centers = nxt

    def _sample_ring_radii(t_val: float, cu_v: float, cv_v: float) -> list[float | None]:
        cpt = _make_world_pt(ax_i, u_i, v_i, t_val, cu_v, cv_v)
        return [_cast_ring_ray(cpt, cu_v, cv_v, th) for th in thetas]

    raw_rings: list[tuple[float, float, float, list[float | None]]] = [
        (tr, cu, cv, _sample_ring_radii(tr, cu, cv))
        for tr, (cu, cv) in zip(ring_ts, smooth_centers)
    ]

    fallback_r = 0.25 * max(u_span, v_span, 0.02)
    ring_meds: list[float] = [
        float(np.median([r for r in rr[3] if r is not None])) if any(r is not None for r in rr[3]) else fallback_r
        for rr in raw_rings
    ]

    def _clean_radii(radii_opt: list[float | None], ref_med: float, cur_med: float) -> list[float]:
        filled: list[float] = []
        for k in range(n_rad):
            if radii_opt[k] is not None:
                filled.append(float(radii_opt[k]))
            else:
                prev_r = next((radii_opt[(k - d) % n_rad] for d in range(1, n_rad) if radii_opt[(k - d) % n_rad] is not None), cur_med)
                next_r = next((radii_opt[(k + d) % n_rad] for d in range(1, n_rad) if radii_opt[(k + d) % n_rad] is not None), cur_med)
                filled.append(0.5 * (float(prev_r) + float(next_r)))
        # Allow sleeve+cuff stepped radius jumps cleanly without collapsing the cuff
        filled = [max(0.45 * ref_med, min(1.85 * ref_med, rv)) for rv in filled]
        return [
            0.15 * filled[(k - 1) % n_rad] + 0.70 * filled[k] + 0.15 * filled[(k + 1) % n_rad]
            for k in range(n_rad)
        ]

    ring_radii: list[list[float]] = []
    for r_idx, (_, _, _, radii) in enumerate(raw_rings):
        nbr_lo = max(0, r_idx - 1)
        nbr_hi = min(len(ring_meds), r_idx + 2)
        ref_med = float(np.median(ring_meds[nbr_lo:nbr_hi]))
        ring_radii.append(_clean_radii(radii, ref_med=ref_med, cur_med=ring_meds[r_idx]))

    joint_ring_set = {
        r_idx
        for r_idx, tr in enumerate(ring_ts)
        if any(abs(tr - tj) <= jbh * 1.15 for tj, jbh in zip(joint_targets, joint_band_halves_used))
    }
    diamond_touch = joint_ring_set | set(diamond_by_r.keys()) | {r + 1 for r in diamond_by_r.keys()}

    # Circumferential asymmetric fairing on joint rings: lift inward pockets without flattening peaks
    for _ in range(2):
        for r_idx in diamond_touch:
            if not (0 <= r_idx < len(ring_radii)):
                continue
            cur_row = ring_radii[r_idx]
            new_row = list(cur_row)
            for k in range(n_rad):
                rp = cur_row[(k - 1) % n_rad]
                rc = cur_row[k]
                rn = cur_row[(k + 1) % n_rad]
                r_avg = 0.5 * (rp + rn)
                if rc < r_avg:
                    new_row[k] = 0.45 * rc + 0.55 * r_avg
                else:
                    new_row[k] = 0.10 * rp + 0.80 * rc + 0.10 * rn
            ring_radii[r_idx] = new_row

    # Longitudinal smoothing: standard outside joint bands, chord-lift fairing inside joint bands
    for _ in range(2):
        prev_radii = [list(rr) for rr in ring_radii]
        for r_idx in range(1, len(ring_radii) - 1):
            if r_idx in diamond_touch:
                dt_tot = max(ring_ts[r_idx + 1] - ring_ts[r_idx - 1], 1e-6)
                alpha = (ring_ts[r_idx] - ring_ts[r_idx - 1]) / dt_tot
                for k in range(n_rad):
                    r_lin = (1.0 - alpha) * prev_radii[r_idx - 1][k] + alpha * prev_radii[r_idx + 1][k]
                    rc = prev_radii[r_idx][k]
                    if rc < r_lin:
                        ring_radii[r_idx][k] = 0.50 * rc + 0.50 * r_lin
                    else:
                        ring_radii[r_idx][k] = 0.85 * rc + 0.15 * r_lin
            else:
                ring_radii[r_idx] = [
                    0.15 * prev_radii[r_idx - 1][k] + 0.70 * prev_radii[r_idx][k] + 0.15 * prev_radii[r_idx + 1][k]
                    for k in range(n_rad)
                ]

    # Extensions & cuff end lip (inserted after computing base rings so diamond indices shift deterministically)
    def _extended_ring_radii(t_new: float, ref_r: list[float], scale: float, cu_e: float, cv_e: float) -> list[float]:
        c_e = _make_world_pt(ax_i, u_i, v_i, t_new, cu_e, cv_e)
        out_r: list[float] = []
        for k, th in enumerate(thetas):
            base_r = scale * ref_r[k]
            hit_r = _cast_ring_ray(c_e, cu_e, cv_e, th)
            if hit_r is not None and 0.65 * base_r <= hit_r <= 1.10 * base_r:
                out_r.append(0.60 * base_r + 0.40 * hit_r)
            else:
                out_r.append(base_r)
        return out_r

    ext_bot = max(0.0, float(extend_bot))
    ext_top = max(0.0, float(extend_top))
    shift_r = 0
    if ext_bot > 0.020:
        base_bot_t, base_bot_c, base_bot_r = ring_ts[0], smooth_centers[0], list(ring_radii[0])
        for frac, sc in ((0.5, 0.97), (1.0, 0.92)):
            t_new = base_bot_t - frac * ext_bot
            ring_ts.insert(0, t_new)
            smooth_centers.insert(0, base_bot_c)
            ring_radii.insert(0, _extended_ring_radii(t_new, base_bot_r, sc, base_bot_c[0], base_bot_c[1]))
            shift_r += 1
    elif ext_bot > 1e-5:
        ring_ts.insert(0, ring_ts[0] - ext_bot)
        smooth_centers.insert(0, smooth_centers[0])
        ring_radii.insert(0, [0.96 * r for r in ring_radii[0]])
        shift_r += 1
    if cap_end_lip == "bot":
        ring_ts.insert(0, ring_ts[0] + 0.002)
        smooth_centers.insert(0, smooth_centers[0])
        ring_radii.insert(0, [0.68 * r for r in ring_radii[0]])
        shift_r += 1

    if shift_r > 0:
        if diamond_by_r:
            shifted_db: dict[int, dict] = {}
            for old_r, dspec in diamond_by_r.items():
                nc = dict(dspec)
                nc["r_lo"] = old_r + shift_r
                nc["r_hi"] = old_r + 1 + shift_r
                shifted_db[nc["r_lo"]] = nc
            diamond_by_r = shifted_db
        if patella_spec is not None:
            patella_spec["r_lo"] += shift_r
            patella_spec["r_mid"] += shift_r
            patella_spec["r_hi"] += shift_r

    if ext_top > 0.020:
        base_top_t, base_top_c, base_top_r = ring_ts[-1], smooth_centers[-1], list(ring_radii[-1])
        for frac, sc in ((0.5, 0.97), (1.0, 0.92)):
            t_new = base_top_t + frac * ext_top
            ring_ts.append(t_new)
            smooth_centers.append(base_top_c)
            ring_radii.append(_extended_ring_radii(t_new, base_top_r, sc, base_top_c[0], base_top_c[1]))
    elif ext_top > 1e-5:
        ring_ts.append(ring_ts[-1] + ext_top)
        smooth_centers.append(smooth_centers[-1])
        ring_radii.append(list(ring_radii[-1]))
    if cap_end_lip == "top":
        ring_ts.append(ring_ts[-1] - 0.002)
        smooth_centers.append(smooth_centers[-1])
        ring_radii.append([0.68 * r for r in ring_radii[-1]])

    rings_pts: list[list[Vector]] = []
    for r_idx, t_r in enumerate(ring_ts):
        cu, cv = smooth_centers[r_idx]
        sr = ring_radii[r_idx]
        rings_pts.append(
            [
                _make_world_pt(ax_i, u_i, v_i, t_r, cu + sr[k] * math.cos(th), cv + sr[k] * math.sin(th))
                for k, th in enumerate(thetas)
            ]
        )

    bm = bmesh.new()
    bm_rings: list[list[bmesh.types.BMVert]] = [[bm.verts.new(p) for p in ring] for ring in rings_pts]
    n_rings = len(bm_rings)
    uv_layer = bm.loops.layers.uv.new(UV_LAYER_NAME)

    # Precompute rectilinear UV coordinates (0.04 margin leaves clean headroom for sleeve stitching)
    arc_cum = [0.0]
    for r in range(n_rings - 1):
        step_ds = [(bm_rings[r + 1][k].co - bm_rings[r][k].co).length for k in range(n_rad)]
        arc_cum.append(arc_cum[-1] + max(float(np.median(step_ds)), 1e-4))
    total_arc = max(arc_cum[-1], 1e-6)
    v_coords = [0.04 + 0.92 * (a / total_arc) for a in arc_cum]

    u_cum = [0.0]
    for k in range(n_rad):
        step_du = [(bm_rings[r][(k + 1) % n_rad].co - bm_rings[r][k].co).length for r in range(n_rings)]
        u_cum.append(u_cum[-1] + max(float(np.median(step_du)), 1e-4))
    total_u = max(u_cum[-1], 1e-6)
    u_coords = [0.02 + 0.96 * (val / total_u) for val in u_cum]

    # Sample horizontal point on BVH keeping exact horizontal t_tier coordinate
    def _build_tier_pt(r_lo: int, r_hi: int, tier_frac: float, th_val: float, r_interp: float, cu_v: float, cv_v: float) -> Vector:
        t_tier = (1.0 - tier_frac) * ring_ts[r_lo] + tier_frac * ring_ts[r_hi]
        cpt = _make_world_pt(ax_i, u_i, v_i, t_tier, cu_v, cv_v)
        rv = _cast_ring_ray(cpt, cu_v, cv_v, th_val)
        if rv is None or rv < 0.50 * r_interp or rv > 1.50 * r_interp:
            rv = r_interp
        elif rv < r_interp:
            # Suppress re-snapping into source mesh concave pockets
            rv = 0.75 * r_interp + 0.25 * rv
        else:
            rv = 0.45 * r_interp + 0.55 * rv
        return _make_world_pt(ax_i, u_i, v_i, t_tier, cu_v + rv * math.cos(th_val), cv_v + rv * math.sin(th_val))

    def _emit_patella_patch() -> list[bmesh.types.BMFace]:
        if patella_spec is None:
            return []
        r_lo_p = patella_spec["r_lo"]
        r_mid_p = patella_spec["r_mid"]
        r_hi_p = patella_spec["r_hi"]
        k_ext_p = patella_spec["k_ext"]
        hw_p = patella_spec["half_w"]
        k0 = k_ext_p - hw_p
        k1 = k_ext_p + hw_p
        w_cols = k1 - k0

        t_lo_p = ring_ts[r_lo_p]
        t_mid_p = ring_ts[r_mid_p]
        t_hi_p = ring_ts[r_hi_p]
        step_th = (2.0 * math.pi) / n_rad
        th_c = thetas[k_ext_p]
        dth_half = hw_p * step_th

        def _sample_patella_rv(th_val: float, t_val: float) -> tuple[float, float, float, float, float]:
            if t_val <= t_mid_p:
                r0_b, r1_b = r_lo_p, r_mid_p
            else:
                r0_b, r1_b = r_mid_p, r_hi_p
            alpha_t = max(0.0, min(1.0, (t_val - ring_ts[r0_b]) / max(ring_ts[r1_b] - ring_ts[r0_b], 1e-8)))
            cu_t = (1.0 - alpha_t) * smooth_centers[r0_b][0] + alpha_t * smooth_centers[r1_b][0]
            cv_t = (1.0 - alpha_t) * smooth_centers[r0_b][1] + alpha_t * smooth_centers[r1_b][1]

            rel = math.atan2(math.sin(th_val - th_c), math.cos(th_val - th_c)) + hw_p * step_th
            f_k = max(0.0, min(float(w_cols), rel / step_th))
            j_a = min(w_cols - 1, int(math.floor(f_k)))
            alpha_k = f_k - j_a
            k_a = k0 + j_a
            k_b = k_a + 1
            r_lo_k = (1.0 - alpha_k) * ring_radii[r0_b][k_a] + alpha_k * ring_radii[r0_b][k_b]
            r_hi_k = (1.0 - alpha_k) * ring_radii[r1_b][k_a] + alpha_k * ring_radii[r1_b][k_b]
            r_interp = (1.0 - alpha_t) * r_lo_k + alpha_t * r_hi_k

            cpt = _make_world_pt(ax_i, u_i, v_i, t_val, cu_t, cv_t)
            rv = _cast_ring_ray(cpt, cu_t, cv_t, th_val)
            if rv is None or rv < 0.50 * r_interp or rv > 1.50 * r_interp:
                rv = r_interp
            elif rv < r_interp:
                rv = 0.75 * r_interp + 0.25 * rv
            else:
                rv = 0.30 * r_interp + 0.70 * rv
            return (float(t_val), float(cu_t), float(cv_t), float(th_val), float(rv))

        def _smooth_row_rv(samples: list[tuple[float, float, float, float, float]]) -> list[Vector]:
            rvs = [s[4] for s in samples]
            pts_out: list[Vector] = []
            for j, (tv, cu_t, cv_t, thv, rv) in enumerate(samples):
                if 0 < j < len(samples) - 1:
                    rv_s = 0.20 * rvs[j - 1] + 0.60 * rvs[j] + 0.20 * rvs[j + 1]
                else:
                    rv_s = rv
                pts_out.append(_make_world_pt(ax_i, u_i, v_i, tv, cu_t + rv_s * math.cos(thv), cv_t + rv_s * math.sin(thv)))
            return pts_out

        b_bot = [bm_rings[r_lo_p][k0 + j] for j in range(w_cols + 1)]
        b_top = [bm_rings[r_hi_p][k0 + j] for j in range(w_cols + 1)]
        b_left = bm_rings[r_mid_p][k0]
        b_right = bm_rings[r_mid_p][k1]

        u_a, u_b = u_coords[k0], u_coords[k1]
        u_c = 0.5 * (u_a + u_b)
        u_half = 0.5 * (u_b - u_a)
        v_a, v_m, v_b = v_coords[r_lo_p], v_coords[r_mid_p], v_coords[r_hi_p]

        u_l1_list: list[float] = []
        u_m_list: list[float] = []
        v_l1_bot_list: list[float] = []
        v_l1_top_list: list[float] = []
        bot_samples: list[tuple[float, float, float, float, float]] = []
        top_samples: list[tuple[float, float, float, float, float]] = []
        mid_samples: list[tuple[float, float, float, float, float]] = []

        for j in range(w_cols + 1):
            s_j = (j - hw_p) / float(hw_p)
            th_l1 = th_c + s_j * (0.77 * dth_half)
            th_m = th_c + s_j * (0.82 * dth_half)
            z_frac = 0.56 - 0.14 * (s_j * s_j)
            t_b_j = t_mid_p - z_frac * (t_mid_p - t_lo_p)
            t_t_j = t_mid_p + z_frac * (t_hi_p - t_mid_p)
            bot_samples.append(_sample_patella_rv(th_l1, t_b_j))
            top_samples.append(_sample_patella_rv(th_l1, t_t_j))
            mid_samples.append(_sample_patella_rv(th_m, t_mid_p))

            u_l1_list.append(u_c + s_j * (0.77 * u_half))
            u_m_list.append(u_c + s_j * (0.82 * u_half))
            v_l1_bot_list.append(v_m - z_frac * (v_m - v_a))
            v_l1_top_list.append(v_m + z_frac * (v_b - v_m))

        l1_bot = [bm.verts.new(p) for p in _smooth_row_rv(bot_samples)]
        l1_top = [bm.verts.new(p) for p in _smooth_row_rv(top_samples)]
        mid_pts = _smooth_row_rv(mid_samples)
        l1_left = bm.verts.new(mid_pts[0])
        l1_right = bm.verts.new(mid_pts[-1])
        c_mid: list[bmesh.types.BMVert] = []
        for j in range(1, w_cols):
            v_reused = bm_rings[r_mid_p][k0 + j]
            v_reused.co = mid_pts[j]
            c_mid.append(v_reused)

        m_row = [l1_left] + c_mid + [l1_right]
        uv_by_v: dict[bmesh.types.BMVert, tuple[float, float]] = {}
        for j in range(w_cols + 1):
            uv_by_v[b_bot[j]] = (u_coords[k0 + j], v_a)
            uv_by_v[b_top[j]] = (u_coords[k0 + j], v_b)
            uv_by_v[l1_bot[j]] = (u_l1_list[j], v_l1_bot_list[j])
            uv_by_v[l1_top[j]] = (u_l1_list[j], v_l1_top_list[j])
            uv_by_v[m_row[j]] = (u_m_list[j], v_m)
        uv_by_v[b_left] = (u_a, v_m)
        uv_by_v[b_right] = (u_b, v_m)

        patch_quads: list[tuple] = []
        for j in range(w_cols):
            patch_quads.append((b_bot[j], b_bot[j + 1], l1_bot[j + 1], l1_bot[j]))
            patch_quads.append((l1_top[j], l1_top[j + 1], b_top[j + 1], b_top[j]))
            patch_quads.append((l1_bot[j], l1_bot[j + 1], m_row[j + 1], m_row[j]))
            patch_quads.append((m_row[j], m_row[j + 1], l1_top[j + 1], l1_top[j]))
        patch_quads.append((b_bot[0], l1_bot[0], l1_left, b_left))
        patch_quads.append((b_left, l1_left, l1_top[0], b_top[0]))
        patch_quads.append((l1_bot[w_cols], b_bot[w_cols], b_right, l1_right))
        patch_quads.append((l1_right, b_right, b_top[w_cols], l1_top[w_cols]))

        created_p: list[bmesh.types.BMFace] = []
        for qv in patch_quads:
            fp = bm.faces.new(qv)
            for lp in fp.loops:
                lp[uv_layer].uv = uv_by_v[lp.vert]
            created_p.append(fp)

        diamond_report_list.append({
            "r_lo": int(r_lo_p),
            "r_hi": int(r_hi_p),
            "t_center": round(float(t_mid_p), 5),
            "kind": "PATELLA_LOOP",
            "has_center_crease": True,
            "ext_dir": patella_spec["ext_dir"],
        })
        return created_p

    row_faces_map: dict[int, list[bmesh.types.BMFace]] = {}
    diamond_report_list: list[dict] = []

    for r in range(n_rings - 1):
        row_faces: list[bmesh.types.BMFace] = []
        if r not in diamond_by_r:
            v0, v1 = v_coords[r], v_coords[r + 1]
            in_patella_rows = patella_spec is not None and r in (patella_spec["r_lo"], patella_spec["r_mid"])
            pk0 = (patella_spec["k_ext"] - patella_spec["half_w"]) if in_patella_rows else -1
            pk1 = (patella_spec["k_ext"] + patella_spec["half_w"]) if in_patella_rows else -1
            for k in range(n_rad):
                if in_patella_rows and pk0 <= k < pk1:
                    continue
                kn = (k + 1) % n_rad
                u0, u1 = u_coords[k], u_coords[k + 1]
                f = bm.faces.new((bm_rings[r][k], bm_rings[r][kn], bm_rings[r + 1][kn], bm_rings[r + 1][k]))
                uv_map_v = {
                    bm_rings[r][k]: (u0, v0),
                    bm_rings[r][kn]: (u1, v0),
                    bm_rings[r + 1][kn]: (u1, v1),
                    bm_rings[r + 1][k]: (u0, v1),
                }
                for lp in f.loops:
                    lp[uv_layer].uv = uv_map_v[lp.vert]
                row_faces.append(f)
            if patella_spec is not None and r == patella_spec["r_lo"]:
                row_faces.extend(_emit_patella_patch())
        else:
            dspec = diamond_by_r[r]
            col_tiers = dspec["col_tiers"]
            v0, v3 = v_coords[r], v_coords[r + 1]
            v1 = v0 + (1.0 / 3.0) * (v3 - v0)
            v2 = v0 + (2.0 / 3.0) * (v3 - v0)
            v1a = v1 + (1.0 / 3.0) * (v2 - v1)
            v1b = v1 + (2.0 / 3.0) * (v2 - v1)

            cu0, cv0 = smooth_centers[r]
            cu3, cv3 = smooth_centers[r + 1]
            cu1, cv1 = cu0 + (1.0 / 3.0) * (cu3 - cu0), cv0 + (1.0 / 3.0) * (cv3 - cv0)
            cu2, cv2 = cu0 + (2.0 / 3.0) * (cu3 - cu0), cv0 + (2.0 / 3.0) * (cv3 - cv0)
            cu1a, cv1a = cu1 + (1.0 / 3.0) * (cu2 - cu1), cv1 + (1.0 / 3.0) * (cv2 - cv1)
            cu1b, cv1b = cu1 + (2.0 / 3.0) * (cu2 - cu1), cv1 + (2.0 / 3.0) * (cv2 - cv1)

            # Create column intermediate vertices per col_tiers[k]
            col_v: dict[int, dict[str, bmesh.types.BMVert]] = {}
            for k in range(n_rad):
                d_entry = {"t0": bm_rings[r][k], "t3": bm_rings[r + 1][k]}
                if col_tiers[k] >= 4:
                    r_lo_k, r_hi_k = ring_radii[r][k], ring_radii[r + 1][k]
                    p1 = _build_tier_pt(r, r + 1, 1.0 / 3.0, thetas[k], (2.0 * r_lo_k + r_hi_k) / 3.0, cu1, cv1)
                    p2 = _build_tier_pt(r, r + 1, 2.0 / 3.0, thetas[k], (r_lo_k + 2.0 * r_hi_k) / 3.0, cu2, cv2)
                    d_entry["t1"] = bm.verts.new(p1)
                    d_entry["t2"] = bm.verts.new(p2)
                if col_tiers[k] == 6:
                    r1_k = (2.0 * ring_radii[r][k] + ring_radii[r + 1][k]) / 3.0
                    r2_k = (ring_radii[r][k] + 2.0 * ring_radii[r + 1][k]) / 3.0
                    p1a = _build_tier_pt(r, r + 1, 4.0 / 9.0, thetas[k], (2.0 * r1_k + r2_k) / 3.0, cu1a, cv1a)
                    p1b = _build_tier_pt(r, r + 1, 5.0 / 9.0, thetas[k], (r1_k + 2.0 * r2_k) / 3.0, cu1b, cv1b)
                    d_entry["t1a"] = bm.verts.new(p1a)
                    d_entry["t1b"] = bm.verts.new(p1b)
                col_v[k] = d_entry

            # Emit strips (k -> kn)
            for k in range(n_rad):
                kn = (k + 1) % n_rad
                t_a, t_b = col_tiers[k], col_tiers[kn]
                va, vb = col_v[k], col_v[kn]
                ua, ub = u_coords[k], u_coords[k + 1]
                th_a = thetas[k]
                # Continuous unwrap around angle wrap-around
                dth = math.atan2(math.sin(thetas[kn] - th_a), math.cos(thetas[kn] - th_a))

                def _emit_simple(v_l_lo, v_l_hi, v_r_lo, v_r_hi, uv_l_lo, uv_l_hi, uv_r_lo, uv_r_hi):
                    f_s = bm.faces.new((v_l_lo, v_r_lo, v_r_hi, v_l_hi))
                    m_uv = {v_l_lo: uv_l_lo, v_r_lo: uv_r_lo, v_r_hi: uv_r_hi, v_l_hi: uv_l_hi}
                    for lp in f_s.loops:
                        lp[uv_layer].uv = m_uv[lp.vert]
                    row_faces.append(f_s)

                def _blend_ruled_tier(p_surf: Vector, p_ruled: Vector, cu_t: float, cv_t: float, t_exact: float) -> Vector:
                    pb = 0.55 * p_ruled + 0.45 * p_surf
                    pb[ax_i] = t_exact
                    r_ruled = math.hypot(p_ruled[u_i] - cu_t, p_ruled[v_i] - cv_t)
                    r_pb = math.hypot(pb[u_i] - cu_t, pb[v_i] - cv_t)
                    if r_pb > 1e-6 and r_pb < r_ruled:
                        sc = r_ruled / r_pb
                        pb[u_i] = cu_t + (pb[u_i] - cu_t) * sc
                        pb[v_i] = cv_t + (pb[v_i] - cv_t) * sc
                    return pb

                if (t_a, t_b) == (2, 2):
                    _emit_simple(va["t0"], va["t3"], vb["t0"], vb["t3"], (ua, v0), (ua, v3), (ub, v0), (ub, v3))
                elif (t_a, t_b) == (4, 4):
                    _emit_simple(va["t0"], va["t1"], vb["t0"], vb["t1"], (ua, v0), (ua, v1), (ub, v0), (ub, v1))
                    _emit_simple(va["t1"], va["t2"], vb["t1"], vb["t2"], (ua, v1), (ua, v2), (ub, v1), (ub, v2))
                    _emit_simple(va["t2"], va["t3"], vb["t2"], vb["t3"], (ua, v2), (ua, v3), (ub, v2), (ub, v3))
                elif (t_a, t_b) == (6, 6):
                    _emit_simple(va["t0"], va["t1"], vb["t0"], vb["t1"], (ua, v0), (ua, v1), (ub, v0), (ub, v1))
                    _emit_simple(va["t1"], va["t1a"], vb["t1"], vb["t1a"], (ua, v1), (ua, v1a), (ub, v1), (ub, v1a))
                    _emit_simple(va["t1a"], va["t1b"], vb["t1a"], vb["t1b"], (ua, v1a), (ua, v1b), (ub, v1a), (ub, v1b))
                    _emit_simple(va["t1b"], va["t2"], vb["t1b"], vb["t2"], (ua, v1b), (ua, v2), (ub, v1b), (ub, v2))
                    _emit_simple(va["t2"], va["t3"], vb["t2"], vb["t3"], (ua, v2), (ua, v3), (ub, v2), (ub, v3))
                elif (t_a, t_b) in ((2, 4), (4, 2)):
                    dense_left = (t_a == 4)
                    w_b = 0.50
                    th_m = th_a + w_b * dth
                    um = (1.0 - w_b) * ua + w_b * ub
                    r_lo_m = (1.0 - w_b) * ring_radii[r][k] + w_b * ring_radii[r][kn]
                    r_hi_m = (1.0 - w_b) * ring_radii[r + 1][k] + w_b * ring_radii[r + 1][kn]
                    r_p_interp = (2.0 * r_lo_m + r_hi_m) / 3.0
                    r_q_interp = (r_lo_m + 2.0 * r_hi_m) / 3.0
                    p_surf = _build_tier_pt(r, r + 1, 1.0 / 3.0, th_m, r_p_interp, cu1, cv1)
                    q_surf = _build_tier_pt(r, r + 1, 2.0 / 3.0, th_m, r_q_interp, cu2, cv2)
                    dv = va if dense_left else vb
                    cv = vb if dense_left else va
                    ud = ua if dense_left else ub
                    uc = ub if dense_left else ua
                    c_13 = (2.0 * cv["t0"].co + cv["t3"].co) / 3.0
                    c_23 = (cv["t0"].co + 2.0 * cv["t3"].co) / 3.0
                    p_co = _blend_ruled_tier(p_surf, 0.5 * dv["t1"].co + 0.5 * c_13, cu1, cv1, p_surf[ax_i])
                    q_co = _blend_ruled_tier(q_surf, 0.5 * dv["t2"].co + 0.5 * c_23, cu2, cv2, q_surf[ax_i])
                    row_faces.extend(
                        _emit_3to1_quads(
                            bm,
                            uv_layer,
                            (dv["t0"], dv["t1"], dv["t2"], dv["t3"]),
                            (cv["t0"], cv["t3"]),
                            p_co,
                            q_co,
                            ((ud, v0), (ud, v1), (ud, v2), (ud, v3)),
                            ((uc, v0), (uc, v3)),
                            ((um, v1), (um, v2)),
                            dense_on_left=dense_left,
                        )
                    )
                elif (t_a, t_b) in ((4, 6), (6, 4)):
                    dense_left = (t_a == 6)
                    w_b = 0.50
                    th_m = th_a + w_b * dth
                    um = (1.0 - w_b) * ua + w_b * ub
                    r_lo_m = (1.0 - w_b) * ring_radii[r][k] + w_b * ring_radii[r][kn]
                    r_hi_m = (1.0 - w_b) * ring_radii[r + 1][k] + w_b * ring_radii[r + 1][kn]
                    r1_m = (2.0 * r_lo_m + r_hi_m) / 3.0
                    r2_m = (r_lo_m + 2.0 * r_hi_m) / 3.0
                    r_p_interp = (2.0 * r1_m + r2_m) / 3.0
                    r_q_interp = (r1_m + 2.0 * r2_m) / 3.0
                    p_surf = _build_tier_pt(r, r + 1, 4.0 / 9.0, th_m, r_p_interp, cu1a, cv1a)
                    q_surf = _build_tier_pt(r, r + 1, 5.0 / 9.0, th_m, r_q_interp, cu1b, cv1b)
                    dv = va if dense_left else vb
                    cv = vb if dense_left else va
                    ud = ua if dense_left else ub
                    uc = ub if dense_left else ua
                    c_13 = (2.0 * cv["t1"].co + cv["t2"].co) / 3.0
                    c_23 = (cv["t1"].co + 2.0 * cv["t2"].co) / 3.0
                    p_co = _blend_ruled_tier(p_surf, 0.5 * dv["t1a"].co + 0.5 * c_13, cu1a, cv1a, p_surf[ax_i])
                    q_co = _blend_ruled_tier(q_surf, 0.5 * dv["t1b"].co + 0.5 * c_23, cu1b, cv1b, q_surf[ax_i])
                    _emit_simple(va["t0"], va["t1"], vb["t0"], vb["t1"], (ua, v0), (ua, v1), (ub, v0), (ub, v1))
                    row_faces.extend(
                        _emit_3to1_quads(
                            bm,
                            uv_layer,
                            (dv["t1"], dv["t1a"], dv["t1b"], dv["t2"]),
                            (cv["t1"], cv["t2"]),
                            p_co,
                            q_co,
                            ((ud, v1), (ud, v1a), (ud, v1b), (ud, v2)),
                            ((uc, v1), (uc, v2)),
                            ((um, v1a), (um, v1b)),
                            dense_on_left=dense_left,
                        )
                    )
                    _emit_simple(va["t2"], va["t3"], vb["t2"], vb["t3"], (ua, v2), (ua, v3), (ub, v2), (ub, v3))

            if dspec.get("half_idx", 0) == 0:
                is_two_half = dspec["kind"] == "DIAMOND_6_2"
                diamond_report_list.append({
                    "r_lo": int(r),
                    "r_hi": int(r + 2) if is_two_half else int(r + 1),
                    "t_center": round(float(dspec.get("t_center", 0.5 * (ring_ts[r] + ring_ts[r + 1]))), 5),
                    "kind": dspec["kind"],
                    "has_center_crease": bool(is_two_half),
                    "ext_dir": dspec.get("ext_dir"),
                })

        row_faces_map[r] = row_faces

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Ensure outward radial orientation relative to tube centerline
    radial_dot = 0.0
    for r_idx, row in row_faces_map.items():
        c_row = sum((v.co for v in bm_rings[r_idx]), Vector((0.0, 0.0, 0.0))) / max(len(bm_rings[r_idx]), 1)
        for f in row:
            rv = f.calc_center_median() - c_row
            rv[ax_i] = 0.0
            radial_dot += f.normal.dot(rv)
    flipped_tube = False
    if radial_dot < 0.0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
        flipped_tube = True

    # Ensure strictly consistent winding across all faces & positive UV area
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    radial_dot2 = 0.0
    for r_idx, row in row_faces_map.items():
        c_row = sum((v.co for v in bm_rings[r_idx]), Vector((0.0, 0.0, 0.0))) / max(len(bm_rings[r_idx]), 1)
        for f in row:
            rv = f.calc_center_median() - c_row
            rv[ax_i] = 0.0
            radial_dot2 += f.normal.dot(rv)
    if radial_dot2 < 0.0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()

    for f in bm.faces:
        luv = [lp[uv_layer].uv[:] for lp in f.loops]
        if _face_uv_area2(luv) < 0.0:
            v_m = sum(p[1] for p in luv) / len(luv)
            for lp in f.loops:
                lp[uv_layer].uv = (lp[uv_layer].uv[0], 2.0 * v_m - lp[uv_layer].uv[1])

    # Mark clean single back/underneath seam along k=0 (safe because k=0 is strictly comp1)
    for r in range(n_rings - 1):
        v0, v1 = bm_rings[r][0], bm_rings[r + 1][0]
        for e in v0.link_edges:
            if v1 in e.verts:
                e.seam = True
                break

    dists: list[float] = []
    dots: list[float] = []
    for v in bm.verts:
        _, _, _, d = bvh.find_nearest(v.co)
        if d is not None:
            dists.append(float(d))
    for r_idx, row in row_faces_map.items():
        c_row = sum((v.co for v in bm_rings[r_idx]), Vector((0.0, 0.0, 0.0))) / max(len(bm_rings[r_idx]), 1)
        for f in row:
            fc = f.calc_center_median()
            _, sn, _, d_f = bvh.find_nearest(fc)
            if sn is not None and d_f is not None and d_f <= 0.010:
                rad = fc - c_row
                rad[ax_i] = 0.0
                if rad.dot(sn) > 0.0:
                    dots.append(float(f.normal.dot(sn)))

    err_stats = compute_projection_stats(np.asarray(dists, dtype=np.float64))
    mean_dot = float(np.mean(dots)) if dots else 1.0
    fallback_needed = bool(
        err_stats["p95"] > 0.020
        or err_stats["max"] > 0.045
        or err_stats["median"] > 0.008
        or mean_dot < 0.30
    )

    joint_ring_indices: list[list[int]] = [
        [r for r, tr in enumerate(ring_ts) if abs(tr - tj) <= jbh * 1.35]
        for tj, jbh in zip(joint_targets, joint_band_halves_used)
    ]

    # Measure sparsity contrast (shaft step vs joint band step)
    shaft_steps = [
        ring_ts[i + 1] - ring_ts[i]
        for i in range(n_rings - 1)
        if i not in diamond_by_r
        and not any(abs(ring_ts[i] - tj) <= jbh * 1.1 for tj, jbh in zip(joint_targets, joint_band_halves_used))
    ]
    joint_steps: list[float] = []
    for r_d, dspec in diamond_by_r.items():
        div = 5.0 if dspec["kind"] == "DIAMOND_5_3_1" else 3.0
        joint_steps.append((ring_ts[r_d + 1] - ring_ts[r_d]) / div)
    if patella_spec is not None:
        joint_steps.append(0.5 * (ring_ts[patella_spec["r_mid"]] - ring_ts[patella_spec["r_lo"]]))
    for i in range(n_rings - 1):
        if i not in diamond_by_r and any(
            abs(0.5 * (ring_ts[i] + ring_ts[i + 1]) - tj) <= jbh * 1.05
            for tj, jbh in zip(joint_targets, joint_band_halves_used)
        ):
            joint_steps.append(ring_ts[i + 1] - ring_ts[i])
    shaft_med = float(np.median(shaft_steps)) if shaft_steps else 0.0
    joint_med = float(np.median(joint_steps)) if joint_steps else 0.0

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    for src in source_objects:
        if src is not None and src.data.materials and src.data.materials[0] is not None:
            me.materials.append(src.data.materials[0])
            break

    for poly in me.polygons:
        poly.use_smooth = True
    me.update()

    obj = bpy.data.objects.new(name, me)
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(obj)

    vg_pre = obj.vertex_groups.new(name=VG_UV_PREUNWRAPPED)
    vg_pre.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    obj["lida_uv_preunwrapped"] = True
    obj["lida_joint_rings"] = json.dumps(
        {
            "axis": ax_key,
            "joint_style": str(joint_style).upper(),
            "x_mean": round(float(np.mean(cloud[:, 0])), 5),
            "joint_fractions": [float(jf) for jf in joint_fractions],
            "joint_targets": [round(t, 6) for t in joint_targets],
            "band_half": round(float(band_half), 6),
            "ring_ts": [round(t, 6) for t in ring_ts],
            "joint_ring_indices": joint_ring_indices,
            "diamond_joints": diamond_report_list,
            "radial_segments": n_rad,
            "shaft_step_median": round(shaft_med, 6),
            "joint_step_median": round(joint_med, 6),
        }
    )

    report = make_report(
        "lida_retopo_bake.structured_tube.v4",
        status="warning" if fallback_needed else "ok",
        warnings=(
            [f"Structured tube '{name}' surface error high (p95={err_stats['p95']:.4f}); fallback recommended."]
            if fallback_needed
            else []
        ),
        object_name=obj.name,
        axis=ax_key,
        joint_style=str(joint_style).upper(),
        verts=len(me.vertices),
        faces=len(me.polygons),
        quad_count=len(me.polygons),
        tri_count=0,
        ngon_count=0,
        rings=n_rings,
        radial_segments=n_rad,
        ring_tilt_deg_mean=0.0,
        ring_tilt_deg_max=0.0,
        joint_ring_indices=joint_ring_indices,
        diamond_joints=diamond_report_list,
        shaft_step_median=round(shaft_med, 6),
        joint_step_median=round(joint_med, 6),
        mean_normal_dot=round(mean_dot, 4),
        flipped_tube=flipped_tube,
        fallback_needed=fallback_needed,
        surface_error=err_stats,
    )
    return obj, report


def build_structured_torso_mesh(
    torso_objects: list,
    name: str = "Tmp_clothes_torso",
    collection=None,
    char_z_range: tuple[float, float] | None = None,
    armhole_z_range: tuple[float, float] | None = None,
    sleeve_objects: list | None = None,
) -> tuple[object | None, dict]:
    """Build a 100%-quad structured torso/coat mesh with hem lip, hip bend, DIAMOND_6_2 waist, and aligned armhole rows."""
    bvh, cloud = _build_bvh_and_verts(torso_objects)
    if bvh is None or cloud.shape[0] < 32:
        return None, make_report(
            "lida_retopo_bake.structured_torso.v4",
            status="warning",
            warnings=[f"Insufficient geometry for structured torso '{name}'."],
            object_name=name,
            fallback_needed=True,
        )

    z_min = float(np.min(cloud[:, 2]))
    z_max = float(np.max(cloud[:, 2]))
    span_z = max(z_max - z_min, 0.15)
    ch = max((char_z_range[1] - char_z_range[0]) if char_z_range else span_z, 0.4)
    z_char0 = char_z_range[0] if char_z_range else 0.0

    # Define anatomically meaningful Z stations from hem lip up to collar rim
    z_bot = z_min + 0.005
    z_top_cap = z_char0 + 0.790 * ch
    z_top = min(z_max + 0.025 * ch, z_char0 + 0.778 * ch)
    z_hem_lo = max(z_bot + 0.008, z_char0 + 0.376 * ch)
    z_hem_hi = z_char0 + 0.422 * ch
    z_hip_lo = z_char0 + 0.488 * ch
    z_hip_hi = z_char0 + 0.538 * ch
    z_waist_lo = z_char0 + 0.586 * ch
    z_waist_hi = z_char0 + 0.636 * ch
    z_waist_mid = 0.5 * (z_waist_lo + z_waist_hi)
    z_chest_start = z_char0 + 0.654 * ch

    # Measure robust sleeve-root top/bottom Z from inner 35% X band of sleeves when provided
    slv_top_vals: list[float] = []
    slv_bot_vals: list[float] = []
    if sleeve_objects:
        for sob in sleeve_objects:
            if sob is None or sob.type != "MESH" or len(sob.data.vertices) < 8:
                continue
            mat_w = sob.matrix_world
            w_pts = np.array([(mat_w @ v.co)[:] for v in sob.data.vertices], dtype=np.float64)
            mn_x, mx_x = float(np.min(w_pts[:, 0])), float(np.max(w_pts[:, 0]))
            sp_x = max(mx_x - mn_x, 1e-4)
            cx_s = 0.5 * (mn_x + mx_x)
            if cx_s < 0.0:
                mask = w_pts[:, 0] >= (mx_x - 0.35 * sp_x)
            else:
                mask = w_pts[:, 0] <= (mn_x + 0.35 * sp_x)
            root_zs = w_pts[mask, 2]
            if root_zs.shape[0] >= 8:
                slv_top_vals.append(float(np.percentile(root_zs, 92.0)))
                slv_bot_vals.append(float(np.percentile(root_zs, 8.0)))

    arm_zs: list[float] = []
    if armhole_z_range is not None or slv_top_vals:
        az0 = max(slv_bot_vals) if slv_bot_vals else float(armhole_z_range[0])
        az1 = float(np.mean(slv_top_vals)) if slv_top_vals else float(armhole_z_range[1])
        z_arm_lo = max(z_chest_start + 0.020 * ch, min(az0, z_char0 + 0.684 * ch))
        z_arm_hi = min(z_char0 + 0.776 * ch, max(z_arm_lo + 0.056 * ch, az1 - 0.002 * ch))
        z_top = min(z_top_cap, z_arm_hi + 0.012 * ch)
        arm_zs = np.linspace(z_arm_lo, z_arm_hi, 5).tolist()
        chest_extra = [z_chest_start] if (z_arm_lo - z_chest_start) >= 0.008 * ch else []
        upper_zs = [*chest_extra, *arm_zs, z_top]
    else:
        upper_zs = np.linspace(z_chest_start, z_top, 8).tolist()

    ring_zs: list[float] = [
        z_bot,
        # Hem fur (4 rings)
        *np.linspace(z_hem_lo, z_hem_hi, 4).tolist(),
        # Lower skirt (3 rings)
        *np.linspace(z_hem_hi + 0.020, z_hip_lo - 0.015, 3).tolist(),
        # Hip / pelvis 5-ring bend band
        *np.linspace(z_hip_lo, z_hip_hi, 5).tolist(),
        # Mid abdomen (2 rings)
        z_hip_hi + 0.020,
        z_waist_lo - 0.015,
        # Waist DIAMOND_6_2 boundaries (2 half-bands sharing center crease z_waist_mid)
        z_waist_lo,
        z_waist_mid,
        z_waist_hi,
        # Chest / underarm / armhole / shoulder transition
        *upper_zs,
    ]
    ring_zs = sorted(float(z) for z in ring_zs)
    # Deduplicate closer than 2.5mm while keeping exact waist & armhole stations
    dedup_zs: list[float] = []
    for zv in ring_zs:
        if not dedup_zs or (zv - dedup_zs[-1]) > 0.0025:
            dedup_zs.append(zv)
    ring_zs = dedup_zs
    r_waist_lo = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_lo))
    r_waist_mid = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_mid))
    r_waist_hi = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_hi))
    for i_del_hi, i_del_lo in ((r_waist_hi, r_waist_mid), (r_waist_mid, r_waist_lo)):
        if i_del_hi - i_del_lo > 1:
            del ring_zs[i_del_lo + 1 : i_del_hi]
    r_waist_lo = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_lo))
    r_waist_mid = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_mid))
    r_waist_hi = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_hi))

    r_arm_lo = None
    if arm_zs:
        r_arm_lo = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - arm_zs[0]))
        r_arm_hi = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - arm_zs[-1]))
        if r_arm_hi - r_arm_lo != 4:
            # Force exact 5 armhole rings inside [r_arm_lo .. r_arm_hi]
            del ring_zs[r_arm_lo : r_arm_hi + 1]
            for idx_a, azv in enumerate(arm_zs):
                ring_zs.insert(r_arm_lo + idx_a, float(azv))
            r_waist_lo = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_lo))
            r_waist_mid = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_mid))
            r_waist_hi = min(range(len(ring_zs)), key=lambda i: abs(ring_zs[i] - z_waist_hi))

    n_rad = 32
    seam_ang = 0.5 * math.pi  # +Y back seam (k=0), -X is k=8, front -Y is k=16, +X is k=24
    thetas = [seam_ang + (2.0 * math.pi * k) / n_rad for k in range(n_rad)]
    u_span = float(np.ptp(cloud[:, 0]))
    v_span = float(np.ptp(cloud[:, 1]))
    max_r_probe = max(0.75 * max(u_span, v_span), 0.12)

    def _torso_center(z_val: float) -> tuple[float, float]:
        slab = 0.022
        m = np.abs(cloud[:, 2] - z_val) <= slab
        if np.sum(m) < 6:
            m = np.abs(cloud[:, 2] - z_val) <= slab * 2.5
        if np.any(m):
            cx = float(np.mean(cloud[m, 0]))
            cy = float(0.5 * (np.percentile(cloud[m, 1], 10.0) + np.percentile(cloud[m, 1], 90.0)))
            return (0.0 if abs(cx) < 0.015 else cx, cy)
        return (0.0, float(np.median(cloud[:, 1])))

    smooth_centers = [_torso_center(z) for z in ring_zs]
    for _ in range(2):
        nxt = list(smooth_centers)
        for i in range(1, len(smooth_centers) - 1):
            nxt[i] = (
                0.25 * smooth_centers[i - 1][0] + 0.50 * smooth_centers[i][0] + 0.25 * smooth_centers[i + 1][0],
                0.25 * smooth_centers[i - 1][1] + 0.50 * smooth_centers[i][1] + 0.25 * smooth_centers[i + 1][1],
            )
        smooth_centers = nxt

    def _cast_torso_ray(cx_v: float, cy_v: float, z_v: float, th: float) -> float | None:
        cpt = Vector((cx_v, cy_v, z_v))
        d = Vector((math.cos(th), math.sin(th), 0.0)).normalized()
        h_loc, h_nrm, _, _ = bvh.ray_cast(cpt + d * max_r_probe, -d, max_r_probe * 0.98)
        if h_loc is None:
            return None
        rv = (h_loc.x - cx_v) * d.x + (h_loc.y - cy_v) * d.y
        if rv < 0.025 or rv > max_r_probe:
            return None
        if h_nrm is not None and h_nrm.dot(d) < -0.15:
            return None
        return float(rv)

    raw_r_rows: list[list[float | None]] = [
        [_cast_torso_ray(cx, cy, zv, th) for th in thetas]
        for zv, (cx, cy) in zip(ring_zs, smooth_centers)
    ]
    med_rows: list[float] = [
        float(np.median([r for r in rr if r is not None])) if any(r is not None for r in rr) else 0.09
        for rr in raw_r_rows
    ]

    ring_radii: list[list[float]] = []
    for r_idx, (zv, rr) in enumerate(zip(ring_zs, raw_r_rows)):
        nbr_lo, nbr_hi = max(0, r_idx - 1), min(len(med_rows), r_idx + 2)
        ref_med = float(np.median(med_rows[nbr_lo:nbr_hi]))
        cur_m = med_rows[r_idx]
        is_upper = zv >= z_char0 + 0.665 * ch
        filled: list[float] = []
        for k in range(n_rad):
            if rr[k] is not None:
                rv = float(rr[k])
            elif is_upper and ring_radii:
                rv = 0.97 * ring_radii[-1][k]
            else:
                d_prev, p_r = 1, cur_m
                for d in range(1, n_rad):
                    if rr[(k - d) % n_rad] is not None:
                        d_prev, p_r = d, float(rr[(k - d) % n_rad])
                        break
                d_next, n_r = 1, cur_m
                for d in range(1, n_rad):
                    if rr[(k + d) % n_rad] is not None:
                        d_next, n_r = d, float(rr[(k + d) % n_rad])
                        break
                rv = (p_r * d_next + n_r * d_prev) / max(d_prev + d_next, 1)
            rv = max(0.65 * ref_med, min(1.38 * ref_med, rv))
            filled.append(rv)

        n_smooth = 2 if is_upper else 1
        smooth_r = list(filled)
        for _ in range(n_smooth):
            smooth_r = [
                0.15 * smooth_r[(k - 1) % n_rad] + 0.70 * smooth_r[k] + 0.15 * smooth_r[(k + 1) % n_rad]
                for k in range(n_rad)
            ]
        ring_radii.append(smooth_r)

    # Bottom inner lip ring tucked 4mm up at 0.85x radius for clean coat underside thickness
    ring_zs.insert(0, z_bot + 0.004)
    smooth_centers.insert(0, smooth_centers[0])
    ring_radii.insert(0, [0.85 * r for r in ring_radii[0]])
    r_waist_lo += 1
    r_waist_mid += 1
    r_waist_hi += 1
    if r_arm_lo is not None:
        r_arm_lo += 1

    # Gentle top collar taper on final ring so upper coat fits cleanly inside collar fur without pinching armhole
    if len(ring_radii) >= 2:
        ring_radii[-1] = [min(0.78 * r, 0.074) for r in ring_radii[-2]]

    n_rings = len(ring_zs)
    rings_pts: list[list[Vector]] = []
    for r_idx, zv in enumerate(ring_zs):
        cx, cy = smooth_centers[r_idx]
        sr = ring_radii[r_idx]
        row_pts: list[Vector] = []
        for k, th in enumerate(thetas):
            z_col = zv
            if r_arm_lo is not None and r_idx >= r_arm_lo + 1 and len(arm_zs) >= 5:
                frac_up = (r_idx - r_arm_lo) / max((n_rings - 1) - r_arm_lo, 1)
                z_center_target = arm_zs[0] + frac_up * ((z_char0 + 0.760 * ch) - arm_zs[0])
                d_sh = min(abs(k - 8), n_rad - abs(k - 8), abs(k - 24), n_rad - abs(k - 24))
                w_sh = 0.5 * (1.0 + math.cos(math.pi * min(d_sh, 6) / 6.0))
                z_col = (1.0 - w_sh) * z_center_target + w_sh * zv
            row_pts.append(Vector((cx + sr[k] * math.cos(th), cy + sr[k] * math.sin(th), z_col)))
        rings_pts.append(row_pts)

    bm = bmesh.new()
    bm_rings = [[bm.verts.new(p) for p in ring] for ring in rings_pts]
    uv_layer = bm.loops.layers.uv.new(UV_LAYER_NAME)

    arc_cum = [0.0]
    for r in range(n_rings - 1):
        ds = [(bm_rings[r + 1][k].co - bm_rings[r][k].co).length for k in range(n_rad)]
        arc_cum.append(arc_cum[-1] + max(float(np.median(ds)), 1e-4))
    total_arc = max(arc_cum[-1], 1e-6)
    v_coords = [0.02 + 0.96 * (a / total_arc) for a in arc_cum]

    u_cum = [0.0]
    for k in range(n_rad):
        du = [(bm_rings[r][(k + 1) % n_rad].co - bm_rings[r][k].co).length for r in range(n_rings)]
        u_cum.append(u_cum[-1] + max(float(np.median(du)), 1e-4))
    total_u = max(u_cum[-1], 1e-6)
    u_coords = [0.02 + 0.96 * (val / total_u) for val in u_cum]

    # Waist DIAMOND_6_2: 2 consecutive 3->1 half-bands sharing horizontal crease z_waist_mid
    waist_tiers, waist_base_kind = _assign_diamond_col_tiers(n_rad, 16, allow_5_3_1=False)
    waist_kind = "DIAMOND_6_2" if (waist_base_kind != "NONE" and r_waist_mid == r_waist_lo + 1 and r_waist_hi == r_waist_lo + 2) else "NONE"
    waist_rows = {r_waist_lo, r_waist_mid} if waist_kind != "NONE" else set()

    def _torso_tier_pt(r_lo: int, r_hi: int, tier_frac: float, th_val: float, r_interp: float, cx_v: float, cy_v: float) -> Vector:
        zt = (1.0 - tier_frac) * ring_zs[r_lo] + tier_frac * ring_zs[r_hi]
        rv = _cast_torso_ray(cx_v, cy_v, zt, th_val)
        if rv is None or rv < 0.65 * r_interp or rv > 1.35 * r_interp:
            rv = r_interp
        else:
            rv = 0.35 * r_interp + 0.65 * rv
        return Vector((cx_v + rv * math.cos(th_val), cy_v + rv * math.sin(th_val), zt))

    for r in range(n_rings - 1):
        if r not in waist_rows:
            v0, v1 = v_coords[r], v_coords[r + 1]
            for k in range(n_rad):
                kn = (k + 1) % n_rad
                u0, u1 = u_coords[k], u_coords[k + 1]
                f = bm.faces.new((bm_rings[r][k], bm_rings[r][kn], bm_rings[r + 1][kn], bm_rings[r + 1][k]))
                m_uv = {
                    bm_rings[r][k]: (u0, v0),
                    bm_rings[r][kn]: (u1, v0),
                    bm_rings[r + 1][kn]: (u1, v1),
                    bm_rings[r + 1][k]: (u0, v1),
                }
                for lp in f.loops:
                    lp[uv_layer].uv = m_uv[lp.vert]
        else:
            v0, v3 = v_coords[r], v_coords[r + 1]
            v1 = v0 + (1.0 / 3.0) * (v3 - v0)
            v2 = v0 + (2.0 / 3.0) * (v3 - v0)
            cx0, cy0 = smooth_centers[r]
            cx3, cy3 = smooth_centers[r + 1]
            cx1, cy1 = cx0 + (cx3 - cx0) / 3.0, cy0 + (cy3 - cy0) / 3.0
            cx2, cy2 = cx0 + 2.0 * (cx3 - cx0) / 3.0, cy0 + 2.0 * (cy3 - cy0) / 3.0

            col_v: dict[int, dict[str, bmesh.types.BMVert]] = {}
            for k in range(n_rad):
                de = {"t0": bm_rings[r][k], "t3": bm_rings[r + 1][k]}
                if waist_tiers[k] >= 4:
                    rk0, rk3 = ring_radii[r][k], ring_radii[r + 1][k]
                    de["t1"] = bm.verts.new(_torso_tier_pt(r, r + 1, 1.0 / 3.0, thetas[k], (2.0 * rk0 + rk3) / 3.0, cx1, cy1))
                    de["t2"] = bm.verts.new(_torso_tier_pt(r, r + 1, 2.0 / 3.0, thetas[k], (rk0 + 2.0 * rk3) / 3.0, cx2, cy2))
                col_v[k] = de

            for k in range(n_rad):
                kn = (k + 1) % n_rad
                ta, tb = waist_tiers[k], waist_tiers[kn]
                va, vb = col_v[k], col_v[kn]
                ua, ub = u_coords[k], u_coords[k + 1]
                th_a = thetas[k]
                dth = math.atan2(math.sin(thetas[kn] - th_a), math.cos(thetas[kn] - th_a))
                rm = 0.25 * (ring_radii[r][k] + ring_radii[r][kn] + ring_radii[r + 1][k] + ring_radii[r + 1][kn])

                def _emit_t(v_ll, v_lh, v_rl, v_rh, u_ll, u_lh, u_rl, u_rh):
                    ft = bm.faces.new((v_ll, v_rl, v_rh, v_lh))
                    muv = {v_ll: u_ll, v_rl: u_rl, v_rh: u_rh, v_lh: u_lh}
                    for lp in ft.loops:
                        lp[uv_layer].uv = muv[lp.vert]

                if (ta, tb) == (2, 2):
                    _emit_t(va["t0"], va["t3"], vb["t0"], vb["t3"], (ua, v0), (ua, v3), (ub, v0), (ub, v3))
                elif (ta, tb) == (4, 4):
                    _emit_t(va["t0"], va["t1"], vb["t0"], vb["t1"], (ua, v0), (ua, v1), (ub, v0), (ub, v1))
                    _emit_t(va["t1"], va["t2"], vb["t1"], vb["t2"], (ua, v1), (ua, v2), (ub, v1), (ub, v2))
                    _emit_t(va["t2"], va["t3"], vb["t2"], vb["t3"], (ua, v2), (ua, v3), (ub, v2), (ub, v3))
                elif (ta, tb) in ((2, 4), (4, 2)):
                    dl = ta == 4
                    wb = 0.50
                    thm = th_a + wb * dth
                    um = (1.0 - wb) * ua + wb * ub
                    r_lo_m = (1.0 - wb) * ring_radii[r][k] + wb * ring_radii[r][kn]
                    r_hi_m = (1.0 - wb) * ring_radii[r + 1][k] + wb * ring_radii[r + 1][kn]
                    p_surf = _torso_tier_pt(r, r + 1, 1.0 / 3.0, thm, (2.0 * r_lo_m + r_hi_m) / 3.0, cx1, cy1)
                    q_surf = _torso_tier_pt(r, r + 1, 2.0 / 3.0, thm, (r_lo_m + 2.0 * r_hi_m) / 3.0, cx2, cy2)
                    dv, cv = (va, vb) if dl else (vb, va)
                    ud, uc = (ua, ub) if dl else (ub, ua)
                    p_ruled = 0.5 * dv["t1"].co + 0.5 * ((2.0 * cv["t0"].co + cv["t3"].co) / 3.0)
                    q_ruled = 0.5 * dv["t2"].co + 0.5 * ((cv["t0"].co + 2.0 * cv["t3"].co) / 3.0)
                    p_co = 0.55 * p_ruled + 0.45 * p_surf
                    q_co = 0.55 * q_ruled + 0.45 * q_surf
                    p_co.z = p_surf.z
                    q_co.z = q_surf.z
                    _emit_3to1_quads(
                        bm, uv_layer,
                        (dv["t0"], dv["t1"], dv["t2"], dv["t3"]), (cv["t0"], cv["t3"]),
                        p_co, q_co,
                        ((ud, v0), (ud, v1), (ud, v2), (ud, v3)), ((uc, v0), (uc, v3)),
                        ((um, v1), (um, v2)), dense_on_left=dl,
                    )

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    dot_sum = 0.0
    for f in bm.faces:
        if f.calc_center_median().z <= z_bot + 0.008:
            continue
        c_xy = Vector((0.0, float(smooth_centers[min(len(smooth_centers) // 2, len(smooth_centers) - 1)][1]), f.calc_center_median().z))
        rad = f.calc_center_median() - c_xy
        rad.z = 0.0
        dot_sum += f.normal.dot(rad)
    if dot_sum < 0.0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()

    for f in bm.faces:
        luv = [lp[uv_layer].uv[:] for lp in f.loops]
        if _face_uv_area2(luv) < 0.0:
            v_m = sum(p[1] for p in luv) / len(luv)
            for lp in f.loops:
                lp[uv_layer].uv = (lp[uv_layer].uv[0], 2.0 * v_m - lp[uv_layer].uv[1])

    for r in range(n_rings - 1):
        v0, v1 = bm_rings[r][0], bm_rings[r + 1][0]
        for e in v0.link_edges:
            if v1 in e.verts:
                e.seam = True
                break

    armhole_meta = None
    if r_arm_lo is not None and (r_arm_lo + 4) < n_rings - 1:
        armhole_meta = {
            "r_arm_lo": int(r_arm_lo),
            "arm_rows": 4,
            "n_rad": n_rad,
            "n_rings": n_rings,
            "left_cols": [5, 6, 7, 8, 9, 10, 11],
            "right_cols": [21, 22, 23, 24, 25, 26, 27],
            "arm_vert_grid": [
                [int(bm_rings[r_arm_lo + dr][k].index) for k in range(n_rad)]
                for dr in range(5)
            ],
        }

    dists = []
    for v in bm.verts:
        _, _, _, d = bvh.find_nearest(v.co)
        if d is not None:
            dists.append(float(d))
    err_stats = compute_projection_stats(np.asarray(dists, dtype=np.float64))
    fallback_needed = bool(err_stats["median"] > 0.008 or err_stats["p95"] > 0.032 or err_stats["max"] > 0.085)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    for src in torso_objects:
        if src is not None and src.data.materials and src.data.materials[0] is not None:
            me.materials.append(src.data.materials[0])
            break
    for poly in me.polygons:
        poly.use_smooth = True
    me.update()

    obj = bpy.data.objects.new(name, me)
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(obj)

    vg_pre = obj.vertex_groups.new(name=VG_UV_PREUNWRAPPED)
    vg_pre.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    obj["lida_uv_preunwrapped"] = True
    if armhole_meta is not None:
        obj["lida_torso_armhole_meta"] = json.dumps(armhole_meta)
    obj["lida_joint_rings"] = json.dumps(
        {
            "axis": "Z",
            "part": "torso",
            "joint_targets": [round(0.5 * (z_hip_lo + z_hip_hi), 6), round(z_waist_mid, 6)],
            "joint_names": ["hip", "waist"],
            "diamond_joints": [
                {
                    "joint": "waist",
                    "t_center": round(float(ring_zs[r_waist_mid]), 5),
                    "kind": waist_kind,
                    "has_center_crease": bool(waist_kind == "DIAMOND_6_2"),
                    "ext_dir": "-Y",
                }
            ],
            "radial_segments": n_rad,
        }
    )

    report = make_report(
        "lida_retopo_bake.structured_torso.v5",
        status="warning" if fallback_needed else "ok",
        warnings=[f"Torso '{name}' error high (p95={err_stats['p95']:.4f}, max={err_stats['max']:.4f})."] if fallback_needed else [],
        object_name=obj.name,
        verts=len(me.vertices),
        faces=len(me.polygons),
        quad_count=len(me.polygons),
        tri_count=0,
        ngon_count=0,
        quad_ratio=1.0,
        rings=n_rings,
        radial_segments=n_rad,
        waist_diamond=waist_kind,
        has_armholes=armhole_meta is not None,
        fallback_needed=fallback_needed,
        surface_error=err_stats,
    )
    return obj, report


def _trace_ordered_boundary_loops(bm_verts: set[bmesh.types.BMVert]) -> list[list[bmesh.types.BMVert]]:
    """Trace ordered boundary vertex rings restricted to ``bm_verts``."""
    adj: dict[bmesh.types.BMVert, list[bmesh.types.BMVert]] = {}
    for v in bm_verts:
        for e in v.link_edges:
            if len(e.link_faces) == 1:
                ov = e.other_vert(v)
                if ov in bm_verts:
                    adj.setdefault(v, []).append(ov)
    visited: set[bmesh.types.BMVert] = set()
    loops: list[list[bmesh.types.BMVert]] = []
    for start in adj:
        if start in visited:
            continue
        ring: list[bmesh.types.BMVert] = [start]
        visited.add(start)
        cur = start
        while True:
            nbs = [n for n in adj.get(cur, ()) if n not in visited]
            if not nbs:
                break
            nxt = nbs[0]
            visited.add(nxt)
            ring.append(nxt)
            cur = nxt
        if len(ring) >= 3:
            loops.append(ring)
    return loops


def stitch_torso_and_sleeves(
    torso_obj,
    sleeve_l_obj,
    sleeve_r_obj,
    source_objects: list,
    name: str = "Tmp_clothes_torso_sleeves",
    collection=None,
) -> tuple[object | None, dict]:
    """Continuously quad-stitch torso armholes to 20-gon sleeves via a seam-marked concentric shoulder loop."""
    if torso_obj is None or "lida_torso_armhole_meta" not in torso_obj:
        return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)
    try:
        meta = json.loads(torso_obj["lida_torso_armhole_meta"])
    except Exception:
        return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)

    v_grid_ids = meta.get("arm_vert_grid")
    if not isinstance(v_grid_ids, list) or len(v_grid_ids) != 5:
        return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)

    sleeves = [("l", sleeve_l_obj), ("r", sleeve_r_obj)]
    valid_sleeves = [(sd, ob) for sd, ob in sleeves if ob is not None and ob.type == "MESH" and len(ob.data.polygons) > 0]
    if not valid_sleeves:
        return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)

    bvh, _ = _build_bvh_and_verts(source_objects)
    bm = bmesh.new()
    try:
        uv_layer = bm.loops.layers.uv.new(UV_LAYER_NAME)

        def _append_mesh(src_obj) -> tuple[list[bmesh.types.BMVert], set[bmesh.types.BMVert], set[bmesh.types.BMFace]]:
            me_s = src_obj.data
            uv_src = me_s.uv_layers.get(UV_LAYER_NAME) or me_s.uv_layers.active
            mat_w = src_obj.matrix_world
            added_v = [bm.verts.new(mat_w @ v.co) for v in me_s.vertices]
            added_f: set[bmesh.types.BMFace] = set()
            seam_edges_idx = {e.index for e in me_s.edges if e.use_seam}
            vpair_seams = {
                tuple(sorted((me_s.edges[ei].vertices[0], me_s.edges[ei].vertices[1])))
                for ei in seam_edges_idx
            }
            for p in me_s.polygons:
                fverts = [added_v[vi] for vi in p.vertices]
                try:
                    nf = bm.faces.new(fverts)
                except ValueError:
                    continue
                if uv_src is not None:
                    uv_by_v = {added_v[p.vertices[li]]: uv_src.data[p.loop_start + li].uv[:] for li in range(p.loop_total)}
                    for lp in nf.loops:
                        lp[uv_layer].uv = uv_by_v[lp.vert]
                added_f.add(nf)
            bm.edges.ensure_lookup_table()
            for v0_i, v1_i in vpair_seams:
                va, vb = added_v[v0_i], added_v[v1_i]
                for e in va.link_edges:
                    if vb in e.verts:
                        e.seam = True
                        break
            return added_v, set(added_v), added_f

        torso_vs, _, _ = _append_mesh(torso_obj)
        sleeve_data = {}
        for sd, sob in valid_sleeves:
            sv_list, sv_set, sf_set = _append_mesh(sob)
            sleeve_data[sd] = {"vs": sv_list, "vset": sv_set, "fset": sf_set}

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        col_keys = {"l": meta["left_cols"], "r": meta["right_cols"]}
        stitched_sides: list[str] = []

        for sd, sinfo in sleeve_data.items():
            cols = col_keys[sd]
            c_min, c_max = cols[0], cols[-1]
            # Exact ordered 20-vertex boundary loop on torso armhole
            t_loop: list[bmesh.types.BMVert] = (
                [torso_vs[v_grid_ids[0][c]] for c in range(c_min, c_max + 1)]
                + [torso_vs[v_grid_ids[dr][c_max]] for dr in range(1, 5)]
                + [torso_vs[v_grid_ids[4][c]] for c in range(c_max - 1, c_min - 1, -1)]
                + [torso_vs[v_grid_ids[dr][c_min]] for dr in range(3, 0, -1)]
            )
            patch_verts = {torso_vs[v_grid_ids[dr][c]] for dr in range(5) for c in range(c_min, c_max + 1)}
            interior_verts = {torso_vs[v_grid_ids[dr][c]] for dr in range(1, 4) for c in range(c_min + 1, c_max)}
            patch_faces = [f for f in bm.faces if all(v in patch_verts for v in f.verts)]
            if len(patch_faces) != 24 or len(t_loop) != 20:
                bm.free()
                return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)

            # Record continuous torso UV at every vertex of t_loop BEFORE deleting patch faces
            torso_uv_map: dict[bmesh.types.BMVert, tuple[float, float]] = {}
            patch_set = set(patch_faces)
            for tv in t_loop:
                for f in tv.link_faces:
                    if f not in patch_set:
                        for lp in f.loops:
                            if lp.vert == tv:
                                torso_uv_map[tv] = (float(lp[uv_layer].uv[0]), float(lp[uv_layer].uv[1]))
                                break
                        break
            if len(torso_uv_map) != 20:
                bm.free()
                return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)
            uv_hc = (
                sum(uv[0] for uv in torso_uv_map.values()) / 20.0,
                sum(uv[1] for uv in torso_uv_map.values()) / 20.0,
            )

            # Delete torso armhole patch faces & 15 interior vertices
            bmesh.ops.delete(bm, geom=patch_faces, context="FACES")
            orphan_int = [v for v in interior_verts if v.is_valid and len(v.link_faces) == 0]
            if orphan_int:
                bmesh.ops.delete(bm, geom=orphan_int, context="VERTS")
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

            # Locate sleeve shoulder boundary loop (closest to torso x=0) and trim overlapping inner rings
            torso_x_hole = sum(v.co.x for v in t_loop) / 20.0
            s_loops = _trace_ordered_boundary_loops({v for v in sinfo["vset"] if v.is_valid})
            if not s_loops:
                bm.free()
                return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)
            pick_fn = max if sd == "l" else min
            s_loop = pick_fn(s_loops, key=lambda lp: sum(v.co.x for v in lp) / max(len(lp), 1))

            for _ in range(3):
                if len(s_loop) != 20:
                    break
                sl_x = sum(v.co.x for v in s_loop) / 20.0
                need_trim = (sl_x > torso_x_hole - 0.012) if sd == "l" else (sl_x < torso_x_hole + 0.012)
                if not need_trim:
                    break
                ring_faces = list({f for v in s_loop for f in v.link_faces})
                if len(ring_faces) != 20:
                    break
                old_vs = list(s_loop)
                bmesh.ops.delete(bm, geom=ring_faces, context="FACES")
                dead_vs = [v for v in old_vs if v.is_valid and len(v.link_faces) == 0]
                if dead_vs:
                    bmesh.ops.delete(bm, geom=dead_vs, context="VERTS")
                bm.verts.ensure_lookup_table()
                s_loops = _trace_ordered_boundary_loops({v for v in sinfo["vset"] if v.is_valid})
                if not s_loops:
                    bm.free()
                    return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)
                s_loop = pick_fn(s_loops, key=lambda lp: sum(v.co.x for v in lp) / max(len(lp), 1))

            if len(s_loop) != 20:
                bm.free()
                return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)

            # Align cyclic shift + orientation of s_loop to match t_loop with zero twist
            best_cost = float("inf")
            best_s_loop = None
            for rev in (False, True):
                cand = list(reversed(s_loop)) if rev else list(s_loop)
                for shift in range(20):
                    shifted = cand[shift:] + cand[:shift]
                    cost = sum((t_loop[k].co - shifted[k].co).length_squared for k in range(20))
                    if cost < best_cost:
                        best_cost = cost
                        best_s_loop = shifted
            assert best_s_loop is not None

            # Lift upper shoulder t_loop vertices, keep armpit tight, and align front/back pillars
            c_t = sum((v.co for v in t_loop), Vector((0.0, 0.0, 0.0))) / 20.0
            c_s = sum((v.co for v in best_s_loop), Vector((0.0, 0.0, 0.0))) / 20.0
            c_arm = 0.5 * (c_t + c_s)
            t_loop_set = set(t_loop)
            raised_t_z: dict[int, float] = {}
            armpit_tight_z: dict[int, float] = {}
            pillar_lifted_y: dict[int, tuple[float, bool]] = {}
            sign_x = -1.0 if sd == "l" else 1.0
            for k in range(20):
                sz = best_s_loop[k].co.z
                if sz > c_arm.z + 0.015:
                    target_z = 0.85 * sz + 0.15 * t_loop[k].co.z
                    new_tz = min(sz + 0.005, max(t_loop[k].co.z, target_z))
                    t_loop[k].co.z = new_tz
                    raised_t_z[k] = new_tz
                    # Keep torso top-ring neighbor above armhole top edge so zero V-fold forms
                    nbr_tops = [
                        e.other_vert(t_loop[k])
                        for e in t_loop[k].link_edges
                        if e.other_vert(t_loop[k]) not in t_loop_set
                    ]
                    if nbr_tops:
                        top_nbr = max(nbr_tops, key=lambda nv: nv.co.z)
                        if top_nbr.co.z > c_arm.z + 0.010:
                            top_nbr.co.z = max(top_nbr.co.z, new_tz + 0.006)

            for k in range(20):
                torso_nbs = [
                    e.other_vert(t_loop[k])
                    for e in t_loop[k].link_edges
                    if e.other_vert(t_loop[k]) not in t_loop_set
                ]
                if torso_nbs and t_loop[k].co.z <= c_arm.z - 0.018:
                    low_nbr = min(torso_nbs, key=lambda nv: nv.co.z)
                    # Keep armpit tucked tight along chest wall instead of flaring outward
                    tight_abs_x = min(abs(t_loop[k].co.x), max(abs(low_nbr.co.x), 0.086))
                    t_loop[k].co.x = sign_x * tight_abs_x
                    t_loop[k].co.z = max(t_loop[k].co.z, best_s_loop[k].co.z - 0.008)
                    armpit_tight_z[k] = t_loop[k].co.z
                elif (
                    torso_nbs
                    and best_s_loop[k].co.z <= c_arm.z + 0.015
                    and t_loop[k].co.z > c_arm.z - 0.018
                    and abs(t_loop[k].co.y - c_arm.y) >= 0.012
                ):
                    same_z_nbs = [nv for nv in torso_nbs if abs(nv.co.z - t_loop[k].co.z) <= 0.018]
                    ref_nbs = same_z_nbs if same_z_nbs else torso_nbs
                    v_nb = sum((nv.co for nv in ref_nbs), Vector((0.0, 0.0, 0.0))) / len(ref_nbs)
                    dx_tot = best_s_loop[k].co.x - v_nb.x
                    t_x = max(0.15, min(0.70, (t_loop[k].co.x - v_nb.x) / dx_tot)) if abs(dx_tot) > 1e-4 else 0.35
                    y_chord = (1.0 - t_x) * v_nb.y + t_x * best_s_loop[k].co.y
                    is_back = y_chord > c_arm.y
                    if (is_back and t_loop[k].co.y < y_chord) or ((not is_back) and t_loop[k].co.y > y_chord):
                        lifted_y = 0.15 * t_loop[k].co.y + 0.85 * y_chord
                        t_loop[k].co.y = lifted_y
                        pillar_lifted_y[k] = (lifted_y, is_back)
                    # Gentle X adjust to keep chest front wireframe straight alongside toggles
                    t_loop[k].co.x = 0.85 * t_loop[k].co.x + 0.15 * (0.65 * v_nb.x + 0.35 * best_s_loop[k].co.x)

            orig_t_cos = [v.co.copy() for v in t_loop]
            for k in range(20):
                p_prev = orig_t_cos[(k - 1) % 20]
                p_cur = orig_t_cos[k]
                p_next = orig_t_cos[(k + 1) % 20]
                ny = 0.20 * p_prev.y + 0.60 * p_cur.y + 0.20 * p_next.y
                nz = 0.20 * p_prev.z + 0.60 * p_cur.z + 0.20 * p_next.z
                if k in raised_t_z:
                    nz = max(nz, raised_t_z[k] - 0.002)
                if k in armpit_tight_z:
                    nz = max(nz, armpit_tight_z[k] - 0.002)
                if k in pillar_lifted_y:
                    ly_val, is_back = pillar_lifted_y[k]
                    ny = max(ny, ly_val - 0.0015) if is_back else min(ny, ly_val + 0.0015)
                t_loop[k].co.y = ny
                t_loop[k].co.z = nz

            # Record edge-specific UVs & radial v direction from existing sleeve boundary quads
            sleeve_edge_uv: dict[tuple[bmesh.types.BMVert, bmesh.types.BMVert], tuple[tuple[float, float], tuple[float, float], float]] = {}
            seam_sv_on_loop: set[bmesh.types.BMVert] = set()
            for k in range(20):
                va, vb = best_s_loop[k], best_s_loop[(k + 1) % 20]
                edge_ab = next((e for e in va.link_edges if vb in e.verts), None)
                if edge_ab is None or len(edge_ab.link_faces) != 1:
                    bm.free()
                    return None, make_report("lida_retopo_bake.stitch_armholes.v5", status="warning", fallback_needed=True)
                f_s = edge_ab.link_faces[0]
                uv_map_f = {lp.vert: (float(lp[uv_layer].uv[0]), float(lp[uv_layer].uv[1])) for lp in f_s.loops}
                uva, uvb = uv_map_f[va], uv_map_f[vb]
                other_vs = [v for v in f_s.verts if v != va and v != vb]
                v_other = sum(uv_map_f[ov][1] for ov in other_vs) / max(len(other_vs), 1)
                dv = 0.022 if 0.5 * (uva[1] + uvb[1]) >= v_other else -0.022
                sleeve_edge_uv[(va, vb)] = (uva, uvb, dv)
                for sv_e in (va, vb):
                    for e_l in sv_e.link_edges:
                        if e_l.seam and len(e_l.link_faces) == 2:
                            seam_sv_on_loop.add(sv_e)

            # Build 2 concentric bridge rings (t=0.34, t=0.67) for 3 balanced quad spans across shoulder crease
            def _make_bridge_ring(t_frac: float) -> list[bmesh.types.BMVert]:
                pts_r: list[Vector] = []
                r_floors_r: list[float] = []
                c_mids_r: list[Vector] = []
                d_yzs_r: list[Vector] = []
                is_upper_or_side: list[bool] = []
                for k in range(20):
                    pt_t = t_loop[k].co
                    pt_s = best_s_loop[k].co
                    p_base = (1.0 - t_frac) * pt_t + t_frac * pt_s
                    c_k = Vector((p_base.x, c_arm.y, c_arm.z))
                    v_yz = Vector((0.0, p_base.y - c_arm.y, p_base.z - c_arm.z))
                    if v_yz.length < 1e-5:
                        v_yz = Vector((0.0, 0.0, 1.0))
                    d_yz = v_yz.normalized()
                    r_t = max((Vector((0.0, pt_t.y - c_arm.y, pt_t.z - c_arm.z))).dot(d_yz), 0.008)
                    r_s = max((Vector((0.0, pt_s.y - c_arm.y, pt_s.z - c_arm.z))).dot(d_yz), 0.008)
                    r_interp = (1.0 - t_frac) * r_t + t_frac * r_s
                    upper_side = p_base.z >= c_arm.z - 0.012
                    is_upper_or_side.append(upper_side)
                    r_final = r_interp
                    if upper_side:
                        if best_s_loop[k].co.z > c_arm.z:
                            r_final = max(r_interp, 0.96 * r_interp)
                        if bvh is not None:
                            h_loc, h_nrm, _, _ = bvh.ray_cast(c_k + d_yz * 0.20, -d_yz, 0.195)
                            if h_loc is not None and h_nrm is not None and h_nrm.dot(d_yz) > 0.15:
                                r_hit = (h_loc - c_k).dot(d_yz)
                                if 0.92 * r_interp <= r_hit <= 1.28 * r_interp:
                                    r_final = max(r_interp, 0.45 * r_interp + 0.55 * r_hit)
                    c_mids_r.append(c_k)
                    d_yzs_r.append(d_yz)
                    r_floors_r.append(r_interp)
                    pts_r.append(c_k + d_yz * r_final)

                for _ in range(2):
                    nxt_pts = [p.copy() for p in pts_r]
                    for k in range(20):
                        p_avg = 0.20 * pts_r[(k - 1) % 20] + 0.60 * pts_r[k] + 0.20 * pts_r[(k + 1) % 20]
                        c_k = c_mids_r[k]
                        d_yz = d_yzs_r[k]
                        r_cur = (p_avg - c_k).dot(d_yz)
                        if is_upper_or_side[k] and r_cur < r_floors_r[k]:
                            p_avg = c_k + d_yz * r_floors_r[k] + (p_avg - c_k - d_yz * r_cur)
                        p_avg.x = pts_r[k].x
                        nxt_pts[k] = p_avg
                    pts_r = nxt_pts
                return [bm.verts.new(p) for p in pts_r]

            ring_1 = _make_bridge_ring(0.34)
            ring_2 = _make_bridge_ring(0.67)
            loop_c = sum((v.co for v in ring_1), Vector((0.0, 0.0, 0.0))) / 20.0

            def _orient_and_uv(verts_4, uvs_4):
                f_new = bm.faces.new(verts_4)
                f_new.normal_update()
                if f_new.normal.dot(f_new.calc_center_median() - loop_c) < 0.0:
                    bmesh.ops.reverse_faces(bm, faces=[f_new])
                    f_new.normal_update()
                uv_by_v = {v: uv for v, uv in zip(verts_4, uvs_4)}
                for lp in f_new.loops:
                    lp[uv_layer].uv = uv_by_v[lp.vert]
                luv = [lp[uv_layer].uv[:] for lp in f_new.loops]
                if _face_uv_area2(luv) < 0.0:
                    vm = sum(pt[1] for pt in luv) / len(luv)
                    for lp in f_new.loops:
                        lp[uv_layer].uv = (lp[uv_layer].uv[0], 2.0 * vm - lp[uv_layer].uv[1])
                return f_new

            for k in range(20):
                kn = (k + 1) % 20
                ta, tb = t_loop[k], t_loop[kn]
                r1a, r1b = ring_1[k], ring_1[kn]
                r2a, r2b = ring_2[k], ring_2[kn]
                sa, sb = best_s_loop[k], best_s_loop[kn]

                # Row 1: Torso bridge quad inside torso UV rectangular hole
                uta, utb = torso_uv_map[ta], torso_uv_map[tb]
                uma = (0.55 * uta[0] + 0.45 * uv_hc[0], 0.55 * uta[1] + 0.45 * uv_hc[1])
                umb = (0.55 * utb[0] + 0.45 * uv_hc[0], 0.55 * utb[1] + 0.45 * uv_hc[1])
                _orient_and_uv((ta, tb, r1b, r1a), (uta, utb, umb, uma))

                # Row 2 & 3: Sleeve bridge quads in sleeve UV space preserving seam split at k_s=0
                uva, uvb, dv = sleeve_edge_uv[(sa, sb)]
                dv_step = 0.014 if dv >= 0.0 else -0.014
                u2a = (uva[0], max(0.008, min(0.992, uva[1] + dv_step)))
                u2b = (uvb[0], max(0.008, min(0.992, uvb[1] + dv_step)))
                u1a = (uva[0], max(0.008, min(0.992, uva[1] + 2.0 * dv_step)))
                u1b = (uvb[0], max(0.008, min(0.992, uvb[1] + 2.0 * dv_step)))
                _orient_and_uv((r1a, r1b, r2b, r2a), (u1a, u1b, u2b, u2a))
                _orient_and_uv((r2a, r2b, sb, sa), (u2a, u2b, uvb, uva))

            bm.edges.ensure_lookup_table()
            # Mark concentric armhole seam loop on ring_1 + extend longitudinal sleeve seam up to ring_1
            for k in range(20):
                r1a, r1b = ring_1[k], ring_1[(k + 1) % 20]
                for e in r1a.link_edges:
                    if r1b in e.verts:
                        e.seam = True
                        break
                if best_s_loop[k] in seam_sv_on_loop:
                    for e in best_s_loop[k].link_edges:
                        if ring_2[k] in e.verts:
                            e.seam = True
                            break
                    for e in ring_2[k].link_edges:
                        if r1a in e.verts:
                            e.seam = True
                            break
            stitched_sides.append(sd)

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

        # Verify zero triangles, zero ngons, zero wire edges, zero non-manifold edges, 1 connected shell
        tris = sum(1 for f in bm.faces if len(f.verts) == 3)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        wire_e = sum(1 for e in bm.edges if len(e.link_faces) == 0)
        nm_e = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        visited_f: set[int] = set()
        shells_n = 0
        for f in bm.faces:
            if f.index in visited_f:
                continue
            shells_n += 1
            st = [f]
            visited_f.add(f.index)
            while st:
                cur = st.pop()
                for e in cur.edges:
                    for lf in e.link_faces:
                        if lf.index not in visited_f:
                            visited_f.add(lf.index)
                            st.append(lf)

        if tris > 0 or ngons > 0 or wire_e > 0 or nm_e > 0 or shells_n != 1:
            bm.free()
            return None, make_report(
                "lida_retopo_bake.stitch_armholes.v5",
                status="warning",
                warnings=[f"Armhole stitch guard triggered (tris={tris}, ngons={ngons}, nm={nm_e}, shells={shells_n})."],
                fallback_needed=True,
            )

        me_out = bpy.data.meshes.new(name)
        bm.to_mesh(me_out)
        bm.free()

        for src in (torso_obj, sleeve_l_obj, sleeve_r_obj):
            if src is not None and src.data.materials and src.data.materials[0] is not None:
                me_out.materials.append(src.data.materials[0])
                break
        for poly in me_out.polygons:
            poly.use_smooth = True
        me_out.update()

        obj_out = bpy.data.objects.new(name, me_out)
        target_col = collection if collection is not None else bpy.context.scene.collection
        target_col.objects.link(obj_out)

        vg_pre = obj_out.vertex_groups.new(name=VG_UV_PREUNWRAPPED)
        vg_pre.add(list(range(len(me_out.vertices))), 1.0, "REPLACE")
        obj_out["lida_uv_preunwrapped"] = True
        obj_out["lida_stitched_armholes"] = True

        merged_jmeta = []
        for src in (torso_obj, sleeve_l_obj, sleeve_r_obj):
            if src is not None and "lida_joint_rings" in src:
                try:
                    jm = json.loads(src["lida_joint_rings"])
                    if isinstance(jm, list):
                        merged_jmeta.extend(jm)
                    elif isinstance(jm, dict):
                        merged_jmeta.append(jm)
                except Exception:
                    pass
        if merged_jmeta:
            obj_out["lida_joint_rings"] = json.dumps(merged_jmeta)

        for old_ob in (torso_obj, sleeve_l_obj, sleeve_r_obj):
            if old_ob is not None:
                bpy.data.objects.remove(old_ob, do_unlink=True)

        return obj_out, make_report(
            "lida_retopo_bake.stitch_armholes.v5",
            status="ok",
            object_name=obj_out.name,
            stitched_sides=stitched_sides,
            verts=len(me_out.vertices),
            faces=len(me_out.polygons),
            quad_ratio=1.0,
            fallback_needed=False,
        )
    except Exception as exc:
        try:
            bm.free()
        except Exception:
            pass
        return None, make_report(
            "lida_retopo_bake.stitch_armholes.v5",
            status="warning",
            warnings=[f"Armhole stitch failed ({exc}); using fallback."],
            fallback_needed=True,
        )


def build_structured_boot_mesh(
    boot_objects: list,
    side: str = "l",
    name: str = "Tmp_boot_l",
    collection=None,
) -> tuple[object | None, dict]:
    """Build a 100%-quad L-shaped boot mesh with real-ankle crease band + front instep & toe 3-to-1 diamonds."""
    bvh, cloud = _build_bvh_and_verts(boot_objects)
    if bvh is None or cloud.shape[0] < 16:
        return None, make_report(
            "lida_retopo_bake.structured_boot.v4",
            status="warning",
            warnings=[f"Insufficient geometry for structured boot '{name}'."],
            object_name=name,
            fallback_needed=True,
        )

    mn = cloud.min(axis=0)
    mx = cloud.max(axis=0)
    x0, y0, z0 = float(mn[0]), float(mn[1]), float(mn[2])
    x1, y1, z1 = float(mx[0]), float(mx[1]), float(mx[2])
    h = max(z1 - z0, 0.04)
    d = max(y1 - y0, 0.04)
    w = max(x1 - x0, 0.03)
    xc = 0.5 * (x0 + x1)

    cuff_pts = cloud[cloud[:, 2] >= z0 + 0.72 * h]
    y_ankle = float(np.mean(cuff_pts[:, 1])) if cuff_pts.shape[0] >= 4 else (y1 - 0.30 * d)
    x_ankle = float(np.mean(cuff_pts[:, 0])) if cuff_pts.shape[0] >= 4 else xc

    z_cuff = z1 - 0.002
    z_bend_top = z0 + 0.56 * h
    z_foot_mid = z0 + 0.24 * h
    y_toe_base = y0 + 0.012

    stations: list[tuple[Vector, Vector, bool]] = []
    # 1. Ankle shaft + fur cuff (8 rings descending -Z for smooth cuff profile)
    for z in np.linspace(z_cuff, z_bend_top, 8):
        stations.append((Vector((x_ankle, y_ankle, float(z))), Vector((0.0, 0.0, -1.0)), True))
    r_ankle_diamond_lo = 7  # shaft bottom -> first ankle curve ring (front instep -Y diamond)
    # 2. Real ankle bend (5 dense rings curving from -Z toward -Y)
    for ang_deg in (15.0, 31.0, 47.0, 63.0, 79.0):
        ar = math.radians(ang_deg)
        c_pt = Vector(
            (
                0.5 * (x_ankle + xc),
                y_ankle - 0.22 * d * (1.0 - math.cos(ar)),
                z_bend_top - (z_bend_top - z_foot_mid) * math.sin(ar),
            )
        )
        t_dir = Vector((0.0, -math.sin(ar), -math.cos(ar))).normalized()
        stations.append((c_pt, t_dir, False))
    # 3. Instep & toe bend + foot forward (5 main + dense toe bend at 72% foot)
    y_foot_start = y_ankle - 0.18 * d
    y_vals = list(np.linspace(y_foot_start, y_toe_base, 6))
    y_toe_bend = y_foot_start + 0.72 * (y_toe_base - y_foot_start)
    y_vals.extend([y_toe_bend - 0.007, y_toe_bend + 0.007])
    y_vals = sorted(set(round(float(yv), 5) for yv in y_vals), reverse=True)
    foot_start_idx = len(stations)
    for yv in y_vals:
        stations.append((Vector((xc, yv, z_foot_mid)), Vector((0.0, -1.0, 0.0)), False))
    # Toe diamond between the two toe-bend stations
    r_toe_diamond_lo = min(
        range(foot_start_idx, len(stations) - 1),
        key=lambda idx: abs(0.5 * (stations[idx][0].y + stations[idx + 1][0].y) - y_toe_bend),
    )

    n_rad = 16
    n_st = len(stations)
    max_probe = max(w, d, h) * 0.9

    raw_r_table: list[list[float]] = []
    for c_pt, t_dir, _ in stations:
        right = Vector((1.0, 0.0, 0.0))
        seam_up = (-t_dir).cross(right).normalized()
        r_list: list[float] = []
        for k in range(n_rad):
            ang = (2.0 * math.pi * k) / n_rad
            r_dir = (seam_up * math.cos(ang) + right * math.sin(ang)).normalized()
            h_loc, _, _, _ = bvh.ray_cast(c_pt + r_dir * max_probe, -r_dir, max_probe * 1.15)
            if h_loc is not None:
                rv = (h_loc - c_pt).dot(r_dir)
                r_list.append(max(0.012, min(max_probe * 0.65, rv)))
            else:
                r_list.append(0.32 * w)
        med_r = float(np.median(r_list))
        r_list = [max(0.55 * med_r, min(1.55 * med_r, rv)) for rv in r_list]
        r_list = [
            0.20 * r_list[(k - 1) % n_rad] + 0.60 * r_list[k] + 0.20 * r_list[(k + 1) % n_rad]
            for k in range(n_rad)
        ]
        raw_r_table.append(r_list)

    ring_verts_raw: list[list[Vector]] = []
    for s_idx, (c_pt, t_dir, is_shaft) in enumerate(stations):
        right = Vector((1.0, 0.0, 0.0))
        seam_up = (-t_dir).cross(right).normalized()
        pts_s: list[Vector] = []
        for k in range(n_rad):
            ang = (2.0 * math.pi * k) / n_rad
            r_dir = (seam_up * math.cos(ang) + right * math.sin(ang)).normalized()
            pt = c_pt + r_dir * raw_r_table[s_idx][k]
            loc, _, _, dist = bvh.find_nearest(pt)
            if loc is not None and dist is not None and dist <= 0.015:
                pt = 0.20 * pt + 0.80 * loc
            if is_shaft:
                pt.z = c_pt.z
            else:
                pt.z = max(z0, pt.z)
            pts_s.append(pt)
        ring_verts_raw.append(pts_s)

    bm = bmesh.new()
    bm_rings = [[bm.verts.new(p) for p in ring] for ring in ring_verts_raw]
    uv_layer = bm.loops.layers.uv.new(UV_LAYER_NAME)
    body_faces: list[bmesh.types.BMFace] = []
    sole_faces: list[bmesh.types.BMFace] = []

    # 1-stage 3->1 diamond on dorsal side k=8 (-Y instep on ankle, +Z toe top on foot; seam k=0 safe in comp1)
    boot_dia_tiers = [2] * n_rad
    for dk in range(-3, 4):  # cols 5..11 have 4 tiers, trans at strip 4 and strip 11
        boot_dia_tiers[(8 + dk) % n_rad] = 4
    diamond_stations = {r_ankle_diamond_lo, r_toe_diamond_lo}

    def _boot_interp_pt(s_lo: int, s_hi: int, frac: float, k_f: float) -> Vector:
        c0, t0_d, _ = stations[s_lo]
        c1, t1_d, _ = stations[s_hi]
        c_m = (1.0 - frac) * c0 + frac * c1
        t_m = ((1.0 - frac) * t0_d + frac * t1_d).normalized()
        right = Vector((1.0, 0.0, 0.0))
        seam_up = (-t_m).cross(right).normalized()
        ang = (2.0 * math.pi * k_f) / n_rad
        r_dir = (seam_up * math.cos(ang) + right * math.sin(ang)).normalized()
        k0 = int(math.floor(k_f)) % n_rad
        k1 = (k0 + 1) % n_rad
        fk = k_f - math.floor(k_f)
        r0_m = (1.0 - fk) * raw_r_table[s_lo][k0] + fk * raw_r_table[s_lo][k1]
        r1_m = (1.0 - fk) * raw_r_table[s_hi][k0] + fk * raw_r_table[s_hi][k1]
        rv = (1.0 - frac) * r0_m + frac * r1_m
        pt = c_m + r_dir * rv
        loc, _, _, dist = bvh.find_nearest(pt)
        if loc is not None and dist is not None and dist <= 0.015:
            pt = 0.25 * pt + 0.75 * loc
        pt.z = max(z0, pt.z)
        return pt

    for r in range(n_st - 1):
        v0_uv = 0.34 + 0.62 * (r / max(n_st, 1))
        v1_uv = 0.34 + 0.62 * ((r + 1) / max(n_st, 1))
        if r not in diamond_stations:
            for k in range(n_rad):
                kn = (k + 1) % n_rad
                u0_uv = 0.04 + 0.92 * (k / n_rad)
                u1_uv = 0.04 + 0.92 * ((k + 1) / n_rad)
                f = bm.faces.new((bm_rings[r][k], bm_rings[r][kn], bm_rings[r + 1][kn], bm_rings[r + 1][k]))
                uv_map = {
                    bm_rings[r][k]: (u0_uv, v0_uv),
                    bm_rings[r][kn]: (u1_uv, v0_uv),
                    bm_rings[r + 1][kn]: (u1_uv, v1_uv),
                    bm_rings[r + 1][k]: (u0_uv, v1_uv),
                }
                for lp in f.loops:
                    lp[uv_layer].uv = uv_map[lp.vert]
                body_faces.append(f)
        else:
            v1_t = v0_uv + (1.0 / 3.0) * (v1_uv - v0_uv)
            v2_t = v0_uv + (2.0 / 3.0) * (v1_uv - v0_uv)
            col_b: dict[int, dict[str, bmesh.types.BMVert]] = {}
            for k in range(n_rad):
                entry = {"t0": bm_rings[r][k], "t3": bm_rings[r + 1][k]}
                if boot_dia_tiers[k] == 4:
                    entry["t1"] = bm.verts.new(_boot_interp_pt(r, r + 1, 1.0 / 3.0, float(k)))
                    entry["t2"] = bm.verts.new(_boot_interp_pt(r, r + 1, 2.0 / 3.0, float(k)))
                col_b[k] = entry

            for k in range(n_rad):
                kn = (k + 1) % n_rad
                ta, tb = boot_dia_tiers[k], boot_dia_tiers[kn]
                va, vb = col_b[k], col_b[kn]
                u0_uv = 0.04 + 0.92 * (k / n_rad)
                u1_uv = 0.04 + 0.92 * ((k + 1) / n_rad)
                if (ta, tb) == (2, 2):
                    f = bm.faces.new((va["t0"], vb["t0"], vb["t3"], va["t3"]))
                    m_uv = {va["t0"]: (u0_uv, v0_uv), vb["t0"]: (u1_uv, v0_uv), vb["t3"]: (u1_uv, v1_uv), va["t3"]: (u0_uv, v1_uv)}
                    for lp in f.loops:
                        lp[uv_layer].uv = m_uv[lp.vert]
                    body_faces.append(f)
                elif (ta, tb) == (4, 4):
                    for va_lo, va_hi, vb_lo, vb_hi, vl, vh in (
                        (va["t0"], va["t1"], vb["t0"], vb["t1"], v0_uv, v1_t),
                        (va["t1"], va["t2"], vb["t1"], vb["t2"], v1_t, v2_t),
                        (va["t2"], va["t3"], vb["t2"], vb["t3"], v2_t, v1_uv),
                    ):
                        f = bm.faces.new((va_lo, vb_lo, vb_hi, va_hi))
                        m_uv = {va_lo: (u0_uv, vl), vb_lo: (u1_uv, vl), vb_hi: (u1_uv, vh), va_hi: (u0_uv, vh)}
                        for lp in f.loops:
                            lp[uv_layer].uv = m_uv[lp.vert]
                        body_faces.append(f)
                else:
                    dl = ta == 4
                    wb = 0.55 if dl else 0.45
                    kf_m = float(k) + wb
                    um = (1.0 - wb) * u0_uv + wb * u1_uv
                    p_co = _boot_interp_pt(r, r + 1, 1.0 / 3.0, kf_m)
                    q_co = _boot_interp_pt(r, r + 1, 2.0 / 3.0, kf_m)
                    dv, cv = (va, vb) if dl else (vb, va)
                    ud, uc = (u0_uv, u1_uv) if dl else (u1_uv, u0_uv)
                    body_faces.extend(
                        _emit_3to1_quads(
                            bm, uv_layer,
                            (dv["t0"], dv["t1"], dv["t2"], dv["t3"]), (cv["t0"], cv["t3"]),
                            p_co, q_co,
                            ((ud, v0_uv), (ud, v1_t), (ud, v2_t), (ud, v1_uv)),
                            ((uc, v0_uv), (uc, v1_uv)),
                            ((um, v1_t), (um, v2_t)),
                            dense_on_left=dl,
                        )
                    )

    # Cap front toe loop (16 edges) with a 4x4 pure-quad dome grid (16 quads, 0 tris, 0 ngons!)
    front_loop = bm_rings[-1]
    shifted = front_loop[14:] + front_loop[:14]
    grid_4x4: dict[tuple[int, int], bmesh.types.BMVert] = {}
    idx = 0
    for i in range(4):
        grid_4x4[(i, 0)] = shifted[idx]
        idx += 1
    for j in range(4):
        grid_4x4[(4, j)] = shifted[idx]
        idx += 1
    for i in range(4, 0, -1):
        grid_4x4[(i, 4)] = shifted[idx]
        idx += 1
    for j in range(4, 0, -1):
        grid_4x4[(0, j)] = shifted[idx]
        idx += 1

    for j in range(1, 4):
        vf = j / 4.0
        for i in range(1, 4):
            uf = i / 4.0
            co = (
                (1.0 - vf) * grid_4x4[(i, 0)].co
                + vf * grid_4x4[(i, 4)].co
                + (1.0 - uf) * grid_4x4[(0, j)].co
                + uf * grid_4x4[(4, j)].co
                - (
                    (1.0 - uf) * (1.0 - vf) * grid_4x4[(0, 0)].co
                    + uf * (1.0 - vf) * grid_4x4[(4, 0)].co
                    + uf * vf * grid_4x4[(4, 4)].co
                    + (1.0 - uf) * vf * grid_4x4[(0, 4)].co
                )
            )
            co.y -= 0.008 * math.sin(math.pi * uf) * math.sin(math.pi * vf)
            loc, _, _, dist = bvh.find_nearest(co)
            if loc is not None and dist is not None and dist <= 0.015:
                co = 0.25 * co + 0.75 * loc
            co.z = max(z0, co.z)
            grid_4x4[(i, j)] = bm.verts.new(co)

    toe_cap_faces: set[bmesh.types.BMFace] = set()
    for j in range(4):
        for i in range(4):
            f_cap = bm.faces.new(
                (grid_4x4[(i, j)], grid_4x4[(i + 1, j)], grid_4x4[(i + 1, j + 1)], grid_4x4[(i, j + 1)])
            )
            body_faces.append(f_cap)
            toe_cap_faces.add(f_cap)

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    dot_sum = 0.0
    for f in bm.faces:
        _, sn, _, _ = bvh.find_nearest(f.calc_center_median())
        if sn is not None:
            dot_sum += f.normal.dot(sn) * max(f.calc_area(), 1e-12)
    if dot_sum < 0.0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()

    sole_threshold_z = z0 + 0.14 * h
    for f in bm.faces:
        if f.calc_center_median().z <= sole_threshold_z and f.normal.z < -0.25:
            sole_faces.append(f)
    body_set = set(bm.faces) - set(sole_faces)

    for r in range(n_st - 1):
        v0, v1 = bm_rings[r][0], bm_rings[r + 1][0]
        for e in v0.link_edges:
            if v1 in e.verts:
                e.seam = True
                break
    for e in bm.edges:
        if len(e.link_faces) == 2:
            f0_sole = e.link_faces[0] in sole_faces
            f1_sole = e.link_faces[1] in sole_faces
            if f0_sole != f1_sole:
                e.seam = True

    # Toe cap UVs
    for f in toe_cap_faces:
        if f in body_set:
            for lp in f.loops:
                co = lp.vert.co
                u_t = 0.50 + 0.14 * ((co.x - xc) / max(0.5 * w, 1e-4))
                v_t = 0.90 + 0.06 * ((co.z - z0) / max(h, 1e-4))
                lp[uv_layer].uv = (min(0.96, max(0.04, u_t)), min(0.97, max(0.34, v_t)))

    # Sole island UVs
    for f in sole_faces:
        for lp in f.loops:
            co = lp.vert.co
            u_s = 0.16 + 0.68 * ((co.x - x0) / max(w, 1e-4))
            v_s = 0.04 + 0.24 * (1.0 - (co.y - y0) / max(d, 1e-4))
            lp[uv_layer].uv = (min(0.96, max(0.04, u_s)), min(0.28, max(0.04, v_s)))
        luv = [lp[uv_layer].uv[:] for lp in f.loops]
        if _face_uv_area2(luv) < 0.0:
            v_m = sum(p[1] for p in luv) / len(luv)
            for lp in f.loops:
                lp[uv_layer].uv = (lp[uv_layer].uv[0], 2.0 * v_m - lp[uv_layer].uv[1])

    for f in body_set:
        luv = [lp[uv_layer].uv[:] for lp in f.loops]
        if _face_uv_area2(luv) < 0.0:
            v_m = sum(p[1] for p in luv) / len(luv)
            for lp in f.loops:
                lp[uv_layer].uv = (lp[uv_layer].uv[0], 2.0 * v_m - lp[uv_layer].uv[1])

    dists = []
    for v in bm.verts:
        _, _, _, dv = bvh.find_nearest(v.co)
        if dv is not None:
            dists.append(float(dv))
    err_stats = compute_projection_stats(np.asarray(dists, dtype=np.float64))
    fallback_needed = bool(err_stats["p95"] > 0.018 or err_stats["max"] > 0.036)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    for src in boot_objects:
        if src is not None and src.data.materials and src.data.materials[0] is not None:
            me.materials.append(src.data.materials[0])
            break
    for poly in me.polygons:
        poly.use_smooth = True
    me.update()

    obj = bpy.data.objects.new(name, me)
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(obj)

    vg_pre = obj.vertex_groups.new(name=VG_UV_PREUNWRAPPED)
    vg_pre.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    obj["lida_uv_preunwrapped"] = True
    obj["lida_boot_side"] = side
    ankle_pivot_z = float(stations[r_ankle_diamond_lo + 1][0].z)
    obj["lida_joint_rings"] = json.dumps(
        {
            "axis": "Z",
            "part": f"boot_{side}",
            "joint_targets": [round(ankle_pivot_z, 6)],
            "joint_names": [f"ankle_{side}"],
            "diamond_joints": [
                {"joint": f"ankle_{side}", "t_center": round(ankle_pivot_z, 5), "kind": "DIAMOND_3_1", "ext_dir": "-Y"},
                {"joint": f"toe_{side}", "t_center": round(float(stations[r_toe_diamond_lo][0].y), 5), "kind": "DIAMOND_3_1", "ext_dir": "+Z"},
            ],
        }
    )

    tris = sum(1 for p in me.polygons if len(p.vertices) == 3)
    quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
    ngons = len(me.polygons) - tris - quads

    report = make_report(
        "lida_retopo_bake.structured_boot.v4",
        status="warning" if fallback_needed else "ok",
        warnings=[f"Boot '{name}' error high (p95={err_stats['p95']:.4f}); fallback recommended."] if fallback_needed else [],
        object_name=obj.name,
        side=side,
        verts=len(me.vertices),
        faces=len(me.polygons),
        tri_count=tris,
        quad_count=quads,
        ngon_count=ngons,
        quad_ratio=round(quads / max(len(me.polygons), 1), 4),
        ankle_pivot_z=round(ankle_pivot_z, 5),
        fallback_needed=fallback_needed,
        surface_error=err_stats,
    )
    return obj, report


def _rodrigues_rotate(pts: np.ndarray, pivot: np.ndarray, rot_axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rotate 3D points ``pts`` (N, 3) around ``pivot`` and unit ``rot_axis`` by per-vertex ``angles``."""
    k = rot_axis / max(float(np.linalg.norm(rot_axis)), 1e-12)
    rel = pts - pivot
    cos_a = np.cos(angles)[:, np.newaxis]
    sin_a = np.sin(angles)[:, np.newaxis]
    k_cross = np.cross(k[np.newaxis, :], rel)
    k_dot = np.sum(rel * k[np.newaxis, :], axis=1, keepdims=True)
    rotated = rel * cos_a + k_cross * sin_a + k[np.newaxis, :] * k_dot * (1.0 - cos_a)
    return pivot + rotated


def _evaluate_joint_band(
    mesh_obj,
    joint_name: str,
    axis: str,
    pivot_t: float,
    band_half: float,
    x_range: tuple[float, float] | None = None,
    z_range: tuple[float, float] | None = None,
    bend_axis_vec: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> dict | None:
    """Evaluate quad purity, cross-section loops, poles, ring tilt, and 90-degree bend volume ratio."""
    ax_i, u_i, v_i = _AXIS_MAP[axis]
    me = mesh_obj.data
    n_verts = len(me.vertices)
    if n_verts == 0:
        return None

    mat = np.array(mesh_obj.matrix_world, dtype=np.float64)
    local = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    hom = np.concatenate([local, np.ones((n_verts, 1), dtype=np.float64)], axis=1)
    world = (hom @ mat.T)[:, :3]

    mask = np.abs(world[:, ax_i] - pivot_t) <= band_half
    if x_range is not None:
        mask &= (world[:, 0] >= x_range[0]) & (world[:, 0] <= x_range[1])
    if z_range is not None:
        mask &= (world[:, 2] >= z_range[0]) & (world[:, 2] <= z_range[1])

    vg_pre = mesh_obj.vertex_groups.get(VG_UV_PREUNWRAPPED)
    if vg_pre is not None:
        pre_idx = vg_pre.index
        pre_mask = np.array(
            [any(g.group == pre_idx and g.weight >= 0.5 for g in v.groups) for v in me.vertices],
            dtype=bool,
        )
        if int(np.sum(mask & pre_mask)) >= 20:
            mask &= pre_mask

    band_verts = np.flatnonzero(mask)
    if band_verts.size < 8:
        return None

    band_set = set(int(i) for i in band_verts)
    band_polys = [p for p in me.polygons if any(int(vi) in band_set for vi in p.vertices)]
    if not band_polys:
        return None

    quad_c = sum(1 for p in band_polys if len(p.vertices) == 4)
    quad_ratio = quad_c / len(band_polys)

    ts_sorted = np.sort(world[band_verts, ax_i])
    loops_t: list[list[float]] = []
    for t in ts_sorted:
        if not loops_t or (t - loops_t[-1][-1]) > 0.0012:
            loops_t.append([float(t)])
        else:
            loops_t[-1].append(float(t))
    ring_clusters = [float(np.mean(c)) for c in loops_t if len(c) >= 6]
    cross_section_loops = len(ring_clusters)

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    poles_in_band = 0
    for vi in band_verts:
        bv = bm.verts[int(vi)]
        if not bv.is_boundary and len(bv.link_edges) != 4:
            poles_in_band += 1
    bm.free()

    span_b = max(2.0 * band_half, 1e-4)
    s_norm = np.clip((world[:, ax_i] - (pivot_t - band_half)) / span_b, 0.0, 1.0)
    angles = s_norm * (0.5 * math.pi)
    cu = float(np.mean(world[band_verts, u_i]))
    cv = float(np.mean(world[band_verts, v_i]))
    pivot_np = np.array(_make_world_pt(ax_i, u_i, v_i, pivot_t, cu, cv)[:], dtype=np.float64)
    bent = _rodrigues_rotate(world, pivot_np, np.array(bend_axis_vec, dtype=np.float64), angles)

    r_before_list: list[float] = []
    r_after_list: list[float] = []
    ring_tilts_deg: list[float] = []
    for rt in ring_clusters:
        rmask = band_verts[np.abs(world[band_verts, ax_i] - rt) <= 0.0025]
        if rmask.size < 6:
            continue
        c_rest = np.mean(world[rmask], axis=0)
        c_bent = np.mean(bent[rmask], axis=0)
        r_rest = float(np.mean(np.linalg.norm(world[rmask] - c_rest, axis=1)))
        r_bent = float(np.mean(np.linalg.norm(bent[rmask] - c_bent, axis=1)))
        if r_rest > 1e-5:
            r_before_list.append(r_rest)
            r_after_list.append(r_bent)
            t_span = float(np.max(world[rmask, ax_i]) - np.min(world[rmask, ax_i]))
            ring_tilts_deg.append(math.degrees(math.atan2(t_span, 2.0 * r_rest)))

    bend_90_volume_ratio = (
        float(min(1.0, np.min([a / b for a, b in zip(r_after_list, r_before_list)])))
        if r_before_list
        else 0.0
    )

    return {
        "joint": joint_name,
        "object": mesh_obj.name,
        "axis": axis,
        "pivot": round(float(pivot_t), 5),
        "band_verts": int(band_verts.size),
        "cross_section_loops": int(cross_section_loops),
        "quad_ratio": round(float(quad_ratio), 4),
        "poles_in_band": int(poles_in_band),
        "bend_90_volume_ratio": round(float(bend_90_volume_ratio), 4),
        "ring_tilt_deg_mean": round(float(np.mean(ring_tilts_deg)) if ring_tilts_deg else 0.0, 4),
        "ring_tilt_deg_max": round(float(np.max(ring_tilts_deg)) if ring_tilts_deg else 0.0, 4),
    }


def _measure_tube_ring_tilt(mesh_obj, x_range: tuple[float, float] | None = None, z_range: tuple[float, float] | None = None) -> dict:
    """Measure horizontal ring tilt angles across all structured tube rings in ``mesh_obj``."""
    vg_pre = mesh_obj.vertex_groups.get(VG_UV_PREUNWRAPPED)
    if vg_pre is None:
        return {"ring_tilt_deg_mean": 0.0, "ring_tilt_deg_max": 0.0, "rings_checked": 0}
    pre_idx = vg_pre.index
    me = mesh_obj.data
    mat = np.array(mesh_obj.matrix_world, dtype=np.float64)
    # Exclude hand/finger verts if present on body_skin
    hand_vgs = {
        mesh_obj.vertex_groups[vn].index
        for vn in (VG_HAND_WRIST, VG_HAND_PALM, VG_FINGER_THUMB, VG_FINGER_INDEX, VG_FINGER_MIDDLE, VG_FINGER_RING, VG_FINGER_PINKY)
        if vn in mesh_obj.vertex_groups
    }
    pts: list[np.ndarray] = []
    for v in me.vertices:
        gids = {g.group for g in v.groups}
        if pre_idx not in gids or (gids & hand_vgs):
            continue
        wco = (mat @ Vector(v.co[:]).to_4d())[:3]
        if x_range is not None and not (x_range[0] <= wco[0] <= x_range[1]):
            continue
        if z_range is not None and not (z_range[0] <= wco[2] <= z_range[1]):
            continue
        pts.append(np.array(wco, dtype=np.float64))
    if len(pts) < 16:
        return {"ring_tilt_deg_mean": 0.0, "ring_tilt_deg_max": 0.0, "rings_checked": 0}

    arr_all = np.asarray(pts, dtype=np.float64)
    # Cluster left (-X) and right (+X) limbs separately so matching Z heights don't cross-merge
    tilts: list[float] = []
    for side_mask in (arr_all[:, 0] < 0.0, arr_all[:, 0] >= 0.0):
        arr = arr_all[side_mask]
        if arr.shape[0] < 12:
            continue
        arr = arr[np.argsort(arr[:, 2])]
        clusters: list[list[np.ndarray]] = []
        for p in arr:
            if not clusters or (p[2] - clusters[-1][-1][2]) > 0.0008:
                clusters.append([p])
            else:
                clusters[-1].append(p)
        for cl in clusters:
            if len(cl) < 12:
                continue
            c_arr = np.asarray(cl, dtype=np.float64)
            c_xy = np.mean(c_arr[:, :2], axis=0)
            diam = max(2.0 * float(np.mean(np.linalg.norm(c_arr[:, :2] - c_xy, axis=1))), 1e-4)
            z_sp = float(np.max(c_arr[:, 2]) - np.min(c_arr[:, 2]))
            tilts.append(math.degrees(math.atan2(z_sp, diam)))

    return {
        "ring_tilt_deg_mean": round(float(np.mean(tilts)) if tilts else 0.0, 4),
        "ring_tilt_deg_max": round(float(np.max(tilts)) if tilts else 0.0, 4),
        "rings_checked": len(tilts),
    }


def _audit_hands_and_boots(body_obj, shoes_obj, z_min: float, ch: float) -> tuple[dict, dict, list[str]]:
    """Audit V3 hand (5-finger loops, quad_ratio, fist volume) and boot quad ratios."""
    hands_out: dict[str, dict] = {}
    boots_out: dict[str, dict] = {}
    warnings: list[str] = []

    if body_obj is not None:
        me = body_obj.data
        hand_vg_names = (
            VG_HAND_WRIST, VG_HAND_PALM,
            VG_FINGER_THUMB, VG_FINGER_INDEX, VG_FINGER_MIDDLE, VG_FINGER_RING, VG_FINGER_PINKY,
        )
        all_hand_verts: set[int] = set()
        for vn in hand_vg_names:
            vg = body_obj.vertex_groups.get(vn)
            if vg is not None:
                gi = vg.index
                all_hand_verts |= {i for i, v in enumerate(me.vertices) if any(g.group == gi for g in v.groups)}

        if all_hand_verts:
            for side, cond in (("l", lambda x: x < 0.0), ("r", lambda x: x > 0.0)):
                side_verts = {vi for vi in all_hand_verts if cond(me.vertices[vi].co.x)}
                if not side_verts:
                    continue
                side_polys = [p for p in me.polygons if all(int(vi) in side_verts for vi in p.vertices)]
                quad_c = sum(1 for p in side_polys if len(p.vertices) == 4)
                qr = round(quad_c / max(len(side_polys), 1), 4)

                # Count cross-section loops per finger by clustering along finger principal axis
                finger_loops: dict[str, int] = {}
                for fname, fvg in (
                    ("thumb", VG_FINGER_THUMB),
                    ("index", VG_FINGER_INDEX),
                    ("middle", VG_FINGER_MIDDLE),
                    ("ring", VG_FINGER_RING),
                    ("pinky", VG_FINGER_PINKY),
                ):
                    vg = body_obj.vertex_groups.get(fvg)
                    if vg is None:
                        finger_loops[fname] = 0
                        continue
                    gi = vg.index
                    f_verts = [vi for vi in side_verts if any(g.group == gi for g in me.vertices[vi].groups)]
                    if len(f_verts) < 8:
                        finger_loops[fname] = 0
                        continue
                    pts_f = np.array([me.vertices[vi].co[:] for vi in f_verts], dtype=np.float64)
                    # PCA principal axis along finger length
                    centered = pts_f - np.mean(pts_f, axis=0)
                    _, _, vt = np.linalg.svd(centered, full_matrices=False)
                    proj = np.sort(centered @ vt[0])
                    clusters_f: list[list[float]] = []
                    for p in proj:
                        if not clusters_f or (p - clusters_f[-1][-1]) > 0.0012:
                            clusters_f.append([float(p)])
                        else:
                            clusters_f[-1].append(float(p))
                    finger_loops[fname] = sum(1 for cl in clusters_f if len(cl) >= 6)

                # Fist curl test volume ratio if hand_fist_test shape key exists
                fist_ratio = 1.0
                if me.shape_keys and me.shape_keys.key_blocks.get("hand_fist_test"):
                    basis = me.shape_keys.key_blocks[0]
                    fist = me.shape_keys.key_blocks["hand_fist_test"]
                    b_pts = np.array([basis.data[i].co[:] for i in side_verts], dtype=np.float64)
                    f_pts = np.array([fist.data[i].co[:] for i in side_verts], dtype=np.float64)
                    # Mean edge length preservation in fingers
                    edge_ratios = []
                    for p in side_polys[:80]:
                        v0, v1 = p.vertices[0], p.vertices[1]
                        l0 = float(np.linalg.norm(basis.data[v0].co - basis.data[v1].co))
                        l1 = float(np.linalg.norm(fist.data[v0].co - fist.data[v1].co))
                        if l0 > 1e-6:
                            edge_ratios.append(l1 / l0)
                    if edge_ratios:
                        fist_ratio = round(float(np.median(edge_ratios)), 4)

                hands_out[f"hand_{side}"] = {
                    "verts": len(side_verts),
                    "faces": len(side_polys),
                    "quad_ratio": qr,
                    "finger_joint_loops": finger_loops,
                    "min_finger_loops": min(finger_loops.values()) if finger_loops else 0,
                    "hand_fist_volume_ratio": fist_ratio,
                }
                if qr < 0.99:
                    warnings.append(f"hand_{side} quad_ratio={qr} (< 0.99).")
                if min(finger_loops.values()) < 3:
                    warnings.append(f"hand_{side} min_finger_loops={min(finger_loops.values())} (< 3).")

    if shoes_obj is not None:
        me_s = shoes_obj.data
        for side, cond in (("l", lambda x: x < 0.0), ("r", lambda x: x > 0.0)):
            # Inspect lower boot main region (excluding small front ribbon if CLEAN_QUAD)
            vg_pre = shoes_obj.vertex_groups.get(VG_UV_PREUNWRAPPED)
            pre_set = (
                {i for i, v in enumerate(me_s.vertices) if any(g.group == vg_pre.index for g in v.groups)}
                if vg_pre is not None
                else set()
            )
            boot_polys = [
                p
                for p in me_s.polygons
                if cond(p.center.x)
                and p.center.z <= z_min + 0.138 * ch
                and (not pre_set or all(int(vi) in pre_set for vi in p.vertices))
            ]
            if not boot_polys:
                boot_polys = [p for p in me_s.polygons if cond(p.center.x) and p.center.z <= z_min + 0.138 * ch]
            if boot_polys:
                q_c = sum(1 for p in boot_polys if len(p.vertices) == 4)
                qr = round(q_c / len(boot_polys), 4)
                boots_out[f"boot_{side}"] = {
                    "faces": len(boot_polys),
                    "quad_count": q_c,
                    "quad_ratio": qr,
                }
                if qr < 0.85:
                    warnings.append(f"boot_{side} quad_ratio={qr} (< 0.85).")

    return hands_out, boots_out, warnings


def _extract_joint_meta_info(mesh_obj) -> tuple[list[dict], dict[str, dict], float]:
    """Read ``lida_joint_rings`` metadata list, diamond lookup, and max density contrast from ``mesh_obj``."""
    if mesh_obj is None or "lida_joint_rings" not in mesh_obj:
        return [], {}, 1.0
    try:
        jmeta = json.loads(mesh_obj["lida_joint_rings"])
    except Exception:
        return [], {}, 1.0
    if isinstance(jmeta, dict):
        jmeta = [jmeta]
    if not isinstance(jmeta, list):
        return [], {}, 1.0

    dia_lookup: dict[str, dict] = {}
    contrasts: list[float] = []
    for jm in jmeta:
        if not isinstance(jm, dict):
            continue
        sh_m = float(jm.get("shaft_step_median") or 0.0)
        jt_m = float(jm.get("joint_step_median") or 0.0)
        if sh_m > 1e-6 and jt_m > 1e-6:
            contrasts.append(sh_m / jt_m)
        for dj in jm.get("diamond_joints") or ():
            if isinstance(dj, dict) and "t_center" in dj:
                key = str(dj.get("joint") or f"{jm.get('axis', '')}:{dj['t_center']}")
                dia_lookup[key] = dict(dj)
    return jmeta, dia_lookup, round(max(contrasts) if contrasts else 1.0, 3)


def audit_joint_topology(retopo_objects, source_objects=None) -> dict:
    """Audit structured joint quad loops, diamond topology, torso waist/hip, leg/sock ring tilt, hands, and boots."""
    if isinstance(retopo_objects, dict):
        objs = [o for o in retopo_objects.values() if o is not None and o.type == "MESH"]
    else:
        objs = [o for o in retopo_objects if o is not None and o.type == "MESH"]

    by_cat: dict[str, object] = {}
    for o in objs:
        cat = o.get("lida_category")
        if not cat:
            low = o.name.lower()
            for k in ("face", "body_skin", "clothes", "hair", "shoes_socks", "accessories"):
                if k in low:
                    cat = k
                    break
        if cat:
            by_cat[str(cat)] = o

    joints_out: dict[str, dict] = {}
    warnings: list[str] = []

    body_obj = by_cat.get("body_skin")
    clothes_obj = by_cat.get("clothes")
    shoes_obj = by_cat.get("shoes_socks")

    all_zs: list[float] = []
    for o in objs:
        for c in o.bound_box:
            all_zs.append((o.matrix_world @ Vector(c)).z)
    z_min = min(all_zs) if all_zs else 0.0
    z_max = max(all_zs) if all_zs else 1.0
    ch = max(z_max - z_min, 0.1)

    body_meta, _, body_contrast = _extract_joint_meta_info(body_obj)
    clothes_meta, _, clothes_contrast = _extract_joint_meta_info(clothes_obj)
    shoes_meta, _, shoes_contrast = _extract_joint_meta_info(shoes_obj)

    def _has_meta_diamond(meta_list: list[dict], axis_k: str, target_t: float, tol: float, named: str | None = None) -> tuple[bool, float]:
        best_c = 1.0
        has_d = False
        for jm in meta_list:
            sh_m = float(jm.get("shaft_step_median") or 0.0)
            jt_m = float(jm.get("joint_step_median") or 0.0)
            if jm.get("axis") == axis_k and sh_m > 1e-6 and jt_m > 1e-6:
                best_c = max(best_c, sh_m / jt_m)
            for dj in jm.get("diamond_joints") or ():
                if not isinstance(dj, dict):
                    continue
                if named and dj.get("joint") == named:
                    has_d = True
                elif jm.get("axis") == axis_k and abs(float(dj.get("t_center", 1e9)) - target_t) <= tol:
                    has_d = True
        return has_d, round(best_c, 3)

    # Resolve real knee pivot Z from body_obj joint metadata
    knee_z_l = z_min + 0.315 * ch
    knee_z_r = z_min + 0.315 * ch
    for jm in body_meta:
        if jm.get("axis") == "Z" and jm.get("joint_targets"):
            jt = float(jm["joint_targets"][0])
            if z_min + 0.22 * ch <= jt <= z_min + 0.40 * ch:
                knee_z_l = jt
                knee_z_r = jt

    if body_obj is not None:
        j_neck = _evaluate_joint_band(
            body_obj, "neck", "Z", pivot_t=z_min + 0.776 * ch, band_half=0.022 * ch,
            x_range=(-0.05 * ch, 0.05 * ch), bend_axis_vec=(1.0, 0.0, 0.0),
        )
        if j_neck:
            j_neck["has_diamond_topology"] = False
            j_neck["density_contrast"] = 1.0
            joints_out["neck"] = j_neck

        for jname, kz, xr in (
            ("knee_l", knee_z_l, (-0.14 * ch, -0.002 * ch)),
            ("knee_r", knee_z_r, (0.002 * ch, 0.14 * ch)),
        ):
            jk = _evaluate_joint_band(
                body_obj, jname, "Z", pivot_t=kz, band_half=0.032 * ch,
                x_range=xr, bend_axis_vec=(1.0, 0.0, 0.0),
            )
            if jk:
                hd, dc = _has_meta_diamond(body_meta, "Z", kz, 0.032 * ch)
                jk["has_diamond_topology"] = bool(hd or jk.get("poles_in_band", 0) >= 2)
                jk["density_contrast"] = dc
                joints_out[jname] = jk

    arm_host = clothes_obj if clothes_obj is not None else body_obj
    if arm_host is not None:
        arm_z = (z_min + 0.65 * ch, z_min + 0.81 * ch)
        for side, sign in (("l", -1.0), ("r", 1.0)):
            xr_side = (-0.45 * ch, -0.08 * ch) if sign < 0 else (0.08 * ch, 0.45 * ch)
            for jbase, x_off in (("shoulder", 0.122 * ch), ("elbow", 0.205 * ch), ("wrist", 0.290 * ch)):
                piv = sign * x_off
                bh_a = 0.034 * ch if jbase in ("shoulder", "elbow") else 0.026 * ch
                ja = _evaluate_joint_band(
                    arm_host, f"{jbase}_{side}", "X", pivot_t=piv, band_half=bh_a,
                    x_range=xr_side, z_range=arm_z, bend_axis_vec=(0.0, 0.0, 1.0),
                )
                if ja:
                    hd, dc = _has_meta_diamond(clothes_meta, "X", piv, 0.030 * ch)
                    ja["has_diamond_topology"] = bool(hd or ja.get("poles_in_band", 0) >= 2)
                    ja["density_contrast"] = dc
                    joints_out[f"{jbase}_{side}"] = ja

    torso_sleeves_stitched = False
    if clothes_obj is not None:
        torso_sleeves_stitched = bool(clothes_obj.get("lida_stitched_armholes", False))
        # Torso waist and hip bands
        waist_z = z_min + 0.611 * ch
        hip_z = z_min + 0.513 * ch
        for jm in clothes_meta:
            if jm.get("part") == "torso" and jm.get("joint_targets") and len(jm["joint_targets"]) >= 2:
                hip_z = float(jm["joint_targets"][0])
                waist_z = float(jm["joint_targets"][1])
                break
        for jname, tz, xr_t in (
            ("waist", waist_z, (-0.14 * ch, 0.14 * ch)),
            ("hip", hip_z, (-0.16 * ch, 0.16 * ch)),
        ):
            jt_info = _evaluate_joint_band(
                clothes_obj, jname, "Z", pivot_t=tz, band_half=0.030 * ch,
                x_range=xr_t, bend_axis_vec=(1.0, 0.0, 0.0),
            )
            if jt_info:
                hd, _ = _has_meta_diamond(clothes_meta, "Z", tz, 0.030 * ch, named=jname)
                jt_info["has_diamond_topology"] = bool(hd or jt_info.get("poles_in_band", 0) >= 2)
                jt_info["density_contrast"] = clothes_contrast
                joints_out[jname] = jt_info

    if shoes_obj is not None:
        ankle_z_l = z_min + 0.155 * ch
        ankle_z_r = z_min + 0.155 * ch
        ankle_bh = 0.024 * ch
        for jm in shoes_meta:
            if jm.get("part") == "boot_l" and jm.get("joint_targets"):
                ankle_z_l = float(jm["joint_targets"][0])
                ankle_bh = 0.036 * ch
            elif jm.get("part") == "boot_r" and jm.get("joint_targets"):
                ankle_z_r = float(jm["joint_targets"][0])
                ankle_bh = 0.036 * ch
        for jname, az, xr in (("ankle_l", ankle_z_l, (-0.14 * ch, -0.01 * ch)), ("ankle_r", ankle_z_r, (0.01 * ch, 0.14 * ch))):
            ja = _evaluate_joint_band(
                shoes_obj, jname, "Z", pivot_t=az, band_half=ankle_bh,
                x_range=xr, bend_axis_vec=(1.0, 0.0, 0.0),
            )
            if ja:
                hd, _ = _has_meta_diamond(shoes_meta, "Z", az, 0.038 * ch, named=jname)
                ja["has_diamond_topology"] = bool(hd or ja.get("poles_in_band", 0) >= 2)
                ja["density_contrast"] = shoes_contrast
                joints_out[jname] = ja

    for jname, info in joints_out.items():
        if info["cross_section_loops"] < 3:
            warnings.append(f"Joint '{jname}' has only {info['cross_section_loops']} cross-section loops (< 3).")
        if info["quad_ratio"] < 0.90:
            warnings.append(f"Joint '{jname}' quad_ratio={info['quad_ratio']} (< 0.90).")
        if info["bend_90_volume_ratio"] < 0.70:
            warnings.append(f"Joint '{jname}' bend_90_volume_ratio={info['bend_90_volume_ratio']} (< 0.70).")

    # Measure leg & sock horizontal ring tilts (sock_tilt measured above boot cuff Z > 0.136*ch)
    leg_tilt = _measure_tube_ring_tilt(body_obj, z_range=(z_min + 0.18 * ch, z_min + 0.67 * ch)) if body_obj else {"ring_tilt_deg_mean": 0.0, "ring_tilt_deg_max": 0.0, "rings_checked": 0}
    sock_tilt = _measure_tube_ring_tilt(shoes_obj, z_range=(z_min + 0.136 * ch, z_min + 0.22 * ch)) if shoes_obj else {"ring_tilt_deg_mean": 0.0, "ring_tilt_deg_max": 0.0, "rings_checked": 0}
    ring_tilt_deg_mean = max(leg_tilt["ring_tilt_deg_mean"], sock_tilt["ring_tilt_deg_mean"])
    ring_tilt_deg_max = max(leg_tilt["ring_tilt_deg_max"], sock_tilt["ring_tilt_deg_max"])
    if ring_tilt_deg_mean >= 2.0 or ring_tilt_deg_max >= 6.0:
        warnings.append(f"Tube ring tilt too high (mean={ring_tilt_deg_mean} deg, max={ring_tilt_deg_max} deg).")

    hands_audit, boots_audit, hb_warnings = _audit_hands_and_boots(body_obj, shoes_obj, z_min, ch)
    warnings.extend(hb_warnings)

    diamond_joints_present = sorted(jname for jname, info in joints_out.items() if info.get("has_diamond_topology"))
    clothes_quad_ratio = None
    if clothes_obj is not None and len(clothes_obj.data.polygons) > 0:
        cq = sum(1 for p in clothes_obj.data.polygons if len(p.vertices) == 4)
        clothes_quad_ratio = round(cq / len(clothes_obj.data.polygons), 4)

    unverified = [
        "Fingernails, per-finger fine weight balancing, and complex decorative boot bows remain outside automated templates.",
    ]
    status = "warning" if warnings else "ok"
    return make_report(
        "lida_retopo_bake.joint_audit.v5",
        status=status,
        warnings=warnings,
        unverified=unverified,
        joints=joints_out,
        joint_count=len(joints_out),
        diamond_joints_present=diamond_joints_present,
        torso_sleeves_stitched=torso_sleeves_stitched,
        clothes_quad_ratio=clothes_quad_ratio,
        leg_ring_tilt=leg_tilt,
        sock_ring_tilt=sock_tilt,
        ring_tilt_deg_mean=ring_tilt_deg_mean,
        ring_tilt_deg_max=ring_tilt_deg_max,
        hands=hands_audit,
        boots=boots_audit,
    )


__all__ = [
    "detect_knee_fraction",
    "build_structured_limb_tube",
    "build_structured_torso_mesh",
    "stitch_torso_and_sleeves",
    "build_structured_boot_mesh",
    "audit_joint_topology",
]
