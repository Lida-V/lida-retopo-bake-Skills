# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""Parametric 100%-quad 5-finger anime hand template, landmark estimation, fitting, and curl test."""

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


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_VG_MAP = {
    "thumb": VG_FINGER_THUMB,
    "index": VG_FINGER_INDEX,
    "middle": VG_FINGER_MIDDLE,
    "ring": VG_FINGER_RING,
    "pinky": VG_FINGER_PINKY,
}


def _collect_world_verts(mesh_objects: list) -> np.ndarray:
    """Gather world-space vertex positions from ``mesh_objects``."""
    pts: list[np.ndarray] = []
    for obj in mesh_objects:
        if obj is None or obj.type != "MESH" or len(obj.data.vertices) == 0:
            continue
        mat = np.array(obj.matrix_world, dtype=np.float64)
        local = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)
        hom = np.concatenate([local, np.ones((len(local), 1), dtype=np.float64)], axis=1)
        pts.append((hom @ mat.T)[:, :3])
    return np.vstack(pts) if pts else np.zeros((0, 3), dtype=np.float64)


def estimate_hand_landmarks(hand_objects: list, side: str = "r") -> dict:
    """Estimate wrist, palm bounds, and 5 finger bases/tips/radii from ``hand_objects``."""
    verts = _collect_world_verts([o for o in hand_objects if o is not None])
    if verts.shape[0] == 0:
        raise ValueError("estimate_hand_landmarks requires at least one non-empty hand mesh.")

    side_key = "l" if str(side).lower().startswith("l") else "r"
    sign_x = -1.0 if side_key == "l" else 1.0

    # Restrict distal extent to the main hand cluster (ignore narrow inner sleeve cuffs if merged)
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    raw_wrist = float(mx[0] if side_key == "l" else mn[0])
    x_tip_max = float(mn[0] if side_key == "l" else mx[0])
    raw_len = max(abs(x_tip_max - raw_wrist), 0.04)
    # Trim the innermost sparse 8% sleeve tuck so wrist starts inside the solid sleeve cuff without hollow open gaps
    x_wrist = raw_wrist + sign_x * 0.08 * raw_len
    hand_len = max(abs(x_tip_max - x_wrist), 0.04)

    y_min, y_max = float(mn[1]), float(mx[1])
    z_min, z_max = float(mn[2]), float(mx[2])
    y_mid = 0.5 * (y_min + y_max)
    z_mid = 0.5 * (z_min + z_max)

    # Measure wrist Y/Z span around x_wrist
    wrist_mask = np.abs(verts[:, 0] - x_wrist) <= 0.14 * hand_len
    if np.sum(wrist_mask) >= 4:
        w_pts = verts[wrist_mask]
        wy_lo, wy_hi = float(np.percentile(w_pts[:, 1], 5.0)), float(np.percentile(w_pts[:, 1], 95.0))
        wz_lo, wz_hi = float(np.percentile(w_pts[:, 2], 5.0)), float(np.percentile(w_pts[:, 2], 95.0))
        wrist_y_center = 0.5 * (wy_lo + wy_hi)
        wrist_z_center = 0.5 * (wz_lo + wz_hi)
        wrist_half_y = max(0.011, 0.48 * (wy_hi - wy_lo))
        wrist_half_z = max(0.0065, min(0.013, 0.48 * (wz_hi - wz_lo)))
    else:
        wrist_y_center = y_mid
        wrist_z_center = z_mid
        wrist_half_y = 0.018
        wrist_half_z = 0.009

    # Estimate palm center & knuckle line at ~68% from wrist to tip (where fingers actually separate)
    x_knuckle = x_wrist + sign_x * 0.68 * hand_len
    palm_mask = (np.abs(verts[:, 0] - (x_wrist + sign_x * 0.45 * hand_len)) <= 0.20 * hand_len)
    if np.sum(palm_mask) >= 6:
        p_pts = verts[palm_mask]
        palm_y_min = float(np.percentile(p_pts[:, 1], 4.0))
        palm_y_max = float(np.percentile(p_pts[:, 1], 96.0))
        palm_z_min = float(np.percentile(p_pts[:, 2], 8.0))
        palm_z_max = float(np.percentile(p_pts[:, 2], 85.0))
        palm_z_center = float(np.median(p_pts[:, 2]))
    else:
        palm_y_min, palm_y_max = y_min * 0.75, y_max * 0.75
        palm_z_min, palm_z_max = z_min + 0.1 * (z_max - z_min), z_max - 0.1 * (z_max - z_min)
        palm_z_center = z_mid

    palm_y_center = 0.5 * (palm_y_min + palm_y_max)
    palm_half_w = max(0.016, 0.5 * (palm_y_max - palm_y_min))
    palm_half_t = max(0.0060, min(0.010, 0.46 * (palm_z_max - palm_z_min)))

    # Probe actual 5 finger tips from distal X-peaks along Y without artificial spread shift
    distal_mask = (verts[:, 0] - x_wrist) * sign_x >= 0.52 * hand_len
    distal_pts = verts[distal_mask] if np.sum(distal_mask) >= 12 else verts

    def _probe_finger(y_lo: float, y_hi: float, default_len_frac: float, default_y: float, default_z: float):
        sub = distal_pts[(distal_pts[:, 1] >= y_lo) & (distal_pts[:, 1] <= y_hi)]
        if sub.shape[0] >= 2:
            idx_max = int(np.argmax((sub[:, 0] - x_wrist) * sign_x))
            tip_x = float(sub[idx_max, 0])
            near_tip = sub[np.abs(sub[:, 0] - tip_x) <= 0.008]
            tip_y = float(np.median(near_tip[:, 1]))
            # Estimate local shaft Z center slightly proximal to tip for cleaner alignment
            shaft_sub = sub[(sub[:, 0] - x_wrist) * sign_x >= 0.65 * (tip_x - x_wrist) * sign_x]
            tip_z = float(0.5 * (np.percentile(shaft_sub[:, 2], 15.0) + np.percentile(shaft_sub[:, 2], 85.0))) if shaft_sub.shape[0] >= 4 else float(np.median(near_tip[:, 2]))
            return tip_x, tip_y, tip_z
        return x_wrist + sign_x * default_len_frac * hand_len, default_y, default_z

    y_span = max(y_max - y_min, 0.04)
    # 1. Probe thumb on -Y margin
    tx_th, ty_th, tz_th = _probe_finger(y_min - 0.004, y_min + 0.24 * y_span, 0.80, y_min + 0.006, palm_z_center - 0.001)
    # 2. Split the 4-finger span above thumb valley [y_four_lo .. y_max] so index..pinky track true peaks!
    y_four_lo = max(ty_th + 0.014, y_min + 0.24 * y_span)
    four_span = max(y_max - y_four_lo, 0.036)
    tx_in, ty_in, tz_in = _probe_finger(y_four_lo - 0.002, y_four_lo + 0.29 * four_span, 0.96, y_four_lo + 0.14 * four_span, palm_z_center)
    tx_mi, ty_mi, tz_mi = _probe_finger(y_four_lo + 0.27 * four_span, y_four_lo + 0.55 * four_span, 1.00, y_four_lo + 0.42 * four_span, palm_z_center)
    tx_ri, ty_ri, tz_ri = _probe_finger(y_four_lo + 0.53 * four_span, y_four_lo + 0.78 * four_span, 0.95, y_four_lo + 0.66 * four_span, palm_z_center)
    tx_pi, ty_pi, tz_pi = _probe_finger(y_four_lo + 0.76 * four_span, y_max + 0.004, 0.85, y_max - 0.005, palm_z_center - 0.001)

    # Compute realistic radii and enforce only strict non-overlapping ordering
    r_in = max(0.0042, min(0.0062, 0.56 * palm_half_t))
    r_mi = max(0.0044, min(0.0064, 0.58 * palm_half_t))
    r_ri = max(0.0041, min(0.0060, 0.54 * palm_half_t))
    r_pi = max(0.0038, min(0.0055, 0.50 * palm_half_t))
    r_th = max(0.0048, min(0.0072, 0.64 * palm_half_t))

    y_fingers = [ty_in, ty_mi, ty_ri, ty_pi]
    r_list = [r_in, r_mi, r_ri, r_pi]
    for k in range(1, 4):
        need_sep = r_list[k - 1] + r_list[k] + 0.0022
        if y_fingers[k] < y_fingers[k - 1] + need_sep:
            y_fingers[k] = y_fingers[k - 1] + need_sep
    # Pull back slightly if pinky pushed past y_max - r_pi
    if y_fingers[3] > y_max - r_pi:
        excess = y_fingers[3] - (y_max - r_pi)
        y_fingers = [yf - 0.5 * excess for yf in y_fingers]
        for k in range(1, 4):
            need_sep = r_list[k - 1] + r_list[k] + 0.0020
            if y_fingers[k] < y_fingers[k - 1] + need_sep:
                y_fingers[k] = y_fingers[k - 1] + need_sep
    ty_th = min(ty_th, y_fingers[0] - (r_th + r_in + 0.004))

    fingers = {
        "thumb": {
            "base": [round(x_wrist + sign_x * 0.42 * hand_len, 6), round(min(palm_y_min, y_fingers[0] - 0.014), 6), round(0.5 * (wrist_z_center + tz_th), 6)],
            "tip": [round(tx_th, 6), round(ty_th, 6), round(tz_th, 6)],
            "radius": round(r_th, 6),
        },
        "index": {
            "base": [round(x_knuckle, 6), round(y_fingers[0], 6), round(0.5 * (palm_z_center + tz_in), 6)],
            "tip": [round(tx_in, 6), round(y_fingers[0], 6), round(tz_in, 6)],
            "radius": round(r_in, 6),
        },
        "middle": {
            "base": [round(x_knuckle + sign_x * 0.015 * hand_len, 6), round(y_fingers[1], 6), round(0.5 * (palm_z_center + tz_mi), 6)],
            "tip": [round(tx_mi, 6), round(y_fingers[1], 6), round(tz_mi, 6)],
            "radius": round(r_mi, 6),
        },
        "ring": {
            "base": [round(x_knuckle, 6), round(y_fingers[2], 6), round(0.5 * (palm_z_center + tz_ri), 6)],
            "tip": [round(tx_ri, 6), round(y_fingers[2], 6), round(tz_ri, 6)],
            "radius": round(r_ri, 6),
        },
        "pinky": {
            "base": [round(x_knuckle - sign_x * 0.025 * hand_len, 6), round(y_fingers[3], 6), round(0.5 * (palm_z_center + tz_pi), 6)],
            "tip": [round(tx_pi, 6), round(y_fingers[3], 6), round(tz_pi, 6)],
            "radius": round(r_pi, 6),
        },
    }

    return {
        "side": side_key,
        "sign_x": sign_x,
        "wrist_x": round(x_wrist, 6),
        "knuckle_x": round(x_knuckle, 6),
        "tip_max_x": round(x_tip_max, 6),
        "hand_length": round(hand_len, 6),
        "wrist_center": [round(x_wrist, 6), round(wrist_y_center, 6), round(wrist_z_center, 6)],
        "wrist_half_y": round(wrist_half_y, 6),
        "wrist_half_z": round(wrist_half_z, 6),
        "palm_center": [round(0.5 * (x_wrist + x_knuckle), 6), round(palm_y_center, 6), round(palm_z_center, 6)],
        "palm_half_w": round(palm_half_w, 6),
        "palm_half_t": round(palm_half_t, 6),
        "fingers": fingers,
        "bbox_min": [round(float(v), 6) for v in mn],
        "bbox_max": [round(float(v), 6) for v in mx],
    }


def build_parametric_anime_hand(
    landmarks: dict,
    side: str = "r",
    name: str = "Retopo_Hand_R",
    collection=None,
) -> tuple[object, dict]:
    """Build a single closed-manifold 100%-quad 5-finger hand with MP/PIP/DIP joint loops and 2-island UV."""
    side_key = "l" if str(side).lower().startswith("l") else "r"
    sign_x = float(landmarks.get("sign_x", -1.0 if side_key == "l" else 1.0))

    x_wrist = float(landmarks["wrist_x"])
    x_knuckle = float(landmarks["knuckle_x"])
    hand_len = float(landmarks["hand_length"])
    wc = Vector(landmarks["wrist_center"])
    w_hy = float(landmarks["wrist_half_y"])
    w_hz = float(landmarks["wrist_half_z"])
    pc = Vector(landmarks["palm_center"])
    p_hw = float(landmarks["palm_half_w"])
    p_ht = float(landmarks["palm_half_t"])
    fingers_lm = landmarks["fingers"]

    # Wrist starts at x_wrist and bridges forward to palm_start_x so hand stays strictly within [x_wrist, tip_max_x]
    wrist_len = min(0.14 * hand_len, 0.28 * abs(x_knuckle - x_wrist))
    x_palm_start = x_wrist + sign_x * wrist_len

    # Palm grid dimensions: 11 cols across Y (4 finger slots of width 2 + 3 web bridges of width 1),
    # 4 rows along X (r=0 palm/wrist border .. r=4 knuckle line), 3 Z levels (0=palmar, 1=mid-seam, 2=dorsal).
    nx_palm = 4
    ny_palm = 11

    # Y & smooth arched X knuckle column positions aligned to the 4 finger sockets:
    # c=0..2 Index, 2..3 Web1, 3..5 Middle, 5..6 Web2, 6..8 Ring, 8..9 Web3, 9..11 Pinky
    f_slots = [("index", 0), ("middle", 3), ("ring", 6), ("pinky", 9)]
    knuckle_x_offsets = {
        "index": -0.004 * hand_len,
        "middle": 0.010 * hand_len,
        "ring": 0.0,
        "pinky": -0.014 * hand_len,
    }
    col_y_knuckle = [0.0] * (ny_palm + 1)
    col_x_knuckle = [x_knuckle] * (ny_palm + 1)
    for fname, c0 in f_slots:
        fx = x_knuckle + sign_x * knuckle_x_offsets[fname]
        fy = float(fingers_lm[fname]["base"][1])
        fr = float(fingers_lm[fname]["radius"])
        col_y_knuckle[c0] = fy - fr
        col_y_knuckle[c0 + 1] = fy
        col_y_knuckle[c0 + 2] = fy + fr
        col_x_knuckle[c0] = fx
        col_x_knuckle[c0 + 1] = fx
        col_x_knuckle[c0 + 2] = fx
    # Enforce monotonic column order
    for c in range(1, ny_palm + 1):
        if col_y_knuckle[c] <= col_y_knuckle[c - 1] + 0.0012:
            col_y_knuckle[c] = col_y_knuckle[c - 1] + 0.0012

    bm = bmesh.new()
    vg_sets: dict[str, set] = {
        VG_HAND_WRIST: set(),
        VG_HAND_PALM: set(),
        VG_FINGER_THUMB: set(),
        VG_FINGER_INDEX: set(),
        VG_FINGER_MIDDLE: set(),
        VG_FINGER_RING: set(),
        VG_FINGER_PINKY: set(),
        VG_UV_PREUNWRAPPED: set(),
    }
    # Classify every face into dorsal (+Z island) vs palmar (-Z island) for 2-sheet UV
    face_island: dict[bmesh.types.BMFace, str] = {}

    def _reg(v: bmesh.types.BMVert, vg_name: str) -> bmesh.types.BMVert:
        vg_sets[vg_name].add(v)
        vg_sets[VG_UV_PREUNWRAPPED].add(v)
        return v

    # Create palm perimeter & top/bottom skin vertices p_vert[(r, c, z_lvl)]
    # Arched knuckle line + thenar eminence cushion + smooth angled thumb socket
    palm_x_span = abs(x_knuckle - x_palm_start)
    p_vert: dict[tuple[int, int, int], bmesh.types.BMVert] = {}
    for r in range(nx_palm + 1):
        u_r = r / nx_palm
        hy_r = (1.0 - u_r) * w_hy + u_r * (0.5 * (col_y_knuckle[-1] - col_y_knuckle[0]))
        cy_r = (1.0 - u_r) * wc.y + u_r * (0.5 * (col_y_knuckle[-1] + col_y_knuckle[0]))
        hz_r = (1.0 - u_r) * w_hz + u_r * p_ht
        cz_r = (1.0 - u_r) * wc.z + u_r * pc.z

        for c in range(ny_palm + 1):
            x_r = x_palm_start + u_r * (col_x_knuckle[c] - x_palm_start)
            y_kn = col_y_knuckle[c]
            y_wr = cy_r + ((c / ny_palm) * 2.0 - 1.0) * hy_r
            y_p = (1.0 - u_r) * y_wr + u_r * y_kn
            # Soft rounded organic arch across palm (plump top/bottom, rounded outer side edges)
            s_y = (c / ny_palm) * 2.0 - 1.0
            arch = 0.35 + 0.65 * math.sqrt(max(0.0, 1.0 - s_y * s_y))
            z_levels = [0, 2]
            if c == ny_palm or (c == 0 and r != 2) or (r == nx_palm and c in (2, 3, 5, 6, 8, 9)):
                z_levels = [0, 1, 2]
            for zl in z_levels:
                z_off = (zl - 1.0) * hz_r * arch
                # Thenar eminence cushion under thumb/index base on palmar side (zl == 0)
                if zl == 0 and r in (1, 2, 3) and c <= 2:
                    thenar_f = (1.0 if r == 2 else 0.7) * (1.0 - 0.35 * c)
                    z_off -= 0.22 * hz_r * thenar_f
                # Smooth forward-angled thumb socket without inward pinch + gentle pinky edge bulge
                x_adj = 0.0
                y_bulge = 0.0
                if c == 0:
                    if r == 1:
                        x_adj = -sign_x * 0.02 * palm_x_span
                        y_bulge = -0.18 * hz_r
                    elif r == 2 and zl == 1:
                        y_bulge = -0.18 * hz_r
                    elif r == 3:
                        x_adj = sign_x * 0.02 * palm_x_span
                        y_bulge = -0.06 * hz_r
                    elif zl == 1:
                        y_bulge = -0.18 * hz_r
                elif zl == 1 and c == ny_palm:
                    y_bulge = 0.18 * hz_r
                v = _reg(bm.verts.new((x_r + x_adj, y_p + y_bulge, cz_r + z_off)), VG_HAND_PALM)
                if r == 0:
                    vg_sets[VG_HAND_WRIST].add(v)
                p_vert[(r, c, zl)] = v

    # Helper to orient face outward from palm center and record UV island
    def _add_palm_face(verts_seq: tuple[bmesh.types.BMVert, ...], island: str) -> bmesh.types.BMFace:
        f = bm.faces.new(verts_seq)
        face_island[f] = island
        return f

    # Palm dorsal (z=2) & palmar (z=0) grids
    for r in range(nx_palm):
        for c in range(ny_palm):
            # Dorsal (+Z normal): (+X) x (+Y) = +Z
            v00, v10, v11, v01 = p_vert[(r, c, 2)], p_vert[(r + 1, c, 2)], p_vert[(r + 1, c + 1, 2)], p_vert[(r, c + 1, 2)]
            fd = _add_palm_face((v00, v10, v11, v01) if sign_x > 0 else (v00, v01, v11, v10), "dorsal")
            # Palmar (-Z normal): (+Y) x (+X) = -Z
            w00, w10, w11, w01 = p_vert[(r, c, 0)], p_vert[(r + 1, c, 0)], p_vert[(r + 1, c + 1, 0)], p_vert[(r, c + 1, 0)]
            fp = _add_palm_face((w00, w01, w11, w10) if sign_x > 0 else (w00, w10, w11, w01), "palmar")

    # Palm +Y pinky side wall (c = ny_palm): 2 quads tall (zl=0..1 palmar, zl=1..2 dorsal)
    for r in range(nx_palm):
        for zl, isl in ((0, "palmar"), (1, "dorsal")):
            a = p_vert[(r, ny_palm, zl)]
            b = p_vert[(r + 1, ny_palm, zl)]
            c_v = p_vert[(r + 1, ny_palm, zl + 1)]
            d = p_vert[(r, ny_palm, zl + 1)]
            # Outward +Y normal
            _add_palm_face((a, d, c_v, b) if sign_x > 0 else (a, b, c_v, d), isl)

    # Palm -Y thumb side wall (c = 0): leave 2x2 thumb socket open at r in [1, 2], zl in [0, 1]!
    for r in range(nx_palm):
        if r in (1, 2):
            continue
        for zl, isl in ((0, "palmar"), (1, "dorsal")):
            a = p_vert[(r, 0, zl)]
            b = p_vert[(r + 1, 0, zl)]
            c_v = p_vert[(r + 1, 0, zl + 1)]
            d = p_vert[(r, 0, zl + 1)]
            # Outward -Y normal
            _add_palm_face((a, b, c_v, d) if sign_x > 0 else (a, d, c_v, b), isl)

    # Webbing front caps at r = nx_palm for c in (2, 5, 8) (between the 4 fingers)
    for c_web in (2, 5, 8):
        for zl, isl in ((0, "palmar"), (1, "dorsal")):
            a = p_vert[(nx_palm, c_web, zl)]
            b = p_vert[(nx_palm, c_web + 1, zl)]
            c_v = p_vert[(nx_palm, c_web + 1, zl + 1)]
            d = p_vert[(nx_palm, c_web, zl + 1)]
            # Outward +sign_x normal
            _add_palm_face((a, b, c_v, d) if sign_x > 0 else (a, d, c_v, b), isl)

    # Extrude Wrist 4 rings backward from r=0 & cap cleanly with 11x2 pure-quad patch
    wrist_bnd: list[bmesh.types.BMVert] = (
        [p_vert[(0, c, 0)] for c in range(ny_palm + 1)]
        + [p_vert[(0, ny_palm, 1)], p_vert[(0, ny_palm, 2)]]
        + [p_vert[(0, c, 2)] for c in range(ny_palm - 1, -1, -1)]
        + [p_vert[(0, 0, 1)]]
    )
    # Track dorsal/palmar classification along wrist perimeter
    wrist_is_dorsal = (
        [False] * (ny_palm + 1)
        + [False, True]
        + [True] * ny_palm
        + [False]
    )
    n_w_perim = len(wrist_bnd)
    # Parameterize wrist boundary angles around (wc.y, wc.z) for smooth elliptical forearm cuff
    wrist_phis = [math.atan2(bv.co.z - wc.z, bv.co.y - wc.y) for bv in wrist_bnd]
    prev_w = wrist_bnd
    for w_step in range(1, 5):
        wf = w_step / 4.0
        # Smoothstep blend from palm base to smooth elliptical wrist cuff matching sleeve mouth
        sm = wf * wf * (3.0 - 2.0 * wf)
        cur_w: list[bmesh.types.BMVert] = []
        for k, bv in enumerate(wrist_bnd):
            nx_p = x_palm_start - sign_x * wrist_len * wf
            phi = wrist_phis[k]
            ell_y = wc.y + w_hy * 0.96 * math.cos(phi)
            ell_z = wc.z + w_hz * 0.96 * math.sin(phi)
            ny_p = (1.0 - sm) * bv.co.y + sm * ell_y
            nz_p = (1.0 - sm) * bv.co.z + sm * ell_z
            cur_w.append(_reg(bm.verts.new((nx_p, ny_p, nz_p)), VG_HAND_WRIST))
        for k in range(n_w_perim):
            kn = (k + 1) % n_w_perim
            isl = "dorsal" if (wrist_is_dorsal[k] and wrist_is_dorsal[kn]) else "palmar"
            a, b, c_v, d = prev_w[k], prev_w[kn], cur_w[kn], cur_w[k]
            f = bm.faces.new((a, b, c_v, d) if sign_x > 0 else (a, d, c_v, b))
            c_mid = Vector((a.co.x, wc.y, wc.z))
            if f.normal.dot(f.calc_center_median() - c_mid) < 0:
                bmesh.ops.reverse_faces(bm, faces=[f])
            face_island[f] = isl
        prev_w = cur_w

    # Cap wrist end (11 x 2 pure-quad grid -> 0 boundary edges, 100% closed manifold!)
    w_grid: dict[tuple[int, int], bmesh.types.BMVert] = {}
    for c in range(ny_palm + 1):
        w_grid[(c, 0)] = prev_w[c]
    w_grid[(ny_palm, 1)] = prev_w[ny_palm + 1]
    w_grid[(ny_palm, 2)] = prev_w[ny_palm + 2]
    for idx_t, c in enumerate(range(ny_palm - 1, -1, -1)):
        w_grid[(c, 2)] = prev_w[ny_palm + 3 + idx_t]
    w_grid[(0, 1)] = prev_w[-1]
    for c in range(1, ny_palm):
        v_mid = _reg(bm.verts.new(0.5 * (w_grid[(c, 0)].co + w_grid[(c, 2)].co)), VG_HAND_WRIST)
        w_grid[(c, 1)] = v_mid
    wrist_cap_uv: dict[bmesh.types.BMFace, dict[bmesh.types.BMVert, tuple[float, float]]] = {}
    for zl in (0, 1):
        for c in range(ny_palm):
            va, vb, vc_v, vd = w_grid[(c, zl)], w_grid[(c, zl + 1)], w_grid[(c + 1, zl + 1)], w_grid[(c + 1, zl)]
            f = bm.faces.new((va, vb, vc_v, vd))
            if f.normal.dot(Vector((-sign_x, 0.0, 0.0))) < 0:
                bmesh.ops.reverse_faces(bm, faces=[f])
            face_island[f] = "palmar"
            u0_c = 0.04 + 0.03 * zl
            u1_c = 0.04 + 0.03 * (zl + 1)
            v0_c = 0.06 + 0.38 * (c / ny_palm)
            v1_c = 0.06 + 0.38 * ((c + 1) / ny_palm)
            wrist_cap_uv[f] = {va: (u0_c, v0_c), vb: (u1_c, v0_c), vc_v: (u1_c, v1_c), vd: (u0_c, v1_c)}

    # Helper to extrude an 8-edge octagonal finger socket with 3-to-1 diamond MP/PIP/DIP joints + 2x2 fingertip dome
    def _build_finger_from_socket(
        socket_8: list[bmesh.types.BMVert],
        socket_dorsal_flags: list[bool],
        base_pt: Vector,
        tip_pt: Vector,
        radius: float,
        vg_finger: str,
    ) -> None:
        axis_dir = (tip_pt - base_pt).normalized()
        up_ref = Vector((0.0, 0.0, 1.0))
        lat_dir = up_ref.cross(axis_dir).normalized()
        if lat_dir.length < 1e-4:
            lat_dir = Vector((0.0, 1.0, 0.0))
        dors_dir = axis_dir.cross(lat_dir).normalized()
        # Make dors_dir consistently point toward dorsal side (+Z)
        d_mean = sum(((sv.co - base_pt).dot(dors_dir) for sv, fl in zip(socket_8, socket_dorsal_flags) if fl), 0.0)
        if d_mean < 0.0:
            dors_dir = -dors_dir

        f_len = max((tip_pt - base_pt).length, 0.015)
        angles = []
        for sv in socket_8:
            rel = sv.co - base_pt
            ang = math.atan2(rel.dot(dors_dir), rel.dot(lat_dir))
            angles.append(ang)

        # Identify dorsal peak column k_dors so ext3 covers {k_dors-1, k_dors, k_dors+1} (+Z) and comp1 covers palmar (-Z)
        k_dors = max(range(8), key=lambda k: (socket_8[k].co - base_pt).dot(dors_dir))
        dia_tiers = [2] * 8
        for dk in (-1, 0, 1):
            dia_tiers[(k_dors + dk) % 8] = 4

        # Schedule: (st, is_diamond_half_start_id_or_None)
        # Sparse phalanx shafts vs DIAMOND_6_2 center-crease MP / PIP / DIP joints (44/31/25% anatomical phalanx spacing)
        station_specs = [
            (0.035, None),        # MP support lo
            (0.060, "MP_LO"),     # MP half-band 1 lo
            (0.105, "MP_MID"),    # MP center crease ring
            (0.150, None),        # MP half-band 2 hi
            (0.185, None),        # MP support hi
            (0.285, None),        # proximal phalanx sparse shaft
            (0.370, None),        # PIP support lo
            (0.400, "PIP_LO"),    # PIP half-band 1 lo
            (0.450, "PIP_MID"),   # PIP center crease ring
            (0.500, None),        # PIP half-band 2 hi
            (0.530, None),        # PIP support hi
            (0.615, None),        # middle phalanx sparse shaft
            (0.675, None),        # DIP support lo
            (0.700, "DIP_LO"),    # DIP half-band 1 lo
            (0.745, "DIP_MID"),   # DIP center crease ring
            (0.790, None),        # DIP half-band 2 hi
            (0.820, None),        # DIP support hi
            (0.895, None),        # fingertip shoulder
            (0.958, None),        # fingertip dome base
        ]

        def _make_pt(st_val: float, k_f: float, extra_dorsal_bump: float = 0.0) -> Vector:
            c_st = base_pt + axis_dir * (st_val * f_len)
            if st_val <= 0.86:
                taper = 1.0 - 0.15 * st_val
            else:
                u_tip = (st_val - 0.86) / 0.14
                taper = 0.871 * math.sqrt(max(0.18, 1.0 - 0.72 * u_tip * u_tip))
            blend = min(1.0, (st_val / 0.14))
            k0 = int(math.floor(k_f)) % 8
            k1 = (k0 + 1) % 8
            fk = k_f - math.floor(k_f)
            d_ang = math.atan2(math.sin(angles[k1] - angles[k0]), math.cos(angles[k1] - angles[k0]))
            ang = angles[k0] + fk * d_ang
            sock_mix = (1.0 - fk) * socket_8[k0].co + fk * socket_8[k1].co
            sock_pt = sock_mix + axis_dir * (st_val * f_len)
            circ_pt = c_st + (lat_dir * math.cos(ang) + dors_dir * math.sin(ang)) * (radius * taper)
            co = (1.0 - blend) * sock_pt + blend * circ_pt
            if extra_dorsal_bump > 0.0 and math.sin(ang) > 0.2:
                co = co + dors_dir * (extra_dorsal_bump * radius * math.sin(ang))
            return co

        rings_f: list[list[bmesh.types.BMVert]] = [socket_8]
        rings_st: list[float] = [0.0]
        diamond_next_idx: set[int] = set()

        for st, dia_lbl in station_specs:
            cur_ring: list[bmesh.types.BMVert] = []
            for k in range(8):
                cur_ring.append(_reg(bm.verts.new(_make_pt(st, float(k))), vg_finger))
            if dia_lbl is not None:
                diamond_next_idx.add(len(rings_f))
            rings_f.append(cur_ring)
            rings_st.append(st)

        for r in range(len(rings_f) - 1):
            st_a, st_b = rings_st[r], rings_st[r + 1]
            c_mid = base_pt + axis_dir * (0.5 * (st_a + st_b) * f_len)
            if r not in diamond_next_idx:
                for k in range(8):
                    kn = (k + 1) % 8
                    f = bm.faces.new((rings_f[r][k], rings_f[r][kn], rings_f[r + 1][kn], rings_f[r + 1][k]))
                    if f.normal.dot(f.calc_center_median() - c_mid) < 0:
                        bmesh.ops.reverse_faces(bm, faces=[f])
                    rel_mid = f.calc_center_median() - c_mid
                    face_island[f] = "dorsal" if rel_mid.dot(dors_dir) >= 0.0 else "palmar"
            else:
                st1 = st_a + (1.0 / 3.0) * (st_b - st_a)
                st2 = st_a + (2.0 / 3.0) * (st_b - st_a)
                col_f: dict[int, dict[str, bmesh.types.BMVert]] = {}
                for k in range(8):
                    ent = {"t0": rings_f[r][k], "t3": rings_f[r + 1][k]}
                    if dia_tiers[k] == 4:
                        ent["t1"] = _reg(bm.verts.new(_make_pt(st1, float(k), extra_dorsal_bump=0.05)), vg_finger)
                        ent["t2"] = _reg(bm.verts.new(_make_pt(st2, float(k), extra_dorsal_bump=0.05)), vg_finger)
                    col_f[k] = ent

                new_dia_faces: list[bmesh.types.BMFace] = []
                for k in range(8):
                    kn = (k + 1) % 8
                    ta, tb = dia_tiers[k], dia_tiers[kn]
                    va, vb = col_f[k], col_f[kn]
                    if (ta, tb) == (2, 2):
                        new_dia_faces.append(bm.faces.new((va["t0"], vb["t0"], vb["t3"], va["t3"])))
                    elif (ta, tb) == (4, 4):
                        new_dia_faces.append(bm.faces.new((va["t0"], vb["t0"], vb["t1"], va["t1"])))
                        new_dia_faces.append(bm.faces.new((va["t1"], vb["t1"], vb["t2"], va["t2"])))
                        new_dia_faces.append(bm.faces.new((va["t2"], vb["t2"], vb["t3"], va["t3"])))
                    else:
                        dense_left = ta == 4
                        wb = 0.55 if dense_left else 0.45
                        kf_m = float(k) + wb
                        pv = _reg(bm.verts.new(_make_pt(st1, kf_m)), vg_finger)
                        qv = _reg(bm.verts.new(_make_pt(st2, kf_m)), vg_finger)
                        dv, cv = (va, vb) if dense_left else (vb, va)
                        l0, l1, l2, l3 = dv["t0"], dv["t1"], dv["t2"], dv["t3"]
                        r0, r3 = cv["t0"], cv["t3"]
                        if dense_left:
                            new_dia_faces.extend([
                                bm.faces.new((l0, r0, pv, l1)),
                                bm.faces.new((l1, pv, qv, l2)),
                                bm.faces.new((l2, qv, r3, l3)),
                                bm.faces.new((pv, r0, r3, qv)),
                            ])
                        else:
                            new_dia_faces.extend([
                                bm.faces.new((r0, l0, l1, pv)),
                                bm.faces.new((pv, l1, l2, qv)),
                                bm.faces.new((qv, l2, l3, r3)),
                                bm.faces.new((r0, pv, qv, r3)),
                            ])
                for df in new_dia_faces:
                    if df.normal.dot(df.calc_center_median() - c_mid) < 0:
                        bmesh.ops.reverse_faces(bm, faces=[df])
                    rel_mid = df.calc_center_median() - c_mid
                    face_island[df] = "dorsal" if rel_mid.dot(dors_dir) >= 0.0 else "palmar"

        prev_ring = rings_f[-1]
        # Cap fingertip with a 2x2 pure-quad rounded dome (8 boundary edges -> 1 center vertex + 4 quads!)
        center_tip = _reg(bm.verts.new(tip_pt), vg_finger)
        k_start = min(
            range(8),
            key=lambda k: (prev_ring[k].co - tip_pt).dot(lat_dir) + (prev_ring[k].co - tip_pt).dot(dors_dir),
        )
        ordered = prev_ring[k_start:] + prev_ring[:k_start]
        if (ordered[2].co - ordered[0].co).cross(ordered[6].co - ordered[0].co).dot(axis_dir) < 0:
            ordered = [ordered[0]] + list(reversed(ordered[1:]))
        for q_i in range(4):
            a = ordered[(2 * q_i) % 8]
            b = ordered[(2 * q_i + 1) % 8]
            c_v = ordered[(2 * q_i + 2) % 8]
            fc = bm.faces.new((a, b, c_v, center_tip))
            if fc.normal.dot(axis_dir) < 0:
                bmesh.ops.reverse_faces(bm, faces=[fc])
            rel_c = fc.calc_center_median() - tip_pt
            face_island[fc] = "dorsal" if rel_c.dot(dors_dir) >= 0.0 else "palmar"

    # Build 4 finger tubes from their exact 8-edge knuckle sockets
    for fname, c0 in f_slots:
        sock = [
            p_vert[(nx_palm, c0, 0)],
            p_vert[(nx_palm, c0 + 1, 0)],
            p_vert[(nx_palm, c0 + 2, 0)],
            p_vert[(nx_palm, c0 + 2, 1)],
            p_vert[(nx_palm, c0 + 2, 2)],
            p_vert[(nx_palm, c0 + 1, 2)],
            p_vert[(nx_palm, c0, 2)],
            p_vert[(nx_palm, c0, 1)],
        ]
        flm = fingers_lm[fname]
        _build_finger_from_socket(
            sock,
            [False, False, False, False, True, True, True, False],
            Vector(flm["base"]),
            Vector(flm["tip"]),
            float(flm["radius"]),
            FINGER_VG_MAP[fname],
        )

    # Build Thumb from exact 8-edge socket on -Y side wall (c=0, r=1..3, zl=0..2)
    thumb_sock = [
        p_vert[(1, 0, 0)],
        p_vert[(2, 0, 0)],
        p_vert[(3, 0, 0)],
        p_vert[(3, 0, 1)],
        p_vert[(3, 0, 2)],
        p_vert[(2, 0, 2)],
        p_vert[(1, 0, 2)],
        p_vert[(1, 0, 1)],
    ]
    th_lm = fingers_lm["thumb"]
    th_base_actual = sum((v.co for v in thumb_sock), Vector((0.0, 0.0, 0.0))) / 8.0
    _build_finger_from_socket(
        thumb_sock,
        [False, False, False, False, True, True, True, False],
        th_base_actual,
        Vector(th_lm["tip"]),
        float(th_lm["radius"]),
        VG_FINGER_THUMB,
    )

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.normal_update()

    # Verify closed manifold & ensure all normals point outward
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    # Ensure exactly 3 contiguous face islands: wrist_cap, dorsal, palmar
    for f in bm.faces:
        if f in wrist_cap_uv:
            face_island[f] = "wrist_cap"
        elif f not in face_island:
            face_island[f] = "dorsal" if f.calc_center_median().z >= pc.z else "palmar"

    # Smooth any isolated tiny pockets between dorsal and palmar so each is 1 contiguous sheet
    for _ in range(3):
        changed = False
        for f in bm.faces:
            lbl = face_island[f]
            if lbl == "wrist_cap":
                continue
            nbrs = [face_island[nf] for e in f.edges for nf in e.link_faces if nf != f and face_island[nf] != "wrist_cap"]
            if nbrs:
                same_c = sum(1 for x in nbrs if x == lbl)
                other = "palmar" if lbl == "dorsal" else "dorsal"
                other_c = sum(1 for x in nbrs if x == other)
                if same_c <= 1 and other_c >= 2:
                    face_island[f] = other
                    changed = True
        if not changed:
            break

    # Mark exact seams on boundaries between wrist_cap, dorsal, palmar
    for e in bm.edges:
        e.seam = False
        if len(e.link_faces) == 2:
            if face_island[e.link_faces[0]] != face_island[e.link_faces[1]]:
                e.seam = True

    bm.loops.layers.uv.new(UV_LAYER_NAME)
    bm_vert_to_idx = {v: v.index for v in bm.verts}
    wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    nm_edges = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    nm_verts = sum(1 for v in bm.verts if not v.is_manifold)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    for poly in me.polygons:
        poly.use_smooth = True
    me.update()

    obj = bpy.data.objects.new(name, me)
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(obj)

    for vg_name, v_set in vg_sets.items():
        vg = obj.vertex_groups.new(name=vg_name)
        indices = sorted(bm_vert_to_idx[v] for v in v_set if v in bm_vert_to_idx)
        if indices:
            vg.add(indices, 1.0, "REPLACE")

    # Angle-based no-flip unwrap per clean disk island -> 3 smooth non-overlapping islands, 0 flips!
    prev_active = bpy.context.view_layer.objects.active
    prev_sel = [o for o in bpy.context.selected_objects]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED", no_flip=True, margin=0.03)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Arrange the 3 clean UV components cleanly into (dorsal top, palmar bottom-right, wrist_cap bottom-left)
    bm_uv = bmesh.new()
    bm_uv.from_mesh(me)
    bm_uv.faces.ensure_lookup_table()
    uv_lay = bm_uv.loops.layers.uv.verify()
    vis: set[int] = set()
    uv_comps: list[list[bmesh.types.BMFace]] = []
    for f in bm_uv.faces:
        if f.index in vis:
            continue
        # Flood fill inside UV seam boundary (edges without seam)
        stack = [f]
        comp: list[bmesh.types.BMFace] = []
        vis.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                if e.seam:
                    continue
                for nf in e.link_faces:
                    if nf.index not in vis:
                        vis.add(nf.index)
                        stack.append(nf)
        uv_comps.append(comp)

    # Preserve aspect ratio while fitting inside target slot
    sheet_scale = None
    for comp in sorted(uv_comps, key=lambda c: len(c), reverse=True):
        n_c = len(comp)
        mean_nrm_z = sum(f.normal.z for f in comp) / max(n_c, 1)
        mean_x = sum(f.calc_center_median().x for f in comp) / max(n_c, 1)
        is_cap = (n_c <= 28 and abs(mean_x - x_wrist) <= 0.008)
        pts_3d = np.array([lp.vert.co[:] for f in comp for lp in f.loops], dtype=np.float64)
        pts_uv = np.array([lp[uv_lay].uv[:] for f in comp for lp in f.loops], dtype=np.float64)
        if not is_cap and pts_uv.shape[0] >= 6:
            cx_3 = (pts_3d[:, 0] - np.mean(pts_3d[:, 0])) * sign_x
            cy_3 = pts_3d[:, 1] - np.mean(pts_3d[:, 1])
            cu_2 = pts_uv[:, 0] - np.mean(pts_uv[:, 0])
            cv_2 = pts_uv[:, 1] - np.mean(pts_uv[:, 1])
            best_ang = 0.0
            best_score = -1e18
            for deg in range(0, 360, 5):
                rad = math.radians(deg)
                ca, sa = math.cos(rad), math.sin(rad)
                ru = ca * cu_2 - sa * cv_2
                rv = sa * cu_2 + ca * cv_2
                score = float(np.dot(ru, cx_3)) + (float(np.dot(rv, cy_3)) if mean_nrm_z >= 0 else -float(np.dot(rv, cy_3)))
                if score > best_score:
                    best_score = score
                    best_ang = rad
            ca, sa = math.cos(best_ang), math.sin(best_ang)
            ru = ca * pts_uv[:, 0] - sa * pts_uv[:, 1]
            rv = sa * pts_uv[:, 0] + ca * pts_uv[:, 1]
            pts_uv = np.column_stack([ru, rv])

        u0, u1 = float(pts_uv[:, 0].min()), float(pts_uv[:, 0].max())
        v0, v1 = float(pts_uv[:, 1].min()), float(pts_uv[:, 1].max())
        du = max(u1 - u0, 1e-6)
        dv = max(v1 - v0, 1e-6)
        if is_cap:
            tx0, tx1, ty0, ty1 = 0.03, 0.14, 0.06, 0.44
            scale = min((tx1 - tx0) / du, (ty1 - ty0) / dv)
            if sheet_scale is not None:
                scale = min(scale, sheet_scale * max(du, dv) / max(float(np.ptp(pts_3d[:, 1])), 1e-4) if dv > 1e-6 else scale)
        elif mean_nrm_z >= 0.0:
            tx0, tx1, ty0, ty1 = 0.16, 0.96, 0.53, 0.96
            scale = min((tx1 - tx0) / du, (ty1 - ty0) / dv)
            if sheet_scale is None:
                sheet_scale = scale * (du / max(float(np.ptp(pts_3d[:, 0])), 1e-4))
        else:
            tx0, tx1, ty0, ty1 = 0.16, 0.96, 0.04, 0.47
            scale = min((tx1 - tx0) / du, (ty1 - ty0) / dv)
        ox = 0.5 * ((tx0 + tx1) - scale * du)
        oy = 0.5 * ((ty0 + ty1) - scale * dv)
        idx_l = 0
        for f in comp:
            for lp in f.loops:
                pu, pv = pts_uv[idx_l]
                lp[uv_lay].uv = (ox + (pu - u0) * scale, oy + (pv - v0) * scale)
                idx_l += 1

    bm_uv.to_mesh(me)
    bm_uv.free()
    me.update()

    bpy.ops.object.select_all(action="DESELECT")
    for o in prev_sel:
        o.select_set(True)
    if prev_active is not None:
        bpy.context.view_layer.objects.active = prev_active

    obj["lida_uv_preunwrapped"] = True
    obj["lida_hand_landmarks"] = json.dumps(landmarks)

    tris = sum(1 for p in me.polygons if len(p.vertices) == 3)
    quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
    ngons = len(me.polygons) - tris - quads

    report = make_report(
        "lida_retopo_bake.hand_template.v3",
        status="ok" if (tris == 0 and ngons == 0 and wire_edges == 0 and nm_edges == 0) else "warning",
        object_name=obj.name,
        side=side_key,
        verts=len(me.vertices),
        faces=len(me.polygons),
        tri_count=tris,
        quad_count=quads,
        ngon_count=ngons,
        quad_ratio=round(quads / max(len(me.polygons), 1), 4),
        wire_edges=wire_edges,
        non_manifold_edges=nm_edges,
        non_manifold_verts=nm_verts,
    )
    return obj, report


def _build_bvh(target_objects: list) -> BVHTree | None:
    """Build world-space BVHTree from ``target_objects``."""
    valid = [o for o in target_objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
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


def fit_hand_template_to_target(hand_obj, target_objects: list, landmarks: dict) -> dict:
    """Fit hand template onto ``target_objects`` using per-finger radial projection to avoid cross-finger suction."""
    bvh = _build_bvh(target_objects)
    if bvh is None:
        return make_report(
            "lida_retopo_bake.hand_fit.v3",
            status="warning",
            warnings=["No valid hand target geometry."],
            object_name=hand_obj.name,
        )

    me = hand_obj.data
    fingers_lm = landmarks["fingers"]
    finger_v_map: dict[str, set[int]] = {}
    for fname, vg_name in FINGER_VG_MAP.items():
        vg = hand_obj.vertex_groups.get(vg_name)
        if vg is not None:
            g_idx = vg.index
            finger_v_map[fname] = {i for i, v in enumerate(me.vertices) if any(g.group == g_idx for g in v.groups)}
        else:
            finger_v_map[fname] = set()

    all_finger_verts = set().union(*finger_v_map.values())
    fitted = 0

    for fname, v_set in finger_v_map.items():
        if not v_set:
            continue
        flm = fingers_lm[fname]
        base_pt = Vector(flm["base"])
        tip_pt = Vector(flm["tip"])
        ax_vec = tip_pt - base_pt
        ax_len = max(ax_vec.length, 1e-4)
        ax_dir = ax_vec / ax_len
        r_est = max(float(flm["radius"]), 0.0035)

        for vi in v_set:
            co = me.vertices[vi].co.copy()
            t_proj = (co - base_pt).dot(ax_dir)
            if t_proj > ax_len * 0.94:
                h_loc, _, _, _ = bvh.ray_cast(base_pt + ax_dir * (ax_len + 0.014), -ax_dir, 0.025)
                if h_loc is not None and (h_loc - co).length <= r_est * 1.4:
                    me.vertices[vi].co = 0.25 * co + 0.75 * h_loc
                    fitted += 1
                continue
            spine_pt = base_pt + ax_dir * max(0.0, t_proj)
            rad_vec = co - spine_pt
            r_cur = rad_vec.length
            if r_cur < 1e-6:
                continue
            r_dir = rad_vec / r_cur
            # Raycast inward stopping BEFORE spine_pt so ray never crosses into opposite wall
            h_loc, h_nrm, _, _ = bvh.ray_cast(spine_pt + r_dir * (r_est * 1.95), -r_dir, r_est * 1.85)
            if h_loc is not None and (h_nrm is None or h_nrm.dot(r_dir) > -0.15):
                r_hit = (h_loc - spine_pt).dot(r_dir)
                r_clamped = max(0.75 * r_est, min(1.38 * r_est, r_hit))
                me.vertices[vi].co = spine_pt + r_dir * (0.15 * r_cur + 0.85 * r_clamped)
                fitted += 1

    # Palm & wrist: orientation-preserving radial YZ & +/-Z projection (NEVER blind find_nearest across thin shells!)
    pc = Vector(landmarks["palm_center"])
    wc = Vector(landmarks["wrist_center"])
    sign_x = float(landmarks.get("sign_x", 1.0))
    x_wr = float(landmarks["wrist_x"])
    x_kn = float(landmarks["knuckle_x"])
    x_span_p = max(abs(x_kn - x_wr), 1e-4)

    vg_wr = hand_obj.vertex_groups.get(VG_HAND_WRIST)
    wr_idx = vg_wr.index if vg_wr is not None else -1
    wrist_verts = {i for i, v in enumerate(me.vertices) if wr_idx >= 0 and any(g.group == wr_idx for g in v.groups)}

    for vi, v in enumerate(me.vertices):
        if vi in all_finger_verts:
            continue
        co = v.co.copy()
        u_along = max(0.0, min(1.0, ((co.x - x_wr) * sign_x) / x_span_p))
        cy_l = (1.0 - u_along) * wc.y + u_along * pc.y
        cz_l = (1.0 - u_along) * wc.z + u_along * pc.z
        c_yz = Vector((co.x, cy_l, cz_l))
        orig_dz = co.z - cz_l

        rad = co - c_yz
        rad.x = 0.0
        r_len = rad.length
        if r_len > 1e-5:
            r_dir = rad / r_len
            max_pr = 0.036 if vi in wrist_verts else 0.046
            # Only hit outward-facing faces on the SAME side of centerline (prevents inverted slab!)
            h_loc, h_nrm, _, _ = bvh.ray_cast(c_yz + r_dir * max_pr, -r_dir, max_pr * 0.88)
            if h_loc is not None and h_nrm is not None and h_nrm.dot(r_dir) > 0.20:
                r_hit = (h_loc - c_yz).dot(r_dir)
                r_min = max(0.0045, 0.55 * r_len)
                if r_min <= r_hit <= max_pr and abs(r_hit - r_len) <= 0.015:
                    cand = c_yz + r_dir * (0.20 * r_len + 0.80 * r_hit)
                    # Enforce thickness sign so dorsal stays >= cz_l + 2.5mm and palmar stays <= cz_l - 2.5mm
                    if abs(orig_dz) > 0.0025:
                        if orig_dz > 0 and cand.z < cz_l + 0.0025:
                            cand.z = cz_l + 0.0025
                        elif orig_dz < 0 and cand.z > cz_l - 0.0025:
                            cand.z = cz_l - 0.0025
                    co = cand
                    fitted += 1

        if abs(orig_dz) > 0.002:
            z_dir = Vector((0.0, 0.0, 1.0 if orig_dz >= 0.0 else -1.0))
            h_z, n_z, _, _ = bvh.ray_cast(co + z_dir * 0.032, -z_dir, 0.044)
            if h_z is not None and n_z is not None and n_z.dot(z_dir) > 0.25 and (h_z - co).length <= 0.026:
                new_z = 0.15 * co.z + 0.85 * h_z.z
                if orig_dz > 0:
                    new_z = max(cz_l + 0.0025, new_z)
                else:
                    new_z = min(cz_l - 0.0025, new_z)
                co.z = new_z
                fitted += 1

        v.co = co

    # Gentle Laplacian relax on wrist/palm + 2-pass socket-transition relax across palm/finger border
    bm_sm = bmesh.new()
    bm_sm.from_mesh(me)
    bm_sm.verts.ensure_lookup_table()
    palm_wr_bms = [bv for bv in bm_sm.verts if bv.index not in all_finger_verts and abs(bv.co.x - x_wr) > 0.003]
    new_pos: dict[bmesh.types.BMVert, Vector] = {}
    for bv in palm_wr_bms:
        nbs = [e.other_vert(bv) for e in bv.link_edges]
        if nbs:
            avg = sum((nb.co for nb in nbs), Vector((0.0, 0.0, 0.0))) / len(nbs)
            new_pos[bv] = 0.70 * bv.co + 0.30 * avg
    for bv, p in new_pos.items():
        bv.co = p

    socket_ring_bms: set[bmesh.types.BMVert] = set()
    for bv in bm_sm.verts:
        if bv.index in all_finger_verts and abs(bv.co.x - x_wr) > 0.005:
            if any(e.other_vert(bv).index not in all_finger_verts for e in bv.link_edges):
                socket_ring_bms.add(bv)
                for e in bv.link_edges:
                    ov = e.other_vert(bv)
                    if abs(ov.co.x - x_wr) > 0.005:
                        socket_ring_bms.add(ov)
    for _ in range(2):
        sock_pos: dict[bmesh.types.BMVert, Vector] = {}
        for bv in socket_ring_bms:
            nbs = [e.other_vert(bv) for e in bv.link_edges]
            if nbs:
                avg = sum((nb.co for nb in nbs), Vector((0.0, 0.0, 0.0))) / len(nbs)
                sock_pos[bv] = 0.65 * bv.co + 0.35 * avg
        for bv, p in sock_pos.items():
            bv.co = p

    bmesh.ops.recalc_face_normals(bm_sm, faces=list(bm_sm.faces))
    bm_sm.to_mesh(me)
    bm_sm.free()

    me.update()
    return make_report(
        "lida_retopo_bake.hand_fit.v3",
        status="ok",
        object_name=hand_obj.name,
        fitted_vertices=fitted,
    )


def create_hand_test_shapekey(
    hand_obj,
    landmarks: dict,
    key_name: str = "hand_fist_test",
) -> dict:
    """Create a 5-finger fist-curl test shape key keeping wrist & palm fixed."""
    me = hand_obj.data
    if not me.shape_keys or not me.shape_keys.key_blocks:
        hand_obj.shape_key_add(name="Basis", from_mix=False)

    basis = me.shape_keys.key_blocks[0]
    basis_coords = np.array([kb.co[:] for kb in basis.data], dtype=np.float64)
    deformed = basis_coords.copy()
    fingers_lm = landmarks["fingers"]

    for fname, vg_name in FINGER_VG_MAP.items():
        vg = hand_obj.vertex_groups.get(vg_name)
        if vg is None:
            continue
        g_idx = vg.index
        v_indices = [i for i, v in enumerate(me.vertices) if any(g.group == g_idx for g in v.groups)]
        if not v_indices:
            continue
        flm = fingers_lm[fname]
        base_pt = np.array(flm["base"], dtype=np.float64)
        tip_pt = np.array(flm["tip"], dtype=np.float64)
        ax_vec = tip_pt - base_pt
        ax_len = max(float(np.linalg.norm(ax_vec)), 1e-4)
        ax_dir = ax_vec / ax_len

        # Curl axis: perpendicular to finger axis and palmar -Z (for thumb curl toward +Y/-Z)
        palm_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if fname == "thumb":
            curl_axis = np.cross(ax_dir, np.array([0.0, 0.8, -0.6], dtype=np.float64))
        else:
            curl_axis = np.cross(ax_dir, palm_down)
        c_norm = float(np.linalg.norm(curl_axis))
        if c_norm < 1e-6:
            continue
        curl_axis /= c_norm

        # Apply progressive 3-joint curl matching DIAMOND_6_2 center creases (MP 0.105 / PIP 0.450 / DIP 0.745)
        joints = (
            (0.105 * ax_len, math.radians(40.0 if fname != "thumb" else 30.0)),
            (0.450 * ax_len, math.radians(55.0 if fname != "thumb" else 40.0)),
            (0.745 * ax_len, math.radians(35.0 if fname != "thumb" else 25.0)),
        )
        for vi in v_indices:
            pt = basis_coords[vi].copy()
            for j_dist, j_ang in joints:
                pivot = base_pt + ax_dir * j_dist
                rel = pt - pivot
                t_along = float(np.dot(rel, ax_dir))
                if t_along > 0.0:
                    w = min(1.0, t_along / max(0.06 * ax_len, 1e-4))
                    ang = w * j_ang
                    cos_a, sin_a = math.cos(ang), math.sin(ang)
                    pt = pivot + rel * cos_a + np.cross(curl_axis, rel) * sin_a + curl_axis * np.dot(curl_axis, rel) * (1.0 - cos_a)
            deformed[vi] = pt

    existing = me.shape_keys.key_blocks.get(key_name)
    if existing is not None:
        hand_obj.shape_key_remove(existing)
    kb = hand_obj.shape_key_add(name=key_name, from_mix=False)
    kb.value = 0.0
    for i, co in enumerate(deformed):
        kb.data[i].co = Vector(co.tolist())
    me.update()

    return make_report(
        "lida_retopo_bake.hand_shapekey.v3",
        status="ok",
        object_name=hand_obj.name,
        key_name=key_name,
        max_vert_disp=float(np.max(np.linalg.norm(deformed - basis_coords, axis=1))),
    )


__all__ = [
    "estimate_hand_landmarks",
    "build_parametric_anime_hand",
    "fit_hand_template_to_target",
    "create_hand_test_shapekey",
]
