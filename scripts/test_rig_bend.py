# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Create a non-destructive humanoid test rig on output_demo/retopo_baked.blend, bend joints, and audit deformation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Weight helpers
# ---------------------------------------------------------------------------

def _smoothstep01(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def _blend_step(val: float, edge0: float, edge1: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if val >= edge1 else 0.0
    return _smoothstep01((val - edge0) / (edge1 - edge0))


def _set_vert_weights(obj: bpy.types.Object, vg_cache: dict[str, bpy.types.VertexGroup], v_idx: int, weights: dict[str, float]) -> None:
    clean = {k: float(w) for k, w in weights.items() if w > 1e-4}
    tot = sum(clean.values())
    if tot <= 1e-8:
        return
    inv = 1.0 / tot
    for bname, w in clean.items():
        vg = vg_cache.get(bname)
        if vg is None:
            vg = obj.vertex_groups.new(name=bname)
            vg_cache[bname] = vg
        vg.add([v_idx], w * inv, "REPLACE")


def _connected_shells(obj: bpy.types.Object) -> list[dict]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    seen: set[int] = set()
    shells: list[dict] = []
    for v in bm.verts:
        if v.index in seen:
            continue
        stack = [v]
        idxs: list[int] = []
        pts: list[tuple[float, float, float]] = []
        while stack:
            cur = stack.pop()
            if cur.index in seen:
                continue
            seen.add(cur.index)
            idxs.append(cur.index)
            pts.append((cur.co.x, cur.co.y, cur.co.z))
            for e in cur.link_edges:
                stack.append(e.other_vert(cur))
        arr = np.asarray(pts, dtype=np.float64)
        mn = arr.min(axis=0)
        mx = arr.max(axis=0)
        shells.append(
            {
                "indices": idxs,
                "pts": arr,
                "min": mn,
                "max": mx,
                "center": 0.5 * (mn + mx),
                "size": mx - mn,
            }
        )
    bm.free()
    return shells


# ---------------------------------------------------------------------------
# Armature construction
# ---------------------------------------------------------------------------

def _detect_knee_pivots_z(body_obj: bpy.types.Object) -> dict[str, float]:
    """Detect exact left (+X) and right (-X) knee center Z from metadata or ring spacing."""
    out = {"L": 0.312, "R": 0.312}
    found_meta: dict[str, float] = {}
    raw_meta = body_obj.get("lida_joint_rings")
    if isinstance(raw_meta, str):
        try:
            meta_list = json.loads(raw_meta)
            if isinstance(meta_list, dict):
                meta_list = [meta_list]
            for entry in meta_list:
                if not isinstance(entry, dict) or entry.get("axis") != "Z":
                    continue
                targets = entry.get("joint_targets") or []
                if not targets:
                    continue
                tz = float(targets[0])
                if not (0.22 <= tz <= 0.40):
                    continue
                if "x_mean" in entry:
                    side = "L" if float(entry["x_mean"]) >= 0.0 else "R"
                    found_meta[side] = round(tz, 6)
            if "L" in found_meta and "R" in found_meta:
                return found_meta
        except Exception:
            pass

    verts = body_obj.data.vertices
    for side, cond in (("L", lambda x: x > 0.01), ("R", lambda x: x < -0.01)):
        if side in found_meta:
            out[side] = found_meta[side]
            continue
        zs = sorted({round(v.co.z, 4) for v in verts if cond(v.co.x) and 0.22 <= v.co.z <= 0.42})
        if len(zs) >= 5:
            best_z = min(
                range(1, len(zs) - 1),
                key=lambda i: (zs[i + 1] - zs[i - 1]),
            )
            steps = [zs[i + 1] - zs[i] for i in range(len(zs) - 1)]
            min_step = min(steps)
            dense_idx = [i for i, s in enumerate(steps) if s <= min_step * 1.25 and 0.26 <= zs[i] <= 0.37]
            if dense_idx:
                out[side] = round(0.5 * (zs[dense_idx[0]] + zs[dense_idx[-1] + 1]), 4)
            else:
                out[side] = float(zs[best_z])
    return out


def _side_from_x(x_val: float) -> str:
    return "L" if x_val >= 0.0 else "R"


def create_test_armature(retopo_objs: dict[str, bpy.types.Object]) -> tuple[bpy.types.Object, dict]:
    """Build a humanoid test armature matching retopo_baked.blend coordinates."""
    arm_data = bpy.data.armatures.new("TestRig_Humanoid_Data")
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new("TestRig_Humanoid", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    arm_obj.show_in_front = True

    body_obj = retopo_objs["Retopo_body_skin"]
    knee_pivots = _detect_knee_pivots_z(body_obj)
    hand_meta_raw = body_obj.get("lida_hand_landmarks")
    hand_lms = json.loads(hand_meta_raw) if isinstance(hand_meta_raw, str) else []
    hand_by_side: dict[str, dict] = {}
    for entry in hand_lms:
        sx = float(entry.get("sign_x", 0.0))
        if sx == 0.0:
            sx = 1.0 if float(entry.get("wrist_x", 0.0)) > 0.0 else -1.0
        hand_by_side["L" if sx > 0.0 else "R"] = entry

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def _add_bone(name: str, head: tuple[float, float, float], tail: tuple[float, float, float], parent=None, connected: bool = False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, 0.02))
        if parent is not None:
            b.parent = parent
            b.use_connect = connected
        return b

    # Spine & head + twin-tail hair chains
    hips = _add_bone("Hips", (0.0, -0.008, 0.485), (0.0, -0.006, 0.560))
    spine = _add_bone("Spine", (0.0, -0.006, 0.560), (0.0, -0.008, 0.635), parent=hips, connected=True)
    chest = _add_bone("Chest", (0.0, -0.008, 0.635), (0.0, -0.015, 0.755), parent=spine, connected=True)
    neck = _add_bone("Neck", (0.0, -0.022, 0.755), (0.0, -0.023, 0.800), parent=chest, connected=False)
    head = _add_bone("Head", (0.0, -0.023, 0.800), (0.0, -0.023, 0.945), parent=neck, connected=True)

    hair_pts_by_side = {
        "L": [
            (0.086, 0.047, 0.860),
            (0.094, 0.019, 0.789),
            (0.099, -0.003, 0.719),
            (0.092, -0.011, 0.642),
        ],
        "R": [
            (-0.087, 0.049, 0.860),
            (-0.096, 0.021, 0.790),
            (-0.101, 0.009, 0.720),
            (-0.095, -0.004, 0.645),
        ],
    }
    for side, pts_chain in hair_pts_by_side.items():
        ht1 = _add_bone(f"HairTail_1.{side}", pts_chain[0], pts_chain[1], parent=head, connected=False)
        ht2 = _add_bone(f"HairTail_2.{side}", pts_chain[1], pts_chain[2], parent=ht1, connected=True)
        _add_bone(f"HairTail_3.{side}", pts_chain[2], pts_chain[3], parent=ht2, connected=True)

    # Skirt helper bones (4 quadrants from coat hip height z=0.495 to hem z=0.375)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        _add_bone(f"SkirtFront.{side}", (sx * 0.055, -0.055, 0.495), (sx * 0.085, -0.085, 0.375), parent=hips, connected=False)
        _add_bone(f"SkirtBack.{side}", (sx * 0.055, 0.055, 0.495), (sx * 0.085, 0.085, 0.375), parent=hips, connected=False)

    # Arms + half-turn elbow helpers + 5 fingers (3 phalanges matching DIAMOND_6_2 at 0.105/0.450/0.745)
    for side, s in (("L", 1.0), ("R", -1.0)):
        hm = hand_by_side.get(side, {})
        wc = tuple(hm.get("wrist_center", [s * 0.285, 0.009, 0.725]))
        kn_x = float(hm.get("knuckle_x", s * 0.388))
        sh = _add_bone(f"Shoulder.{side}", (s * 0.026, 0.006, 0.750), (s * 0.088, 0.008, 0.742), parent=chest)
        ua = _add_bone(f"UpperArm.{side}", (s * 0.088, 0.008, 0.742), (s * 0.205, 0.009, 0.727), parent=sh, connected=True)
        elbow_pt = Vector((s * 0.205, 0.009, 0.727))
        la_dir = (Vector(wc) - elbow_pt).normalized()
        _add_bone(
            f"LowerArm_Helper.{side}",
            tuple(elbow_pt),
            tuple(elbow_pt + 0.05 * la_dir),
            parent=ua,
            connected=False,
        )
        la = _add_bone(f"LowerArm.{side}", tuple(elbow_pt), (wc[0], wc[1], wc[2]), parent=ua, connected=True)
        hd = _add_bone(f"Hand.{side}", (wc[0], wc[1], wc[2]), (kn_x, wc[1], wc[2]), parent=la, connected=True)

        fdict = hm.get("fingers", {})
        for fk, ftitle in (
            ("thumb", "Thumb"),
            ("index", "Index"),
            ("middle", "Middle"),
            ("ring", "Ring"),
            ("pinky", "Pinky"),
        ):
            fd = fdict.get(fk)
            if not fd:
                continue
            b_pt = Vector(fd["base"])
            t_pt = Vector(fd["tip"])
            span_v = t_pt - b_pt
            p0 = b_pt + 0.06 * span_v
            p1 = b_pt + 0.450 * span_v
            p2 = b_pt + 0.745 * span_v
            p3 = t_pt
            f1 = _add_bone(f"{ftitle}_1.{side}", tuple(p0), tuple(p1), parent=hd, connected=False)
            f2 = _add_bone(f"{ftitle}_2.{side}", tuple(p1), tuple(p2), parent=f1, connected=True)
            _add_bone(f"{ftitle}_3.{side}", tuple(p2), tuple(p3), parent=f2, connected=True)

    # Legs + half-turn knee helpers + feet + toes (aligned with leg centerline & patella knee band)
    for side, s in (("L", 1.0), ("R", -1.0)):
        k_z = knee_pivots[side]
        knee_verts = [
            v.co
            for v in body_obj.data.vertices
            if (v.co.x > 0.01 if s > 0 else v.co.x < -0.01) and abs(v.co.z - k_z) <= 0.018
        ]
        if len(knee_verts) >= 8:
            kx = 0.5 * (min(p.x for p in knee_verts) + max(p.x for p in knee_verts))
            yf = min(p.y for p in knee_verts)
            yb = max(p.y for p in knee_verts)
            ky = yf + 0.47 * (yb - yf)
            knee_pt = (float(kx), float(ky), float(k_z))
        else:
            knee_pt = (s * 0.057, -0.008, k_z)
        ank_pt = (s * 0.0715, -0.003, 0.065)
        toe_pt = (s * 0.072, -0.055, 0.026)
        tip_pt = (s * 0.072, -0.087, 0.022)
        hip_pt = (s * 0.053, -0.017, 0.460)
        ul = _add_bone(f"UpperLeg.{side}", hip_pt, knee_pt, parent=hips, connected=False)
        ll_dir = (Vector(ank_pt) - Vector(knee_pt)).normalized()
        _add_bone(
            f"LowerLeg_Helper.{side}",
            knee_pt,
            tuple(Vector(knee_pt) + 0.06 * ll_dir),
            parent=ul,
            connected=False,
        )
        ll = _add_bone(f"LowerLeg.{side}", knee_pt, ank_pt, parent=ul, connected=True)
        ft = _add_bone(f"Foot.{side}", ank_pt, toe_pt, parent=ll, connected=True)
        _add_bone(f"Toe.{side}", toe_pt, tip_pt, parent=ft, connected=True)

    bpy.ops.object.mode_set(mode="POSE")
    for side in ("L", "R"):
        for helper_name, subtarget_name in (
            (f"LowerLeg_Helper.{side}", f"LowerLeg.{side}"),
            (f"LowerArm_Helper.{side}", f"LowerArm.{side}"),
        ):
            hpb = arm_obj.pose.bones[helper_name]
            c = hpb.constraints.new("COPY_ROTATION")
            c.target = arm_obj
            c.subtarget = subtarget_name
            c.target_space = "LOCAL"
            c.owner_space = "LOCAL"
            c.mix_mode = "ADD"
            c.influence = 0.5
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, hand_by_side


# ---------------------------------------------------------------------------
# Weight assignment tailored to V4 structured shells
# ---------------------------------------------------------------------------

def assign_clean_weights(arm_obj: bpy.types.Object, retopo_objs: dict[str, bpy.types.Object], hand_by_side: dict[str, dict]) -> None:
    """Assign smooth cross-bleed-free vertex weights to all Retopo_* objects."""
    for name, obj in retopo_objs.items():
        # Preserve original non-rig vertex groups; add bone groups cleanly
        vg_cache = {vg.name: vg for vg in obj.vertex_groups}
        verts = obj.data.vertices

        if name in ("Retopo_Face", "Retopo_accessories"):
            if "Head" not in vg_cache:
                vg_cache["Head"] = obj.vertex_groups.new(name="Head")
            if len(verts) > 0:
                vg_cache["Head"].add(list(range(len(verts))), 1.0, "REPLACE")

        elif name == "Retopo_hair":
            shells = _connected_shells(obj)
            for sh in shells:
                idxs = sh["indices"]
                pts = sh["pts"]
                mn, mx, mid = sh["min"], sh["max"], sh["center"]
                if float(mx[2]) >= 0.94 or float(mn[2]) > 0.76:
                    for vi in idxs:
                        _set_vert_weights(obj, vg_cache, vi, {"Head": 1.0})
                else:
                    side = _side_from_x(float(mid[0]))
                    for vi, p in zip(idxs, pts):
                        z = float(p[2])
                        w1 = 1.0 - _blend_step(z, 0.840, 0.880)
                        w2 = 1.0 - _blend_step(z, 0.765, 0.815)
                        w3 = 1.0 - _blend_step(z, 0.695, 0.740)
                        _set_vert_weights(
                            obj,
                            vg_cache,
                            vi,
                            {
                                "Head": 1.0 - w1,
                                f"HairTail_1.{side}": max(0.0, w1 - w2),
                                f"HairTail_2.{side}": max(0.0, w2 - w3),
                                f"HairTail_3.{side}": w3,
                            },
                        )

        elif name == "Retopo_body_skin":
            vg_by_idx = {vg.index: vg.name for vg in obj.vertex_groups}
            shells = _connected_shells(obj)
            for sh in shells:
                idxs = sh["indices"]
                pts = sh["pts"]
                mn, mx, mid, sz = sh["min"], sh["max"], sh["center"], sh["size"]
                side = _side_from_x(float(mid[0]))
                if abs(float(mid[0])) < 0.04 and float(mid[2]) > 0.70:
                    # Neck tube
                    for vi, p in zip(idxs, pts):
                        z = float(p[2])
                        if z <= 0.776:
                            w_nk = _blend_step(z, 0.758, 0.776)
                            _set_vert_weights(obj, vg_cache, vi, {"Chest": 1.0 - w_nk, "Neck": w_nk})
                        else:
                            w_hd = _blend_step(z, 0.776, 0.793)
                            _set_vert_weights(obj, vg_cache, vi, {"Neck": 1.0 - w_hd, "Head": w_hd})
                elif float(sz[2]) > 0.20 and float(mid[2]) < 0.50:
                    # Leg tube (Hips -> UpperLeg -> LowerLeg_Helper -> LowerLeg: round front helper + crisp 2-bone back V-crease)
                    knee_pivots = _detect_knee_pivots_z(obj)
                    k_z = knee_pivots[side]
                    kp_y = float((arm_obj.matrix_world @ arm_obj.data.bones[f"LowerLeg.{side}"].head_local).y)
                    for vi, p in zip(idxs, pts):
                        z = float(p[2])
                        if z > 0.425:
                            w_ul = 1.0 - _blend_step(z, 0.435, 0.480) * 0.45
                            _set_vert_weights(obj, vg_cache, vi, {f"UpperLeg.{side}": w_ul, "Hips": 1.0 - w_ul})
                        else:
                            t_k = z - k_z
                            y_back = _smoothstep01((float(p[1]) - (kp_y - 0.008)) / 0.026)
                            # Front (stretching side): half-angle helper over +-48mm keeps kneecap round
                            kb_f = 0.048
                            u_f = min(1.0, abs(t_k) / kb_f)
                            sw_f = u_f * u_f * (3.0 - 2.0 * u_f)
                            hw_f = 1.0 - sw_f
                            wu_f, wh_f, wl_f = (sw_f, hw_f, 0.0) if t_k >= 0.0 else (0.0, hw_f, sw_f)
                            # Back (compressing side): direct 2-bone crisp V-crease over +-18mm (eliminates U-scoop)
                            kb_b = 0.018
                            u_b = _smoothstep01(0.5 + 0.5 * (t_k / kb_b))
                            wu_b, wh_b, wl_b = u_b, 0.0, 1.0 - u_b
                            _set_vert_weights(
                                obj,
                                vg_cache,
                                vi,
                                {
                                    f"UpperLeg.{side}": (1.0 - y_back) * wu_f + y_back * wu_b,
                                    f"LowerLeg_Helper.{side}": (1.0 - y_back) * wh_f + y_back * wh_b,
                                    f"LowerLeg.{side}": (1.0 - y_back) * wl_f + y_back * wl_b,
                                },
                            )
                else:
                    # Hand shell
                    hm = hand_by_side.get(side, {})
                    wrist_x = abs(float(hm.get("wrist_center", [0.285])[0]))
                    fingers_info = hm.get("fingers", {})
                    fmap = {
                        "finger_thumb": ("Thumb", fingers_info.get("thumb")),
                        "finger_index": ("Index", fingers_info.get("index")),
                        "finger_middle": ("Middle", fingers_info.get("middle")),
                        "finger_ring": ("Ring", fingers_info.get("ring")),
                        "finger_pinky": ("Pinky", fingers_info.get("pinky")),
                    }
                    for vi in idxs:
                        v = verts[vi]
                        vgs = {vg_by_idx[g.group]: g.weight for g in v.groups if g.group in vg_by_idx and g.weight > 0.05}
                        # Detect strongest finger group
                        best_f = None
                        best_fw = 0.0
                        for fvg, fw in vgs.items():
                            if fvg in fmap and fw > best_fw:
                                best_f = fvg
                                best_fw = fw
                        if best_f is not None and fmap[best_f][1] is not None:
                            ftitle, fd = fmap[best_f]
                            b_pt = Vector(fd["base"])
                            t_pt = Vector(fd["tip"])
                            ax = t_pt - b_pt
                            ax_len2 = max(ax.length_squared, 1e-8)
                            s_param = float((v.co - b_pt).dot(ax) / ax_len2)
                            w1 = _blend_step(s_param, 0.02, 0.17)
                            w2 = _blend_step(s_param, 0.38, 0.52)
                            w3 = _blend_step(s_param, 0.68, 0.81)
                            # Partition along [Hand, _1, _2, _3]
                            _set_vert_weights(
                                obj,
                                vg_cache,
                                vi,
                                {
                                    f"Hand.{side}": 1.0 - w1,
                                    f"{ftitle}_1.{side}": max(0.0, w1 - w2),
                                    f"{ftitle}_2.{side}": max(0.0, w2 - w3),
                                    f"{ftitle}_3.{side}": w3,
                                },
                            )
                        else:
                            ax_x = abs(float(v.co.x))
                            w_hand = _blend_step(ax_x, wrist_x - 0.010, wrist_x + 0.015)
                            _set_vert_weights(obj, vg_cache, vi, {f"LowerArm.{side}": 1.0 - w_hand, f"Hand.{side}": w_hand})

        elif name == "Retopo_clothes":
            shells = _connected_shells(obj)
            for sh in shells:
                idxs = sh["indices"]
                pts = sh["pts"]
                mn, mx, mid, sz = sh["min"], sh["max"], sh["center"], sh["size"]
                is_separate_sleeve = abs(float(mid[0])) >= 0.12 and float(sz[0]) >= 0.20 and float(sz[2]) < 0.20
                is_stitched_main = float(sz[0]) >= 0.42 and float(mn[2]) <= 0.46
                is_collar = float(mn[2]) >= 0.64 and float(mx[2]) >= 0.78

                def _arm_chain_weights(ax_v: float, side_k: str) -> dict[str, float]:
                    elbow_band = 0.052
                    if ax_v < 0.128:
                        w_ua = _blend_step(ax_v, 0.072, 0.118)
                        return {f"Shoulder.{side_k}": 1.0 - w_ua, f"UpperArm.{side_k}": w_ua}
                    if ax_v < 0.260:
                        t_e = ax_v - 0.205
                        u_e = min(1.0, abs(t_e) / elbow_band)
                        side_w = u_e * u_e * (3.0 - 2.0 * u_e)
                        help_w = 1.0 - side_w
                        if t_e < 0.0:
                            return {f"UpperArm.{side_k}": side_w, f"LowerArm_Helper.{side_k}": help_w}
                        return {f"LowerArm.{side_k}": side_w, f"LowerArm_Helper.{side_k}": help_w}
                    w_hd = _blend_step(ax_v, 0.285, 0.340) * 0.25
                    return {f"LowerArm.{side_k}": 1.0 - w_hd, f"Hand.{side_k}": w_hd}

                if is_separate_sleeve:
                    side = _side_from_x(float(mid[0]))
                    for vi, p in zip(idxs, pts):
                        ax = abs(float(p[0]))
                        if ax < 0.105:
                            w_sh = _blend_step(ax, 0.082, 0.105)
                            _set_vert_weights(obj, vg_cache, vi, {"Chest": 1.0 - w_sh, f"Shoulder.{side}": w_sh})
                        else:
                            _set_vert_weights(obj, vg_cache, vi, _arm_chain_weights(ax, side))
                else:
                    # Stitched torso+sleeves or coat detail attachments (collar/pockets/ribbon/clasps)
                    for vi, p in zip(idxs, pts):
                        x, y, z = float(p[0]), float(p[1]), float(p[2])
                        ax = abs(x)
                        if z <= 0.560:
                            w_sp = _blend_step(z, 0.495, 0.560)
                            base_w = {"Hips": 1.0 - w_sp, "Spine": w_sp}
                        else:
                            w_ch = _blend_step(z, 0.580, 0.640)
                            base_w = {"Spine": 1.0 - w_ch, "Chest": w_ch}

                        if z < 0.495:
                            w_skirt = (1.0 - _blend_step(z, 0.375, 0.495)) * 0.95
                            fx = _smoothstep01((x + 0.04) / 0.08)
                            rx = 1.0 - fx
                            fy = _smoothstep01((-y + 0.04) / 0.08)
                            by = 1.0 - fy
                            base_w = {
                                "Hips": 1.0 - w_skirt,
                                "SkirtFront.L": w_skirt * fx * fy,
                                "SkirtFront.R": w_skirt * rx * fy,
                                "SkirtBack.L": w_skirt * fx * by,
                                "SkirtBack.R": w_skirt * rx * by,
                            }

                        # Central line (|x| <= 0.060) receives ZERO shoulder/arm weight to keep toggle placket clean
                        if is_stitched_main and ax > 0.060 and z > 0.646:
                            w_arm = _blend_step(ax, 0.060, 0.110) * _blend_step(z, 0.646, 0.678)
                            if w_arm > 1e-4:
                                side = _side_from_x(x)
                                arm_w = _arm_chain_weights(ax, side)
                                mixed = {k: v * (1.0 - w_arm) for k, v in base_w.items()}
                                for ak, av in arm_w.items():
                                    mixed[ak] = mixed.get(ak, 0.0) + av * w_arm
                                base_w = mixed
                        elif not is_stitched_main and not is_collar and z >= 0.680 and ax >= 0.080:
                            side = _side_from_x(x)
                            w_sh = _blend_step(ax, 0.080, 0.110) * _blend_step(z, 0.680, 0.735) * 0.35
                            ch_v = base_w.get("Chest", 0.0)
                            base_w["Chest"] = ch_v * (1.0 - w_sh)
                            base_w[f"Shoulder.{side}"] = w_sh

                        if is_collar and z >= 0.755:
                            w_nk = _blend_step(z, 0.755, 0.815) * 0.35
                            ch_v = base_w.get("Chest", 0.0)
                            base_w["Chest"] = ch_v * (1.0 - w_nk)
                            base_w["Neck"] = w_nk

                        _set_vert_weights(obj, vg_cache, vi, base_w)

        elif name == "Retopo_shoes_socks":
            shells = _connected_shells(obj)
            for sh in shells:
                idxs = sh["indices"]
                pts = sh["pts"]
                mn, mid = sh["min"], sh["center"]
                side = _side_from_x(float(mid[0]))
                if float(mn[2]) >= 0.115:
                    # Sock tube
                    for vi in idxs:
                        _set_vert_weights(obj, vg_cache, vi, {f"LowerLeg.{side}": 1.0})
                else:
                    # Boot + decorative bow
                    for vi, p in zip(idxs, pts):
                        y, z = float(p[1]), float(p[2])
                        w_ankle = _blend_step(z, 0.045, 0.088)
                        w_foot = 1.0 - w_ankle
                        w_toe = _blend_step(-y, 0.045, 0.072) * (1.0 - _blend_step(z, 0.032, 0.055))
                        f_main = max(0.0, w_foot * (1.0 - w_toe))
                        f_toe = max(0.0, w_foot * w_toe)
                        _set_vert_weights(
                            obj,
                            vg_cache,
                            vi,
                            {f"LowerLeg.{side}": w_ankle, f"Foot.{side}": f_main, f"Toe.{side}": f_toe},
                        )

        # Attach Armature modifier (standard LBS first)
        for m in list(obj.modifiers):
            if m.type == "ARMATURE":
                obj.modifiers.remove(m)
        amod = obj.modifiers.new(name="TestArmature", type="ARMATURE")
        amod.object = arm_obj
        amod.use_deform_preserve_volume = False


# ---------------------------------------------------------------------------
# Pose evaluation & deformation measurement
# ---------------------------------------------------------------------------

def _evaluated_verts_and_areas(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    flat = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    mw = np.asarray(obj.matrix_world, dtype=np.float64)
    pts = flat.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    areas = np.empty(len(me.polygons), dtype=np.float64)
    me.polygons.foreach_get("area", areas)
    ev.to_mesh_clear()
    return pts, areas


def _reset_pose(arm_obj: bpy.types.Object, face_obj: bpy.types.Object | None) -> None:
    ident = Matrix.Identity(4)
    for pb in arm_obj.pose.bones:
        pb.matrix_basis = ident
    if face_obj is not None and face_obj.data.shape_keys is not None:
        for kb in face_obj.data.shape_keys.key_blocks:
            if kb.name != "Basis":
                kb.value = 0.0
    bpy.context.view_layer.update()


def _apply_pose_steps(
    arm_obj: bpy.types.Object,
    face_obj: bpy.types.Object | None,
    steps: list[tuple[str, str, float]],
    shape_keys: dict[str, float] | None = None,
) -> dict[str, list[float]]:
    """Apply hierarchical rotations in parent-to-child order using rig-space axes."""
    _reset_pose(arm_obj, face_obj)
    world = arm_obj.matrix_world
    tail_motions: dict[str, list[float]] = {}
    for bname, axis_str, deg in steps:
        pb = arm_obj.pose.bones[bname]
        tail0 = world @ arm_obj.data.bones[bname].tail_local
        cur = pb.matrix.copy()
        head = cur.translation.copy()
        if axis_str.startswith("axis:"):
            # Custom vector axis in rig space, e.g. 'axis:-0.4,-0.8,0.4'
            ax_vals = [float(v) for v in axis_str[5:].split(",")]
            turn = Matrix.Rotation(math.radians(float(deg)), 4, Vector(ax_vals).normalized())
        else:
            turn = Matrix.Rotation(math.radians(float(deg)), 4, axis_str.upper())
        pb.matrix = Matrix.Translation(head) @ turn @ Matrix.Translation(-head) @ cur
        bpy.context.view_layer.update()
        tail1 = world @ pb.tail
        delta = tail1 - tail0
        tail_motions[bname] = [round(float(delta.x), 4), round(float(delta.y), 4), round(float(delta.z), 4)]
    if shape_keys and face_obj is not None and face_obj.data.shape_keys is not None:
        kbs = face_obj.data.shape_keys.key_blocks
        for kname, val in shape_keys.items():
            if kname in kbs:
                kbs[kname].value = float(val)
        bpy.context.view_layer.update()
    return tail_motions


def _measure_pose(
    arm_obj: bpy.types.Object,
    retopo_objs: dict[str, bpy.types.Object],
    rest_data: dict[str, dict],
    pivot_bone: str | None,
    target_meshes: tuple[str, ...],
    radius_mm: float = 55.0,
) -> dict:
    world = arm_obj.matrix_world
    centre0 = None
    centre1 = None
    if pivot_bone is not None:
        centre0 = np.asarray(world @ arm_obj.data.bones[pivot_bone].head_local, dtype=np.float64)
        centre1 = np.asarray(world @ arm_obj.pose.bones[pivot_bone].head, dtype=np.float64)

    mesh_stats: dict[str, dict] = {}
    warnings: list[str] = []
    for mname in target_meshes:
        obj = retopo_objs[mname]
        rest_pts = rest_data[mname]["pts"]
        rest_areas = rest_data[mname]["areas"]
        edges = rest_data[mname]["edges"]

        posed_pts, posed_areas = _evaluated_verts_and_areas(obj)

        # Edge stretch/shrink
        l0 = np.linalg.norm(rest_pts[edges[:, 0]] - rest_pts[edges[:, 1]], axis=1)
        l1 = np.linalg.norm(posed_pts[edges[:, 0]] - posed_pts[edges[:, 1]], axis=1)
        usable = l0 > 0.0005
        ratio = np.ones(len(edges), dtype=np.float64)
        ratio[usable] = l1[usable] / l0[usable]
        stretched = int(np.sum(usable & (ratio > 1.75)))
        shrunk = int(np.sum(usable & (ratio < 0.40)))
        edge_max = round(float(ratio[usable].max()), 3) if np.any(usable) else 1.0
        edge_min = round(float(ratio[usable].min()), 3) if np.any(usable) else 1.0

        # Face degeneracy / extreme area collapse
        valid_fa = rest_areas > 1e-10
        degen_faces = int(np.sum(posed_areas <= 1e-10))
        fa_ratio = np.where(valid_fa, posed_areas / np.maximum(rest_areas, 1e-10), 1.0)
        collapsed_faces = int(np.sum(valid_fa & (fa_ratio < 0.15)))

        low_pct = None
        low_min = None
        near_cnt = 0
        if centre0 is not None and centre1 is not None:
            d0 = np.linalg.norm(rest_pts - centre0, axis=1)
            reach = max(radius_mm / 1000.0, float(np.percentile(d0, 0.05)) * 1.6) if len(d0) else radius_mm / 1000.0
            idx = np.nonzero(d0 < reach)[0]
            near_cnt = int(len(idx))
            if near_cnt > 0:
                r0 = np.maximum(d0[idx], 1e-9)
                r1 = np.linalg.norm(posed_pts[idx] - centre1, axis=1)
                cr = r1 / r0
                low_pct = round(float(np.percentile(cr, 5.0)), 3)
                low_min = round(float(cr.min()), 3)
                if low_pct < 0.70:
                    warnings.append(f"{mname}: LBS distance_ratio_low={low_pct} (<0.70)")

        mesh_stats[mname] = {
            "near_verts": near_cnt,
            "distance_ratio_low_lbs": low_pct,
            "distance_ratio_min_lbs": low_min,
            "edge_ratio_max": edge_max,
            "edge_ratio_min": edge_min,
            "edges_stretched_gt_1_75": stretched,
            "edges_shrunk_lt_0_40": shrunk,
            "degenerate_faces": degen_faces,
            "collapsed_faces_lt_0_15": collapsed_faces,
        }
    return {"meshes": mesh_stats, "warnings": warnings}


def _check_thigh_coat_penetration(retopo_objs: dict[str, bpy.types.Object]) -> dict:
    """Measure true front-thigh poke-through above local coat hem at raised hip pose."""
    body_pts, _ = _evaluated_verts_and_areas(retopo_objs["Retopo_body_skin"])
    # Left leg vertices (x > 0.005, z < 0.55)
    leg_mask = (body_pts[:, 0] > 0.005) & (body_pts[:, 2] < 0.55)
    leg_pts = body_pts[leg_mask]

    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    cl_ev = retopo_objs["Retopo_clothes"].evaluated_get(deps)
    cl_me = cl_ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(cl_me)
    bm.faces.ensure_lookup_table()
    # Estimate local front coat hem Z height from left-front coat bottom faces
    coat_front_zs = [v.co.z for v in bm.verts if v.co.x > 0.0 and v.co.y < -0.02 and 0.34 <= v.co.z <= 0.50]
    hem_z = float(np.percentile(coat_front_zs, 5.0)) if coat_front_zs else 0.41
    bvh = BVHTree.FromBMesh(bm)
    front_poke = 0
    min_signed = 1.0
    for p in leg_pts:
        vp = Vector(p.tolist())
        loc, nrm, _, d = bvh.find_nearest(vp)
        if loc is not None and nrm is not None and d is not None:
            signed = float((vp - loc).dot(nrm))
            # Check vertices genuinely above local coat hem (vp.z > hem_z + 0.015) poking outside (-Y front)
            if vp.z > hem_z + 0.015 and signed > 0.003 and vp.y < -0.05:
                front_poke += 1
            if vp.z > hem_z + 0.015:
                min_signed = min(min_signed, signed)
    bm.free()
    cl_ev.to_mesh_clear()
    return {"coat_hem_z": round(hem_z, 4), "front_thigh_poke_verts": front_poke, "min_signed_dist": round(float(min_signed), 4)}


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _ensure_render_setup():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24

    col = bpy.data.collections.new("__RigTestSetup")
    scene.collection.children.link(col)

    cam_data = bpy.data.cameras.new("__RigTestCam")
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("__RigTestCam", cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj

    def _add_light(name, energy, loc, target, size):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(target) - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        col.objects.link(lo)
        return lo

    _add_light("__Key", 45.0, (1.2, -1.8, 1.8), (0.0, 0.0, 0.55), 1.8)
    _add_light("__Fill", 25.0, (-1.6, -1.6, 1.0), (0.0, 0.0, 0.55), 2.5)
    _add_light("__Rim", 30.0, (0.0, 1.8, 1.4), (0.0, 0.0, 0.55), 1.6)

    world = bpy.data.worlds.new("__RigTestWorld")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = (0.20, 0.22, 0.25, 1.0)
            bg.inputs["Strength"].default_value = 0.85
    scene.world = world

    solid_mat = bpy.data.materials.new("__RigSolid")
    nt = solid_mat.node_tree
    if nt is None:
        solid_mat.use_nodes = True
        nt = solid_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.76, 0.73, 0.71, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    wire_mat = bpy.data.materials.new("__RigWire")
    nt2 = wire_mat.node_tree
    if nt2 is None:
        wire_mat.use_nodes = True
        nt2 = wire_mat.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    em = nt2.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.04, 0.09, 0.22, 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt2.links.new(em.outputs["Emission"], out2.inputs["Surface"])

    return col, cam_obj, solid_mat, wire_mat


def _make_animated_wire_overlays(
    retopo_objs: dict[str, bpy.types.Object],
    col: bpy.types.Collection,
    solid_mat: bpy.types.Material,
    wire_mat: bpy.types.Material,
    thickness: float = 0.00055,
) -> list[bpy.types.Object]:
    wires: list[bpy.types.Object] = []
    for name, src in retopo_objs.items():
        dup = src.copy()
        dup.data = src.data.copy()
        dup.name = f"__Wire_{name}"
        col.objects.link(dup)
        dup.data.materials.clear()
        dup.data.materials.append(solid_mat)
        dup.data.materials.append(wire_mat)
        for p in dup.data.polygons:
            p.material_index = 0
        wf = dup.modifiers.new("WireOverlay", type="WIREFRAME")
        wf.thickness = thickness
        wf.use_replace = False
        wf.use_even_offset = True
        wf.material_offset = 1
        wires.append(dup)
    return wires


def _sync_wire_shapekeys(retopo_objs: dict[str, bpy.types.Object], wires: list[bpy.types.Object]) -> None:
    src = retopo_objs.get("Retopo_Face")
    wface = next((w for w in wires if w.name == "__Wire_Retopo_Face"), None)
    if src is None or wface is None or src.data.shape_keys is None or wface.data.shape_keys is None:
        return
    sk_src = src.data.shape_keys.key_blocks
    sk_w = wface.data.shape_keys.key_blocks
    for kb in sk_src:
        if kb.name in sk_w:
            sk_w[kb.name].value = kb.value
    bpy.context.view_layer.update()


def _aim_ortho(cam_obj: bpy.types.Object, target: tuple[float, float, float], az_deg: float, el_deg: float, ortho_scale: float, dist: float = 3.0) -> None:
    t = Vector(target)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    cam_obj.location = t + d * dist
    cam_obj.rotation_euler = (t - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.ortho_scale = ortho_scale


def _render_tile_and_stitch(
    panels: list[tuple[callable, str]],
    out_path: Path,
    grid: tuple[int, int],
    panel_size: int = 512,
) -> None:
    cols, rows = grid
    scene = bpy.context.scene
    scene.render.resolution_x = panel_size
    scene.render.resolution_y = panel_size
    scene.render.resolution_percentage = 100
    tmp_dir = out_path.parent / "_tmp_tiles"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    canvas = np.zeros((rows * panel_size, cols * panel_size, 4), dtype=np.float32)

    for idx, (setup_fn, _label) in enumerate(panels):
        setup_fn()
        bpy.context.view_layer.update()
        tile_file = tmp_dir / f"tile_{idx}.png"
        scene.render.filepath = str(tile_file)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(tile_file))
        arr = np.empty(panel_size * panel_size * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        bpy.data.images.remove(img)
        tile = arr.reshape((panel_size, panel_size, 4))
        r = idx // cols
        c = idx % cols
        # Image array Y=0 is bottom in Blender
        y0 = (rows - 1 - r) * panel_size
        x0 = c * panel_size
        canvas[y0 : y0 + panel_size, x0 : x0 + panel_size, :] = tile

    out_img = bpy.data.images.new("__StitchOut", width=cols * panel_size, height=rows * panel_size, alpha=True, float_buffer=False)
    out_img.colorspace_settings.name = "sRGB"
    out_img.pixels.foreach_set(np.clip(canvas, 0.0, 1.0).ravel())
    out_img.filepath_raw = str(out_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Test rig & bend verification for Lida Retopo & Bake V4.")
    parser.add_argument("--input", default="output_demo/retopo_baked.blend")
    parser.add_argument("--output-dir", default="output_demo/rig_test")
    args = parser.parse_args(argv)

    in_path = Path(args.input).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(in_path))

    # Hide Source_HighPoly unconditionally
    src_col = bpy.data.collections.get("Source_HighPoly")
    if src_col is not None:
        src_col.hide_viewport = True
        src_col.hide_render = True
        for o in src_col.objects:
            o.hide_viewport = True
            o.hide_render = True

    ret_col = bpy.data.collections.get("Retopo_Candidate")
    retopo_objs = {o.name: o for o in ret_col.objects if o.type == "MESH"}
    face_obj = retopo_objs.get("Retopo_Face")

    arm_obj, hand_by_side = create_test_armature(retopo_objs)
    assign_clean_weights(arm_obj, retopo_objs, hand_by_side)

    # Capture rest geometry + edges before posing
    _reset_pose(arm_obj, face_obj)
    rest_data: dict[str, dict] = {}
    for mname, obj in retopo_objs.items():
        pts, areas = _evaluated_verts_and_areas(obj)
        edges = np.array([e.vertices[:] for e in obj.data.edges], dtype=np.int32).reshape(-1, 2)
        rest_data[mname] = {"pts": pts, "areas": areas, "edges": edges}

    # Define pose suite
    pose_specs = [
        {
            "name": "knee_90",
            "pivot": "LowerLeg.L",
            "meshes": ("Retopo_body_skin",),
            "steps": [("LowerLeg.L", "X", 90.0)],
            "radius_mm": 55.0,
        },
        {
            "name": "knee_125",
            "pivot": "LowerLeg.L",
            "meshes": ("Retopo_body_skin",),
            "steps": [("LowerLeg.L", "X", 125.0)],
            "radius_mm": 55.0,
        },
        {
            "name": "hip_walk_55",
            "pivot": "UpperLeg.L",
            "meshes": ("Retopo_body_skin", "Retopo_clothes"),
            "steps": [
                ("UpperLeg.L", "X", -55.0),
                ("LowerLeg.L", "X", 35.0),
                ("SkirtFront.L", "X", -52.0),
                ("SkirtFront.L", "Y", -12.0),
            ],
            "radius_mm": 75.0,
        },
        {
            "name": "shoulder_down_65",
            "pivot": "UpperArm.L",
            "meshes": ("Retopo_clothes", "Retopo_hair"),
            "steps": [
                ("Shoulder.L", "Y", 10.0),
                ("UpperArm.L", "Y", 64.0),
                ("Shoulder.R", "Y", -10.0),
                ("UpperArm.R", "Y", -64.0),
                ("HairTail_1.L", "Y", -20.0),
                ("HairTail_1.L", "X", -14.0),
                ("HairTail_2.L", "Y", -10.0),
                ("HairTail_1.R", "Y", 20.0),
                ("HairTail_1.R", "X", -14.0),
                ("HairTail_2.R", "Y", 10.0),
            ],
            "radius_mm": 60.0,
        },
        {
            "name": "shoulder_fwd_60",
            "pivot": "UpperArm.L",
            "meshes": ("Retopo_clothes",),
            "steps": [("Shoulder.L", "Z", -12.0), ("UpperArm.L", "Z", -60.0)],
            "radius_mm": 60.0,
        },
        {
            "name": "elbow_90",
            "pivot": "LowerArm.L",
            "meshes": ("Retopo_clothes",),
            "steps": [("LowerArm.L", "Z", -90.0)],
            "radius_mm": 55.0,
        },
        {
            "name": "elbow_120",
            "pivot": "LowerArm.L",
            "meshes": ("Retopo_clothes",),
            "steps": [("LowerArm.L", "Z", -120.0)],
            "radius_mm": 55.0,
        },
        {
            "name": "wrist_flex_45",
            "pivot": "Hand.L",
            "meshes": ("Retopo_body_skin", "Retopo_clothes"),
            "steps": [("Hand.L", "Y", 45.0)],
            "radius_mm": 40.0,
        },
        {
            "name": "fingers_fist",
            "pivot": "Index_2.L",
            "meshes": ("Retopo_body_skin",),
            "steps": [
                ("Thumb_1.L", "axis:0.0,0.707,0.707", 35.0),
                ("Thumb_2.L", "axis:0.0,0.707,0.707", 38.0),
                ("Thumb_3.L", "axis:0.0,0.707,0.707", 28.0),
                ("Index_1.L", "axis:0.0,0.9986,0.0523", 62.0),
                ("Index_2.L", "axis:0.0,0.9945,0.1045", 72.0),
                ("Index_3.L", "axis:0.0,0.9877,0.1564", 48.0),
                ("Middle_1.L", "Y", 65.0),
                ("Middle_2.L", "Y", 74.0),
                ("Middle_3.L", "Y", 48.0),
                ("Ring_1.L", "axis:0.0,0.9986,-0.0523", 62.0),
                ("Ring_2.L", "axis:0.0,0.9945,-0.1045", 72.0),
                ("Ring_3.L", "axis:0.0,0.9877,-0.1564", 48.0),
                ("Pinky_1.L", "axis:0.0,0.9945,-0.1045", 60.0),
                ("Pinky_2.L", "axis:0.0,0.9816,-0.1908", 70.0),
                ("Pinky_3.L", "axis:0.0,0.9659,-0.2588", 46.0),
            ],
            "radius_mm": 16.0,
        },
        {
            "name": "waist_bow_35",
            "pivot": "Chest",
            "meshes": ("Retopo_clothes",),
            "steps": [("Spine", "X", 15.0), ("Chest", "X", 20.0)],
            "radius_mm": 90.0,
        },
        {
            "name": "waist_twist_30",
            "pivot": "Chest",
            "meshes": ("Retopo_clothes",),
            "steps": [("Spine", "Z", 15.0), ("Chest", "Z", 15.0)],
            "radius_mm": 90.0,
        },
        {
            "name": "ankle_plantar_35",
            "pivot": "Foot.L",
            "meshes": ("Retopo_shoes_socks",),
            "steps": [("Foot.L", "X", 35.0)],
            "radius_mm": 50.0,
        },
        {
            "name": "ankle_dorsi_25",
            "pivot": "Foot.L",
            "meshes": ("Retopo_shoes_socks",),
            "steps": [("Foot.L", "X", -25.0)],
            "radius_mm": 50.0,
        },
        {
            "name": "toe_lift_35",
            "pivot": "Toe.L",
            "meshes": ("Retopo_shoes_socks",),
            "steps": [("Toe.L", "X", -35.0)],
            "radius_mm": 35.0,
        },
        {
            "name": "neck_head_pose",
            "pivot": "Neck",
            "meshes": ("Retopo_body_skin", "Retopo_Face"),
            "steps": [("Neck", "X", 12.0), ("Neck", "Z", 18.0), ("Head", "X", 10.0), ("Head", "Z", 12.0)],
            "shape_keys": {"mouth_open_aa": 0.75, "eye_blink": 0.35},
            "radius_mm": 50.0,
        },
    ]

    full_action_steps = [
        ("Spine", "Z", 8.0),
        ("Spine", "X", 6.0),
        ("Chest", "Z", 10.0),
        ("Neck", "Z", -12.0),
        ("Head", "X", 6.0),
        ("Head", "Y", -8.0),
        ("Shoulder.L", "Y", 10.0),
        ("UpperArm.L", "Y", 58.0),
        ("UpperArm.L", "Z", -22.0),
        ("LowerArm.L", "Z", -82.0),
        ("Hand.L", "Y", 18.0),
        ("Index_1.L", "Y", 45.0),
        ("Index_2.L", "Y", 55.0),
        ("Middle_1.L", "Y", 55.0),
        ("Middle_2.L", "Y", 65.0),
        ("Ring_1.L", "Y", 60.0),
        ("Ring_2.L", "Y", 70.0),
        ("Pinky_1.L", "Y", 65.0),
        ("Pinky_2.L", "Y", 75.0),
        ("Shoulder.R", "Y", -10.0),
        ("UpperArm.R", "Y", -60.0),
        ("LowerArm.R", "Z", 35.0),
        ("UpperLeg.L", "X", -35.0),
        ("LowerLeg.L", "X", 75.0),
        ("Foot.L", "X", 20.0),
        ("SkirtFront.L", "X", -36.0),
        ("SkirtFront.L", "Y", -8.0),
        ("HairTail_1.L", "Y", -18.0),
        ("HairTail_1.L", "X", -14.0),
        ("HairTail_2.L", "Y", -10.0),
        ("HairTail_1.R", "Y", 18.0),
        ("HairTail_1.R", "X", -14.0),
        ("HairTail_2.R", "Y", 10.0),
        ("UpperLeg.R", "X", 12.0),
        ("LowerLeg.R", "X", 15.0),
    ]

    report_poses: dict[str, dict] = {}
    all_warnings: list[str] = []

    for spec in pose_specs:
        tm = _apply_pose_steps(arm_obj, face_obj, spec["steps"], spec.get("shape_keys"))
        res = _measure_pose(
            arm_obj,
            retopo_objs,
            rest_data,
            spec["pivot"],
            spec["meshes"],
            radius_mm=float(spec["radius_mm"]),
        )
        # Also evaluate DQS reference volume preservation
        for mn in spec["meshes"]:
            retopo_objs[mn].modifiers["TestArmature"].use_deform_preserve_volume = True
        bpy.context.view_layer.update()
        dqs_res = _measure_pose(
            arm_obj,
            retopo_objs,
            rest_data,
            spec["pivot"],
            spec["meshes"],
            radius_mm=float(spec["radius_mm"]),
        )
        for mn in spec["meshes"]:
            retopo_objs[mn].modifiers["TestArmature"].use_deform_preserve_volume = False
            res["meshes"][mn]["distance_ratio_low_dqs"] = dqs_res["meshes"][mn]["distance_ratio_low_lbs"]

        res["tail_motions"] = tm
        if spec["name"] == "hip_walk_55":
            res["thigh_coat_clearance"] = _check_thigh_coat_penetration(retopo_objs)
        report_poses[spec["name"]] = res
        all_warnings.extend(res["warnings"])

    # Measure full action pose
    tm_full = _apply_pose_steps(arm_obj, face_obj, full_action_steps, {"mouth_open_aa": 0.45, "mouth_smile_test": 0.65})
    full_res = _measure_pose(
        arm_obj,
        retopo_objs,
        rest_data,
        None,
        tuple(retopo_objs.keys()),
    )
    full_res["tail_motions"] = tm_full
    report_poses["full_action_pose"] = full_res

    # Sanity checks on anatomical bend direction
    assert report_poses["knee_90"]["tail_motions"]["LowerLeg.L"][1] > 0.12, f"Knee direction inverted: {report_poses['knee_90']['tail_motions']}"
    assert report_poses["elbow_90"]["tail_motions"]["LowerArm.L"][1] < -0.05, f"Elbow direction inverted: {report_poses['elbow_90']['tail_motions']}"
    assert report_poses["hip_walk_55"]["tail_motions"]["UpperLeg.L"][1] < -0.08, f"Hip raise direction inverted: {report_poses['hip_walk_55']['tail_motions']}"

    # Render diagnostic multi-panel images
    setup_col, cam_obj, solid_mat, wire_mat = _ensure_render_setup()
    wires = _make_animated_wire_overlays(retopo_objs, setup_col, solid_mat, wire_mat)
    orig_objs = list(retopo_objs.values())

    def _show_textured():
        for o in orig_objs:
            o.hide_render = False
            o.hide_viewport = False
        for w in wires:
            w.hide_render = True
            w.hide_viewport = True

    def _show_wire():
        for o in orig_objs:
            o.hide_render = True
            o.hide_viewport = True
        for w in wires:
            w.hide_render = False
            w.hide_viewport = False
        _sync_wire_shapekeys(retopo_objs, wires)

    def _make_pose_panel(steps, target, az, el, scale, mode="wire", sk=None):
        def _fn():
            _apply_pose_steps(arm_obj, face_obj, steps, sk)
            _aim_ortho(cam_obj, target, az, el, scale)
            if mode == "wire":
                _show_wire()
            else:
                _show_textured()
        return _fn

    rendered_files: dict[str, str] = {}

    # 1. Full action pose (Front textured | 3/4 Wireframe)
    p1 = out_dir / "01_pose_full_action.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel(full_action_steps, (0.0, 0.0, 0.49), 0.0, 5.0, 1.08, "tex", {"mouth_open_aa": 0.45, "mouth_smile_test": 0.65}), "tex"),
            (_make_pose_panel(full_action_steps, (0.0, 0.0, 0.49), 34.0, 10.0, 1.08, "wire", {"mouth_open_aa": 0.45, "mouth_smile_test": 0.65}), "wire"),
        ],
        p1,
        grid=(2, 1),
        panel_size=512,
    )
    rendered_files[p1.name] = str(p1)

    hip55_steps = next(s["steps"] for s in pose_specs if s["name"] == "hip_walk_55")
    sh_down = next(s["steps"] for s in pose_specs if s["name"] == "shoulder_down_65")

    # 2. Knees & hip bend
    p2 = out_dir / "02_bend_knees.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel([("LowerLeg.L", "X", 90.0)], (0.06, 0.02, 0.28), 88.0, 8.0, 0.36, "wire"), "k90_side"),
            (_make_pose_panel([("LowerLeg.L", "X", 125.0)], (0.06, 0.03, 0.30), 118.0, 12.0, 0.36, "wire"), "k125_back"),
            (_make_pose_panel([("LowerLeg.L", "X", 90.0)], (0.06, 0.02, 0.28), 45.0, 12.0, 0.38, "tex"), "k90_tex"),
            (_make_pose_panel(hip55_steps, (0.04, -0.06, 0.38), 55.0, 12.0, 0.48, "wire"), "hip55"),
        ],
        p2,
        grid=(2, 2),
        panel_size=512,
    )
    rendered_files[p2.name] = str(p2)

    # 3. Shoulders & Elbows
    p3 = out_dir / "03_bend_shoulders_elbows.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel(sh_down, (0.0, 0.0, 0.67), 16.0, 8.0, 0.56, "wire"), "sh_wire"),
            (_make_pose_panel(sh_down + [("LowerArm.L", "Z", -75.0)], (0.0, 0.0, 0.67), 18.0, 10.0, 0.56, "tex"), "sh_tex"),
            (_make_pose_panel([("LowerArm.L", "Z", -90.0)], (0.205, -0.02, 0.725), 25.0, 58.0, 0.30, "wire"), "el90_wire"),
            (_make_pose_panel([("LowerArm.L", "Z", -120.0)], (0.205, -0.02, 0.725), 22.0, 48.0, 0.30, "tex"), "el120_tex"),
        ],
        p3,
        grid=(2, 2),
        panel_size=512,
    )
    rendered_files[p3.name] = str(p3)

    # 4. Waist & Hip & Thigh-Coat
    bow_steps = [("Spine", "X", 15.0), ("Chest", "X", 20.0)]
    tw_steps = [("Spine", "Z", 15.0), ("Chest", "Z", 15.0)]
    p4 = out_dir / "04_bend_waist_hip.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel(bow_steps, (0.0, -0.04, 0.60), 82.0, 8.0, 0.52, "wire"), "bow_side"),
            (_make_pose_panel(bow_steps, (0.0, -0.04, 0.60), 28.0, 14.0, 0.52, "tex"), "bow_tex"),
            (_make_pose_panel(tw_steps, (0.0, 0.0, 0.60), 32.0, 14.0, 0.50, "wire"), "twist_wire"),
            (_make_pose_panel(hip55_steps, (0.02, -0.05, 0.42), 24.0, 8.0, 0.52, "tex"), "skirt_tex"),
        ],
        p4,
        grid=(2, 2),
        panel_size=512,
    )
    rendered_files[p4.name] = str(p4)

    # 5. Hands & 5 Fingers & Wrist
    fist_steps = next(s["steps"] for s in pose_specs if s["name"] == "fingers_fist")
    p5 = out_dir / "05_bend_hands_fingers.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel(fist_steps, (0.355, -0.005, 0.715), 25.0, 62.0, 0.22, "wire"), "fist_dorsal"),
            (_make_pose_panel(fist_steps, (0.355, -0.005, 0.715), 15.0, -72.0, 0.22, "wire"), "fist_palmar"),
            (_make_pose_panel(fist_steps, (0.355, -0.005, 0.715), 0.0, 8.0, 0.22, "wire"), "fist_front"),
            (_make_pose_panel([("Hand.L", "Y", 45.0)] + fist_steps, (0.350, -0.005, 0.715), 22.0, 32.0, 0.24, "tex"), "wrist_tex"),
        ],
        p5,
        grid=(2, 2),
        panel_size=512,
    )
    rendered_files[p5.name] = str(p5)

    # 6. Ankles & Toes
    p6 = out_dir / "06_bend_ankles_toes.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel([("Foot.L", "X", 35.0)], (0.072, -0.02, 0.075), 55.0, 12.0, 0.26, "wire"), "plantar_wire"),
            (_make_pose_panel([("Foot.L", "X", -25.0)], (0.072, -0.02, 0.075), 55.0, 12.0, 0.26, "wire"), "dorsi_wire"),
            (_make_pose_panel([("Toe.L", "X", -35.0)], (0.072, -0.04, 0.065), 62.0, 14.0, 0.24, "wire"), "toe_wire"),
            (_make_pose_panel([("Foot.L", "X", 30.0), ("Foot.R", "X", -20.0)], (0.0, -0.02, 0.08), 32.0, 16.0, 0.30, "tex"), "feet_tex"),
        ],
        p6,
        grid=(2, 2),
        panel_size=512,
    )
    rendered_files[p6.name] = str(p6)

    # 7. Neck, Head & Face Shapekeys
    nk_steps = next(s["steps"] for s in pose_specs if s["name"] == "neck_head_pose")
    nk_sk = {"mouth_open_aa": 0.75, "eye_blink": 0.35}
    p7 = out_dir / "07_bend_neck_head_face.png"
    _render_tile_and_stitch(
        [
            (_make_pose_panel(nk_steps, (0.0, -0.02, 0.84), 25.0, 6.0, 0.32, "tex", nk_sk), "head_tex"),
            (_make_pose_panel(nk_steps, (0.0, -0.02, 0.84), -28.0, 8.0, 0.32, "wire", nk_sk), "head_wire"),
        ],
        p7,
        grid=(2, 1),
        panel_size=512,
    )
    rendered_files[p7.name] = str(p7)

    # Leave blend in full action pose with original textured meshes visible and save rigged_test.blend
    _apply_pose_steps(arm_obj, face_obj, full_action_steps, {"mouth_open_aa": 0.45, "mouth_smile_test": 0.65})
    bpy.data.collections.remove(setup_col, do_unlink=True)
    for w in wires:
        if w.name in bpy.data.objects:
            bpy.data.objects.remove(w, do_unlink=True)
    for o in orig_objs:
        o.hide_render = False
        o.hide_viewport = False

    blend_out = out_dir / "rigged_test.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # Write JSON report
    rep = {
        "schema": "lida.rig_bend_test.v1",
        "input_blend": str(in_path),
        "output_blend": str(blend_out),
        "armature": arm_obj.name,
        "bone_count": len(arm_obj.data.bones),
        "poses": report_poses,
        "warnings": all_warnings,
        "rendered_files": rendered_files,
    }
    rep_path = out_dir / "rig_bend_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "warning" if all_warnings else "ok", "bones": len(arm_obj.data.bones), "warnings": len(all_warnings), "report": str(rep_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
