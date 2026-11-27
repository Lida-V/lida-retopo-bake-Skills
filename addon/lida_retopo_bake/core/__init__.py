# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""Shared constants and report helpers for Lida Retopo & Bake (V2)."""

from __future__ import annotations

SOURCE_COLLECTION = "Source_HighPoly"
RETOPO_COLLECTION = "Retopo_Candidate"

CATEGORIES = (
    "face",
    "hair",
    "body_skin",
    "clothes",
    "shoes_socks",
    "accessories",
    "debris",
)

ATLAS_MODES = ("BY_PART_ATLAS", "TWO_ATLAS", "SINGLE_ATLAS")
RETOPO_MODES = ("STRUCTURED_HYBRID", "CLEAN_QUAD", "VOXEL_QUADRIFLOW")

# Vertex group names (shrinkwrap & mouth)
VG_SW_FREE = "sw_free"
VG_SW_MOUTH_RIM = "sw_mouth_rim"
VG_SW_PROTECT = "sw_protect"
VG_MOUTH_UPPER = "mouth_upper_lip"
VG_MOUTH_LOWER = "mouth_lower_lip"
VG_MOUTH_CORNER_L = "mouth_corner_l"
VG_MOUTH_CORNER_R = "mouth_corner_r"
VG_MOUTH_INNER_FOLD = "mouth_inner_fold"
VG_MOUTH_CAVITY = "mouth_cavity_wall"
VG_MOUTH_TONGUE = "mouth_tongue"
VG_JAW_FIXED = "jaw_fixed"

# Vertex group names (eye & UV pre-unwrapped)
VG_EYE_RIM_L = "eye_rim_l"
VG_EYE_RIM_R = "eye_rim_r"
VG_EYE_UPPER_L = "eye_upper_l"
VG_EYE_LOWER_L = "eye_lower_l"
VG_EYE_UPPER_R = "eye_upper_r"
VG_EYE_LOWER_R = "eye_lower_r"
VG_EYE_INNER_WALL = "eye_inner_wall"
VG_EYE_BALL_L = "eye_ball_l"
VG_EYE_BALL_R = "eye_ball_r"
VG_UV_PREUNWRAPPED = "uv_preunwrapped"
VG_SKIP_SHRINKWRAP = "lida_skip_shrinkwrap"

# Vertex group names (hand & fingers)
VG_HAND_WRIST = "hand_wrist"
VG_HAND_PALM = "hand_palm"
VG_FINGER_THUMB = "finger_thumb"
VG_FINGER_INDEX = "finger_index"
VG_FINGER_MIDDLE = "finger_middle"
VG_FINGER_RING = "finger_ring"
VG_FINGER_PINKY = "finger_pinky"

# Material slot names (Face order: Face_Skin, Mouth_Interior, Mouth_Tongue, Eye_Surface)
MAT_FACE_SKIN = "Face_Skin"
MAT_MOUTH_INTERIOR = "Mouth_Interior"
MAT_MOUTH_TONGUE = "Mouth_Tongue"
MAT_EYE_SURFACE = "Eye_Surface"

UV_LAYER_NAME = "UVMap"


def make_report(
    schema: str,
    status: str = "ok",
    warnings: list[str] | None = None,
    unverified: list[str] | None = None,
    **extra,
) -> dict:
    """Create a standardized JSON-serializable report dictionary."""
    report = {
        "schema": str(schema),
        "status": str(status),
        "warnings": list(warnings) if warnings is not None else [],
        "unverified": list(unverified) if unverified is not None else [],
    }
    report.update(extra)
    return report


__all__ = [
    "SOURCE_COLLECTION",
    "RETOPO_COLLECTION",
    "CATEGORIES",
    "ATLAS_MODES",
    "RETOPO_MODES",
    "VG_SW_FREE",
    "VG_SW_MOUTH_RIM",
    "VG_SW_PROTECT",
    "VG_MOUTH_UPPER",
    "VG_MOUTH_LOWER",
    "VG_MOUTH_CORNER_L",
    "VG_MOUTH_CORNER_R",
    "VG_MOUTH_INNER_FOLD",
    "VG_MOUTH_CAVITY",
    "VG_MOUTH_TONGUE",
    "VG_JAW_FIXED",
    "VG_EYE_RIM_L",
    "VG_EYE_RIM_R",
    "VG_EYE_UPPER_L",
    "VG_EYE_LOWER_L",
    "VG_EYE_UPPER_R",
    "VG_EYE_LOWER_R",
    "VG_EYE_INNER_WALL",
    "VG_EYE_BALL_L",
    "VG_EYE_BALL_R",
    "VG_UV_PREUNWRAPPED",
    "VG_SKIP_SHRINKWRAP",
    "VG_HAND_WRIST",
    "VG_HAND_PALM",
    "VG_FINGER_THUMB",
    "VG_FINGER_INDEX",
    "VG_FINGER_MIDDLE",
    "VG_FINGER_RING",
    "VG_FINGER_PINKY",
    "MAT_FACE_SKIN",
    "MAT_MOUTH_INTERIOR",
    "MAT_MOUTH_TONGUE",
    "MAT_EYE_SURFACE",
    "UV_LAYER_NAME",
    "make_report",
]
