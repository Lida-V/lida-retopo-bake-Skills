# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Pure Python + NumPy tests for multi-archetype anime face raster landmark detection."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_PARENT = REPO_ROOT / "addon"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

from lida_retopo_bake.core.math_utils import detect_face_landmarks_from_raster  # noqa: E402


def _make_synthetic_anime_face(
    skin_rgb: tuple[float, float, float],
    eye_z_frac: float,
    eye_x_frac: float,
    eye_rx_frac: float,
    eye_rz_frac: float,
    eye_tilt: float,
    iris_rgb: tuple[float, float, float],
    mouth_z_frac: float,
    mouth_hw_frac: float,
    mouth_rgb: tuple[float, float, float],
    with_brows: bool = True,
    with_ears: bool = True,
    with_hair_shadow: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Render a synthetic 160x160 front face raster with ears, bangs shadow, brows, eyes, and mouth."""
    h = w = 160
    xs = np.linspace(-0.08, 0.08, w)
    zs = np.linspace(0.78, 0.94, h)
    gx, gz = np.meshgrid(xs, zs)

    cx = 0.0
    cz_head = 0.86
    half_w = 0.056
    half_h = 0.072

    # Tapered anime jaw + cranium silhouette
    zn = (gz - cz_head) / half_h
    taper = np.where(zn < 0.0, np.clip(1.0 + 0.55 * zn, 0.28, 1.0), np.sqrt(np.maximum(0.05, 1.0 - 0.35 * zn * zn)))
    rx_row = half_w * taper
    head_mask = ((gx - cx) / np.maximum(rx_row, 1e-4)) ** 2 + zn ** 2 <= 1.0

    # Deeper side ears protruding at mid-face
    ear_mask = np.zeros_like(head_mask)
    if with_ears:
        ear_l = ((gx + 0.062) / 0.010) ** 2 + ((gz - 0.848) / 0.018) ** 2 <= 1.0
        ear_r = ((gx - 0.062) / 0.010) ** 2 + ((gz - 0.848) / 0.018) ** 2 <= 1.0
        ear_mask = ear_l | ear_r

    valid = head_mask | ear_mask
    depth = np.full((h, w), np.nan, dtype=np.float64)
    nx_surf = np.clip((gx - cx) / np.maximum(rx_row, 1e-4), -1.0, 1.0)
    depth[head_mask] = -0.068 + 0.045 * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - 0.85 * nx_surf[head_mask] ** 2)))
    # Nose prominence around (0, 0.842)
    nose_z_true = 0.78 + 0.42 * 0.16
    nose_bump = 0.008 * np.exp(-0.5 * (((gx - cx) / 0.009) ** 2 + ((gz - nose_z_true) / 0.012) ** 2))
    depth[head_mask] -= nose_bump[head_mask]
    if with_ears:
        depth[ear_mask & (~head_mask)] = -0.025

    rgb = np.zeros((h, w, 3), dtype=np.float64)
    rgb[valid] = skin_rgb

    # Bangs shadow at very top of forehead
    if with_hair_shadow:
        bangs = valid & (gz >= 0.916)
        rgb[bangs] = np.asarray(skin_rgb) * 0.48
        if with_ears:
            rgb[ear_mask & (~head_mask)] = np.asarray(skin_rgb) * 0.72

    z_lo, z_hi = 0.78 + 0.06 * 0.16, 0.932
    head_h_true = z_hi - z_lo
    eye_z_true = z_lo + eye_z_frac * head_h_true
    eye_x_off = eye_x_frac * half_w
    eye_rx_true = eye_rx_frac * half_w
    eye_rz_true = eye_rz_frac * head_h_true
    mouth_z_true = z_lo + mouth_z_frac * head_h_true
    mouth_hw_true = mouth_hw_frac * half_w

    cos_t = math.cos(eye_tilt)
    sin_t = math.sin(eye_tilt)
    for sign in (-1.0, 1.0):
        ex_c = cx + sign * eye_x_off
        dx_e = gx - ex_c
        dz_e = gz - eye_z_true
        if sign < 0:
            ux = cos_t * dx_e - sin_t * dz_e
            uz = sin_t * dx_e + cos_t * dz_e
        else:
            ux = cos_t * dx_e + sin_t * dz_e
            uz = -sin_t * dx_e + cos_t * dz_e
        e_ell = (ux / eye_rx_true) ** 2 + (uz / eye_rz_true) ** 2
        sclera = head_mask & (e_ell <= 1.0)
        rgb[sclera] = (0.96, 0.97, 0.98)
        iris = head_mask & (((ux / (0.58 * eye_rx_true)) ** 2 + (uz / (0.82 * eye_rz_true)) ** 2) <= 1.0)
        rgb[iris] = iris_rgb
        pupil = head_mask & (((ux / (0.28 * eye_rx_true)) ** 2 + (uz / (0.42 * eye_rz_true)) ** 2) <= 1.0)
        rgb[pupil] = (0.10, 0.10, 0.14)
        lash = head_mask & (e_ell <= 1.08) & (e_ell >= 0.76) & (uz >= -0.15 * eye_rz_true)
        rgb[lash] = (0.14, 0.10, 0.10)

        if with_brows:
            brow_z = eye_z_true + eye_rz_true + 0.011
            brow = head_mask & (np.abs(gx - ex_c) <= eye_rx_true * 0.95) & (np.abs(gz - brow_z) <= 0.0018)
            rgb[brow] = (0.25, 0.18, 0.14)

    mouth = head_mask & (((gx - cx) / mouth_hw_true) ** 2 + ((gz - mouth_z_true) / 0.0022) ** 2 <= 1.0)
    rgb[mouth] = mouth_rgb

    truth = {
        "eye_lx": cx - eye_x_off,
        "eye_rx_pos": cx + eye_x_off,
        "eye_z": eye_z_true,
        "eye_tilt": eye_tilt,
        "mouth_z": mouth_z_true,
        "mouth_hw": mouth_hw_true,
        "head_h": head_h_true,
        "half_w": half_w,
    }
    return rgb, depth, valid, xs, zs, truth


class TestMultiArchetypeFaceDetection(unittest.TestCase):
    def _assert_face_detected(self, name: str, kwargs: dict, expected_tilt_sign: int = 0):
        rgb, depth, valid, xs, zs, truth = _make_synthetic_anime_face(**kwargs)
        lm = detect_face_landmarks_from_raster(rgb, depth, valid, xs, zs)
        self.assertEqual(lm["landmark_source"], "raster_symmetry", name)

        err_lx = abs(lm["eye_l"][0] - truth["eye_lx"]) / truth["half_w"]
        err_rx = abs(lm["eye_r"][0] - truth["eye_rx_pos"]) / truth["half_w"]
        err_lz = abs(lm["eye_l"][2] - truth["eye_z"]) / truth["head_h"]
        err_rz = abs(lm["eye_r"][2] - truth["eye_z"]) / truth["head_h"]
        err_mz = abs(lm["mouth_center"][2] - truth["mouth_z"]) / truth["head_h"]

        self.assertLess(err_lx, 0.08, f"{name}: left eye X error={err_lx:.3f}")
        self.assertLess(err_rx, 0.08, f"{name}: right eye X error={err_rx:.3f}")
        self.assertLess(err_lz, 0.05, f"{name}: left eye Z error={err_lz:.3f}")
        self.assertLess(err_rz, 0.05, f"{name}: right eye Z error={err_rz:.3f}")
        self.assertLess(err_mz, 0.04, f"{name}: mouth Z error={err_mz:.3f}")

        # Silhouette mid-width must stay close to true cheek width without ear spikes
        self.assertLess(lm["face_width"], truth["half_w"] * 2.25, f"{name}: ear spike leaked into width")
        if expected_tilt_sign > 0:
            self.assertGreater(lm["eye_tilt"], 0.05, f"{name}: expected positive upturned tilt")
        elif expected_tilt_sign < 0:
            self.assertLess(lm["eye_tilt"], -0.05, f"{name}: expected negative droopy tilt")

    def test_standard_fair_skin_with_brows_ears_bangs(self):
        self._assert_face_detected(
            "standard",
            dict(
                skin_rgb=(0.95, 0.84, 0.80),
                eye_z_frac=0.52,
                eye_x_frac=0.52,
                eye_rx_frac=0.25,
                eye_rz_frac=0.10,
                eye_tilt=0.0,
                iris_rgb=(0.30, 0.55, 0.82),
                mouth_z_frac=0.20,
                mouth_hw_frac=0.24,
                mouth_rgb=(0.45, 0.22, 0.22),
            ),
        )

    def test_chibi_low_wide_eyes(self):
        self._assert_face_detected(
            "chibi",
            dict(
                skin_rgb=(0.97, 0.88, 0.84),
                eye_z_frac=0.41,
                eye_x_frac=0.50,
                eye_rx_frac=0.30,
                eye_rz_frac=0.10,
                eye_tilt=-0.16,
                iris_rgb=(0.82, 0.42, 0.62),
                mouth_z_frac=0.16,
                mouth_hw_frac=0.18,
                mouth_rgb=(0.60, 0.30, 0.32),
            ),
            expected_tilt_sign=-1,
        )

    def test_adult_cool_upturned_eyes(self):
        self._assert_face_detected(
            "adult_cool",
            dict(
                skin_rgb=(0.92, 0.80, 0.74),
                eye_z_frac=0.58,
                eye_x_frac=0.48,
                eye_rx_frac=0.23,
                eye_rz_frac=0.075,
                eye_tilt=0.22,
                iris_rgb=(0.28, 0.62, 0.42),
                mouth_z_frac=0.22,
                mouth_hw_frac=0.28,
                mouth_rgb=(0.55, 0.24, 0.24),
            ),
            expected_tilt_sign=1,
        )

    def test_tanned_skin_amber_eyes(self):
        self._assert_face_detected(
            "tanned",
            dict(
                skin_rgb=(0.64, 0.45, 0.34),
                eye_z_frac=0.50,
                eye_x_frac=0.50,
                eye_rx_frac=0.24,
                eye_rz_frac=0.10,
                eye_tilt=0.06,
                iris_rgb=(0.88, 0.68, 0.20),
                mouth_z_frac=0.19,
                mouth_hw_frac=0.24,
                mouth_rgb=(0.48, 0.26, 0.24),
            ),
        )


if __name__ == "__main__":
    unittest.main()
