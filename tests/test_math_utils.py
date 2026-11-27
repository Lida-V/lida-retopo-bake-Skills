# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Pure Python + NumPy unit tests for lida_retopo_bake.core.math_utils."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_PARENT = REPO_ROOT / "addon"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

from lida_retopo_bake.core import math_utils  # noqa: E402


def _make_grid_mesh(nx: int = 7, nz: int = 7, width: float = 0.12, height: float = 0.12):
    """Create a planar XZ quad grid centered at origin."""
    xs = np.linspace(-width * 0.5, width * 0.5, nx)
    zs = np.linspace(-height * 0.5, height * 0.5, nz)
    verts = []
    for iz in range(nz):
        for ix in range(nx):
            verts.append([xs[ix], 0.0, zs[iz]])
    faces = []
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            v0 = iz * nx + ix
            v1 = v0 + 1
            v2 = (iz + 1) * nx + ix + 1
            v3 = (iz + 1) * nx + ix
            faces.append((v0, v1, v2, v3))
    return np.asarray(verts, dtype=np.float64), faces


class TestMathUtilsNoBpy(unittest.TestCase):
    def test_no_bpy_dependency(self):
        self.assertNotIn("bpy", sys.modules)


class TestEllipseMouthProfile(unittest.TestCase):
    def test_profile_values_and_support(self):
        s = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        p = math_utils.ellipse_mouth_profile(s, power=1.5)
        self.assertEqual(p.shape, s.shape)
        self.assertAlmostEqual(float(p[0]), 0.0, places=7)
        self.assertAlmostEqual(float(p[1]), 0.0, places=7)
        self.assertAlmostEqual(float(p[3]), 1.0, places=7)
        self.assertAlmostEqual(float(p[5]), 0.0, places=7)
        self.assertAlmostEqual(float(p[6]), 0.0, places=7)
        # Symmetry and positivity inside (-1, 1)
        self.assertAlmostEqual(float(p[2]), float(p[4]), places=7)
        expected_half = (1.0 - 0.25) ** 1.5
        self.assertAlmostEqual(float(p[2]), expected_half, places=6)
        self.assertTrue(np.all(p >= 0.0))

    def test_u_shape_low_power_profile(self):
        s = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
        p_u = math_utils.ellipse_mouth_profile(s, power=0.75)
        self.assertAlmostEqual(float(p_u[2]), 1.0, places=7)
        # Flatter/fuller U-shape at s=±0.5 than power=1.5
        p_v = math_utils.ellipse_mouth_profile(s, power=1.5)
        self.assertGreater(float(p_u[1]), float(p_v[1]))
        self.assertAlmostEqual(float(p_u[0]), 0.0, places=7)
        self.assertAlmostEqual(float(p_u[4]), 0.0, places=7)


class TestGaussianWidthWarp(unittest.TestCase):
    def test_identity_and_symmetry(self):
        x = np.linspace(-0.05, 0.05, 11)
        same = math_utils.gaussian_width_warp(x, half_width=0.015, target_scale=1.0, sigma=0.35)
        np.testing.assert_allclose(same, x, atol=1e-7)

        widen = math_utils.gaussian_width_warp(x, half_width=0.015, target_scale=1.25, sigma=0.35)
        narrow = math_utils.gaussian_width_warp(x, half_width=0.015, target_scale=0.75, sigma=0.35)
        # Center stays 0
        self.assertAlmostEqual(float(widen[5]), 0.0, places=7)
        self.assertAlmostEqual(float(narrow[5]), 0.0, places=7)
        # Odd symmetry: f(-x) == -f(x)
        np.testing.assert_allclose(widen, -widen[::-1], atol=1e-7)
        np.testing.assert_allclose(narrow, -narrow[::-1], atol=1e-7)
        # Near mouth half-width, widen increases magnitude, narrow decreases magnitude
        idx_inner = 6  # x = 0.01
        self.assertGreater(abs(widen[idx_inner]), abs(x[idx_inner]))
        self.assertLess(abs(narrow[idx_inner]), abs(x[idx_inner]))
        # Strict monotonicity preserved
        self.assertTrue(np.all(np.diff(widen) > 0))
        self.assertTrue(np.all(np.diff(narrow) > 0))


class TestCotangentLaplacianAndBiharmonic(unittest.TestCase):
    def test_cotangent_laplacian_properties(self):
        verts, faces = _make_grid_mesh(5, 5)
        L = math_utils.build_cotangent_laplacian(verts, faces)
        self.assertEqual(L.shape, (len(verts), len(verts)))
        self.assertTrue(np.all(np.isfinite(L)))
        # Constant vector lies in nullspace: L @ 1 == 0
        ones = np.ones(len(verts), dtype=np.float64)
        np.testing.assert_allclose(L @ ones, 0.0, atol=1e-6)
        # Interior vertices of planar grid satisfy linear precision L @ x == 0
        interior = [
            iz * 5 + ix
            for iz in range(1, 4)
            for ix in range(1, 4)
        ]
        lx = L @ verts[:, 0]
        np.testing.assert_allclose(lx[interior], 0.0, atol=1e-6)

    def test_biharmonic_boundary_and_c1_decay(self):
        nx, nz = 9, 9
        verts, faces = _make_grid_mesh(nx, nz, width=0.16, height=0.16)
        fixed_idx = []
        fixed_disp = []
        # Outer border fixed at zero displacement (jaw/cheek frame)
        for iz in range(nz):
            for ix in range(nx):
                vid = iz * nx + ix
                if iz in (0, nz - 1) or ix in (0, nx - 1):
                    fixed_idx.append(vid)
                    fixed_disp.append([0.0, 0.0, 0.0])
        # Center mouth vertex moved down by -0.02 in Z
        center_id = (nz // 2) * nx + (nx // 2)
        fixed_idx.append(center_id)
        fixed_disp.append([0.0, 0.0, -0.02])

        fixed_indices = np.asarray(fixed_idx, dtype=np.int64)
        fixed_displacements = np.asarray(fixed_disp, dtype=np.float64)

        disp = math_utils.biharmonic_interpolate(
            verts, faces, fixed_indices, fixed_displacements, reg=1e-3
        )
        self.assertEqual(disp.shape, verts.shape)
        self.assertTrue(np.all(np.isfinite(disp)))

        # Boundary constraints preserved
        np.testing.assert_allclose(disp[fixed_indices], fixed_displacements, atol=1e-4)

        # Smooth decay radially from center to outer boundary
        z_disp = disp[:, 2]
        ring1 = (nz // 2) * nx + (nx // 2 + 1)
        ring2 = (nz // 2) * nx + (nx // 2 + 2)
        ring3 = (nz // 2) * nx + (nx // 2 + 3)
        self.assertLess(z_disp[center_id], z_disp[ring1])
        self.assertLess(z_disp[ring1], z_disp[ring2])
        self.assertLess(z_disp[ring2], z_disp[ring3])
        self.assertLess(z_disp[ring3], 1e-4)
        # Bounded (no huge overshoot)
        self.assertGreaterEqual(float(np.min(z_disp)), -0.022)
        self.assertLessEqual(float(np.max(z_disp)), 0.002)


class TestProjectionStats(unittest.TestCase):
    def test_stats_values(self):
        d = np.array([0.001, 0.002, 0.003, 0.004, 0.010], dtype=np.float64)
        stats = math_utils.compute_projection_stats(d)
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["min"], 0.001, places=7)
        self.assertAlmostEqual(stats["median"], 0.003, places=7)
        self.assertAlmostEqual(stats["mean"], 0.004, places=7)
        self.assertAlmostEqual(stats["max"], 0.010, places=7)
        self.assertGreaterEqual(stats["p95"], stats["median"])
        self.assertLessEqual(stats["p95"], stats["max"])


class TestUVMetrics(unittest.TestCase):
    def _first_present(self, d: dict, *keys: str):
        for k in keys:
            if k in d:
                return d[k]
        raise KeyError(f"None of {keys} found in {list(d.keys())}")

    def test_clean_flipped_and_out_of_range_uvs(self):
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        polys = [(0, 1, 2, 3)]

        # Clean square UV in [0.1, 0.9] -> coverage = 0.64, flipped = 0, out_of_range = 0
        uv_clean = np.array(
            [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float64
        )
        m_clean = math_utils.compute_uv_metrics(verts, polys, uv_clean)
        oor_clean = self._first_present(
            m_clean, "out_of_range_rate", "out_of_bounds_rate", "out_of_range_ratio"
        )
        flipped_clean = self._first_present(
            m_clean, "flipped_faces", "flipped_count", "inverted_faces"
        )
        coverage_clean = self._first_present(
            m_clean, "uv_coverage", "coverage", "area_coverage"
        )
        self.assertAlmostEqual(float(oor_clean), 0.0, places=6)
        self.assertEqual(int(flipped_clean), 0)
        self.assertAlmostEqual(float(coverage_clean), 0.64, delta=0.015)
        self.assertAlmostEqual(float(m_clean["area_distortion"]), 0.0, places=6)

        # Flipped winding UV
        uv_flip = np.array(
            [[0.1, 0.1], [0.1, 0.9], [0.9, 0.9], [0.9, 0.1]], dtype=np.float64
        )
        m_flip = math_utils.compute_uv_metrics(verts, polys, uv_flip)
        flipped_cnt = self._first_present(
            m_flip, "flipped_faces", "flipped_count", "inverted_faces"
        )
        self.assertEqual(int(flipped_cnt), 1)

        # Out-of-range UV
        uv_oor = np.array(
            [[-0.1, 0.1], [1.2, 0.1], [1.2, 0.9], [-0.1, 0.9]], dtype=np.float64
        )
        m_oor = math_utils.compute_uv_metrics(verts, polys, uv_oor)
        oor_rate = self._first_present(
            m_oor, "out_of_range_rate", "out_of_bounds_rate", "out_of_range_ratio"
        )
        self.assertGreater(float(oor_rate), 0.0)


if __name__ == "__main__":
    unittest.main()
