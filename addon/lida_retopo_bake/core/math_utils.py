# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""Pure NumPy geometry and math utilities (zero bpy dependency)."""

from __future__ import annotations

import numpy as np


def ellipse_mouth_profile(s: np.ndarray, power: float = 1.5) -> np.ndarray:
    """Evaluate smooth elliptical mouth opening profile (1 - s^2)^power for |s| <= 1."""
    s_arr = np.asarray(s, dtype=np.float64)
    out = np.zeros_like(s_arr, dtype=np.float64)
    inside = np.abs(s_arr) <= 1.0
    if np.any(inside):
        base = np.maximum(0.0, 1.0 - s_arr[inside] ** 2)
        out[inside] = np.power(base, float(power))
    return out


def _raw_width_displacement(s: np.ndarray, target_scale: float, decay_sigma: float) -> np.ndarray:
    """Piecewise linear interior scale with Gaussian outer decay in normalized s = x / half_width."""
    abs_s = np.abs(s)
    amp = float(target_scale) - 1.0
    disp = np.empty_like(s, dtype=np.float64)
    inside = abs_s <= 1.0
    disp[inside] = amp * s[inside]
    outside = ~inside
    if np.any(outside):
        sig = max(float(decay_sigma), 1e-4)
        excess = abs_s[outside] - 1.0
        disp[outside] = amp * np.sign(s[outside]) * np.exp(-0.5 * (excess / sig) ** 2)
    return disp


def gaussian_width_warp(
    x: np.ndarray,
    half_width: float,
    target_scale: float,
    sigma: float = 0.35,
) -> np.ndarray:
    """Apply uniform linear width scaling convolved with a Gaussian kernel for smooth corner falloff.

    Returns warped X coordinates matching ``x`` shape. When ``target_scale == 1.0``,
    the output equals ``x`` identically. Odd symmetry around ``x == 0`` is preserved.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    hw = max(float(half_width), 1e-8)
    if abs(float(target_scale) - 1.0) < 1e-12:
        return x_arr.copy()

    s = x_arr / hw
    sig = max(float(sigma), 1e-4)
    # Convolve piecewise-linear strain + outer decay with a Gaussian smoothing kernel
    # using 15-point Gauss-Hermite quadrature so corners at |s| = 1 are C^inf smooth.
    conv_sigma = 0.45 * sig
    nodes, weights = np.polynomial.hermite.hermgauss(15)
    weights = weights / np.sqrt(np.pi)
    offsets = np.sqrt(2.0) * conv_sigma * nodes

    # Broadcast (..., 1) + (15,)
    s_shifted = s[..., np.newaxis] - offsets
    disp_samples = _raw_width_displacement(s_shifted, target_scale, decay_sigma=sig)
    disp_norm = np.sum(disp_samples * weights, axis=-1)
    return x_arr + hw * disp_norm


def _triangulate_faces(faces: list[tuple[int, ...]]) -> np.ndarray:
    """Fan-triangulate polygons into an (M, 3) integer array."""
    tris: list[tuple[int, int, int]] = []
    for poly in faces:
        n = len(poly)
        if n < 3:
            continue
        i0 = int(poly[0])
        for k in range(1, n - 1):
            tris.append((i0, int(poly[k]), int(poly[k + 1])))
    if not tris:
        return np.zeros((0, 3), dtype=np.int64)
    return np.asarray(tris, dtype=np.int64)


def build_cotangent_laplacian(verts: np.ndarray, faces: list[tuple[int, ...]]) -> np.ndarray:
    """Build symmetric positive semi-definite cotangent Laplacian matrix L of shape (N, N).

    L has non-negative off-diagonal weights w_ij = 0.5 * (cot alpha + cot beta) with
    L[i, j] = -w_ij and L[i, i] = sum_{j != i} w_ij, so L @ 1 = 0 and x^T L x >= 0.
    """
    v_arr = np.asarray(verts, dtype=np.float64)
    n_verts = int(v_arr.shape[0])
    L = np.zeros((n_verts, n_verts), dtype=np.float64)
    if n_verts == 0 or not faces:
        return L

    tris = _triangulate_faces(faces)
    if tris.shape[0] == 0:
        return L

    i0 = tris[:, 0]
    i1 = tris[:, 1]
    i2 = tris[:, 2]

    p0 = v_arr[i0]
    p1 = v_arr[i1]
    p2 = v_arr[i2]

    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1

    # Double triangle area via cross product norm
    cross = np.cross(e01, e02)
    dbl_area = np.linalg.norm(cross, axis=1)
    valid = dbl_area > 1e-12
    if not np.any(valid):
        return L

    i0, i1, i2 = i0[valid], i1[valid], i2[valid]
    e01, e02, e12 = e01[valid], e02[valid], e12[valid]
    dbl_area = dbl_area[valid]

    # Cotangent at each vertex opposite to the corresponding edge; clamp >= 0 for PSD stability
    cot0 = np.clip(np.sum(e01 * e02, axis=1) / dbl_area, 0.0, 1e4)
    cot1 = np.clip(np.sum((-e01) * e12, axis=1) / dbl_area, 0.0, 1e4)
    cot2 = np.clip(np.sum((-e02) * (-e12), axis=1) / dbl_area, 0.0, 1e4)

    w12 = 0.5 * cot0
    w02 = 0.5 * cot1
    w01 = 0.5 * cot2

    for u_idx, v_idx, w in ((i1, i2, w12), (i0, i2, w02), (i0, i1, w01)):
        np.add.at(L, (u_idx, v_idx), -w)
        np.add.at(L, (v_idx, u_idx), -w)
        np.add.at(L, (u_idx, u_idx), w)
        np.add.at(L, (v_idx, v_idx), w)

    return L


def biharmonic_interpolate(
    verts: np.ndarray,
    faces: list[tuple[int, ...]],
    fixed_indices: np.ndarray,
    fixed_displacements: np.ndarray,
    reg: float = 1e-3,
) -> np.ndarray:
    """Solve thin-plate biharmonic interpolation (L^T L + reg * L) u = 0 with Dirichlet BCs."""
    v_arr = np.asarray(verts, dtype=np.float64)
    n_verts = int(v_arr.shape[0])
    f_idx = np.asarray(fixed_indices, dtype=np.int64).ravel()
    f_disp = np.asarray(fixed_displacements, dtype=np.float64)

    single_channel = f_disp.ndim == 1
    if single_channel:
        f_disp = f_disp[:, np.newaxis]
    n_cols = int(f_disp.shape[1]) if f_disp.size > 0 else 3

    out = np.zeros((n_verts, n_cols), dtype=np.float64)
    if n_verts == 0 or f_idx.size == 0:
        return out[:, 0] if single_channel else out

    # Deduplicate fixed indices keeping the last specified displacement
    unique_map: dict[int, np.ndarray] = {}
    for k, idx in enumerate(f_idx):
        if 0 <= int(idx) < n_verts:
            unique_map[int(idx)] = f_disp[k]
    if not unique_map:
        return out[:, 0] if single_channel else out

    fixed_list = np.asarray(sorted(unique_map.keys()), dtype=np.int64)
    fixed_vals = np.asarray([unique_map[i] for i in fixed_list], dtype=np.float64)
    out[fixed_list] = fixed_vals

    fixed_mask = np.zeros(n_verts, dtype=bool)
    fixed_mask[fixed_list] = True
    free_list = np.flatnonzero(~fixed_mask)
    if free_list.size == 0:
        return out[:, 0] if single_channel else out

    L = build_cotangent_laplacian(v_arr, faces)
    # Scale Laplacian by median diagonal so regularization is mesh-resolution consistent
    diag = np.diag(L)
    pos_diag = diag[diag > 1e-12]
    scale = float(np.median(pos_diag)) if pos_diag.size > 0 else 1.0
    if scale > 1e-12:
        L = L / scale

    A = L.T @ L + float(reg) * L
    A_uu = A[np.ix_(free_list, free_list)]
    A_uf = A[np.ix_(free_list, fixed_list)]
    rhs = -A_uf @ fixed_vals

    # Ridge ensures invertibility even on disconnected islands
    A_uu[np.diag_indices_from(A_uu)] += 1e-9
    try:
        u_free = np.linalg.solve(A_uu, rhs)
    except np.linalg.LinAlgError:
        u_free, _, _, _ = np.linalg.lstsq(A_uu, rhs, rcond=None)

    out[free_list] = u_free
    return out[:, 0] if single_channel else out


def compute_projection_stats(distances: np.ndarray) -> dict:
    """Compute summary statistics (count, min, median, mean, p95, max) for projection errors."""
    arr = np.asarray(distances, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "min": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p95": float(np.percentile(arr, 95.0)),
        "max": float(np.max(arr)),
    }


def compute_uv_metrics(
    verts_3d: np.ndarray,
    polys: list[tuple[int, ...]],
    loop_uvs: np.ndarray,
) -> dict:
    """Evaluate UV quality: out-of-bounds rate, flipped faces, area distortion, and coverage."""
    v3 = np.asarray(verts_3d, dtype=np.float64)
    uvs = np.asarray(loop_uvs, dtype=np.float64)

    if uvs.size == 0 or not polys:
        return {
            "poly_count": 0,
            "loop_count": 0,
            "out_of_bounds_rate": 0.0,
            "flipped_faces": 0,
            "degenerate_uv_faces": 0,
            "area_distortion": 0.0,
            "max_area_distortion": 0.0,
            "uv_coverage": 0.0,
        }

    oob_mask = (
        (uvs[:, 0] < -1e-6)
        | (uvs[:, 0] > 1.0 + 1e-6)
        | (uvs[:, 1] < -1e-6)
        | (uvs[:, 1] > 1.0 + 1e-6)
    )
    out_of_bounds_rate = float(np.mean(oob_mask))

    areas_3d = np.zeros(len(polys), dtype=np.float64)
    signed_uv_areas = np.zeros(len(polys), dtype=np.float64)
    tri_uv_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    cursor = 0
    for p_idx, poly in enumerate(polys):
        n = len(poly)
        if cursor + n > uvs.shape[0]:
            break
        poly_uv = uvs[cursor : cursor + n]
        cursor += n
        if n < 3:
            continue

        p0_3d = v3[poly[0]]
        p0_uv = poly_uv[0]
        a3 = 0.0
        auv = 0.0
        for k in range(1, n - 1):
            e1_3 = v3[poly[k]] - p0_3d
            e2_3 = v3[poly[k + 1]] - p0_3d
            a3 += 0.5 * float(np.linalg.norm(np.cross(e1_3, e2_3)))

            d1_uv = poly_uv[k] - p0_uv
            d2_uv = poly_uv[k + 1] - p0_uv
            auv += 0.5 * float(d1_uv[0] * d2_uv[1] - d1_uv[1] * d2_uv[0])
            tri_uv_list.append((p0_uv, poly_uv[k], poly_uv[k + 1]))

        areas_3d[p_idx] = a3
        signed_uv_areas[p_idx] = auv

    flipped_faces = int(np.sum(signed_uv_areas < -1e-10))
    abs_uv_areas = np.abs(signed_uv_areas)
    degenerate_uv_faces = int(np.sum(abs_uv_areas <= 1e-12))

    total_3d = float(np.sum(areas_3d))
    total_uv = float(np.sum(abs_uv_areas))
    if total_3d > 1e-12 and total_uv > 1e-12:
        norm_3d = areas_3d / total_3d
        norm_uv = abs_uv_areas / total_uv
        valid = norm_3d > 1e-12
        if np.any(valid):
            rel_err = np.abs(norm_uv[valid] - norm_3d[valid]) / norm_3d[valid]
            area_distortion = float(np.mean(rel_err))
            max_area_distortion = float(np.max(rel_err))
        else:
            area_distortion = 0.0
            max_area_distortion = 0.0
    else:
        area_distortion = 0.0
        max_area_distortion = 0.0

    # Rasterize UV triangles onto a 128x128 grid to compute true non-overlapping [0, 1]^2 coverage
    grid_res = 128
    occ = np.zeros((grid_res, grid_res), dtype=bool)
    centers = (np.arange(grid_res, dtype=np.float64) + 0.5) / grid_res
    for a, b, c in tri_uv_list:
        umin = max(0, int(np.floor(min(a[0], b[0], c[0]) * grid_res)))
        umax = min(grid_res - 1, int(np.floor(max(a[0], b[0], c[0]) * grid_res)))
        vmin = max(0, int(np.floor(min(a[1], b[1], c[1]) * grid_res)))
        vmax = min(grid_res - 1, int(np.floor(max(a[1], b[1], c[1]) * grid_res)))
        if umax < umin or vmax < vmin:
            continue
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) < 1e-12:
            continue
        gx = centers[umin : umax + 1][np.newaxis, :]
        gy = centers[vmin : vmax + 1][:, np.newaxis]
        w1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / denom
        w2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / denom
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-5) & (w2 >= -1e-5) & (w3 >= -1e-5)
        occ[vmin : vmax + 1, umin : umax + 1] |= inside

    uv_coverage = float(np.mean(occ))

    return {
        "poly_count": len(polys),
        "loop_count": int(uvs.shape[0]),
        "out_of_bounds_rate": out_of_bounds_rate,
        "flipped_faces": flipped_faces,
        "degenerate_uv_faces": degenerate_uv_faces,
        "area_distortion": area_distortion,
        "max_area_distortion": max_area_distortion,
        "uv_coverage": uv_coverage,
    }


__all__ = [
    "ellipse_mouth_profile",
    "gaussian_width_warp",
    "build_cotangent_laplacian",
    "biharmonic_interpolate",
    "compute_projection_stats",
    "compute_uv_metrics",
]
