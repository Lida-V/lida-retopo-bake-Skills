# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida

"""Pure NumPy geometry and math utilities (zero bpy dependency)."""

from __future__ import annotations

import math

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


def _smooth_1d_median_mean(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fill invalid entries via nearest valid, apply length-5 median then length-5 box mean."""
    n = len(arr)
    out = np.asarray(arr, dtype=np.float64).copy()
    idx = np.flatnonzero(valid_mask)
    if idx.size == 0:
        return out
    out = np.interp(np.arange(n, dtype=np.float64), idx.astype(np.float64), out[idx])
    pad_m = np.pad(out, 2, mode="edge")
    med = np.median(np.stack([pad_m[k : k + n] for k in range(5)], axis=0), axis=0)
    pad_a = np.pad(med, 2, mode="edge")
    return np.mean(np.stack([pad_a[k : k + n] for k in range(5)], axis=0), axis=0)


def _extract_4cc_blobs(mask: np.ndarray, min_area: int = 6) -> list[dict]:
    """Extract 4-connected foreground components with bounding boxes and centroids."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    blobs: list[dict] = []
    ys_all, xs_all = np.where(mask)
    for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            cy, cx = stack.pop()
            pixels.append((cy, cx))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(pixels) < min_area:
            continue
        arr = np.asarray(pixels, dtype=np.int32)
        iy0, ix0 = int(arr[:, 0].min()), int(arr[:, 1].min())
        iy1, ix1 = int(arr[:, 0].max()), int(arr[:, 1].max())
        blobs.append(
            {
                "pixels": arr,
                "area": int(len(pixels)),
                "iy0": iy0,
                "iy1": iy1,
                "ix0": ix0,
                "ix1": ix1,
                "cy": float(arr[:, 0].mean()),
                "cx": float(arr[:, 1].mean()),
            }
        )
    return blobs


def detect_face_landmarks_from_raster(
    rgb: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    xs: np.ndarray,
    zs: np.ndarray,
) -> dict:
    """Detect anime face landmarks (silhouette, eyes with tilt/curves, mouth) from front raster.

    All coordinates follow world X-right, Y-depth (-Y is front/closest), Z-up conventions.
    Pure NumPy (zero bpy/cv2/scipy dependency).
    """
    rgb_arr = np.asarray(rgb, dtype=np.float64)
    depth_arr = np.asarray(depth, dtype=np.float64)
    valid_arr = np.asarray(valid, dtype=bool)
    xs_arr = np.asarray(xs, dtype=np.float64)
    zs_arr = np.asarray(zs, dtype=np.float64)
    h, w = valid_arr.shape

    if not np.any(valid_arr):
        raise ValueError("detect_face_landmarks_from_raster requires non-empty valid mask.")

    val_ys, val_xs = np.where(valid_arr)
    dx = float(abs(xs_arr[1] - xs_arr[0])) if w > 1 else 1e-3
    dz = float(abs(zs_arr[1] - zs_arr[0])) if h > 1 else 1e-3
    z_min_v, z_max_v = float(zs_arr[val_ys.min()]), float(zs_arr[val_ys.max()])
    x_min_v, x_max_v = float(xs_arr[val_xs.min()]), float(xs_arr[val_xs.max()])

    # 1. Front-depth filter excluding ears / back-of-head overhangs
    d_vals = depth_arr[valid_arr]
    d_vals = d_vals[np.isfinite(d_vals)]
    if d_vals.size > 0:
        d_p05, d_p95 = np.percentile(d_vals, [5.0, 95.0])
        depth_span = max(float(d_p95 - d_p05), 1e-4)
        front_cut = float(d_p05 + 0.78 * depth_span)
        front_mask = valid_arr & np.isfinite(depth_arr) & (depth_arr <= front_cut)
        if int(np.sum(front_mask)) < max(30, int(0.30 * np.sum(valid_arr))):
            front_mask = valid_arr.copy()
    else:
        d_p05, d_p95, depth_span = 0.0, 0.05, 0.05
        front_mask = valid_arr.copy()

    # Row-wise front silhouette excluding ear protrusions
    raw_xl = np.zeros(h, dtype=np.float64)
    raw_xr = np.zeros(h, dtype=np.float64)
    row_ok = np.zeros(h, dtype=bool)
    for iz in range(h):
        cols = np.flatnonzero(front_mask[iz])
        if cols.size >= 4:
            raw_xl[iz] = float(xs_arr[cols[0]])
            raw_xr[iz] = float(xs_arr[cols[-1]])
            row_ok[iz] = True

    smooth_xl = _smooth_1d_median_mean(raw_xl, row_ok)
    smooth_xr = _smooth_1d_median_mean(raw_xr, row_ok)
    row_w = np.maximum(0.0, smooth_xr - smooth_xl)

    ok_rows = np.flatnonzero(row_ok)
    iz_bot = int(ok_rows[0]) if ok_rows.size > 0 else int(val_ys.min())
    iz_top = int(ok_rows[-1]) if ok_rows.size > 0 else int(val_ys.max())
    raw_h = max(float(zs_arr[iz_top] - zs_arr[iz_bot]), 1e-4)

    # Chin: bottom-most front row whose width is still >= 22% of mid-face max width (avoids thin neck)
    mid_lo = min(h - 1, max(0, iz_bot + int(0.25 * max(iz_top - iz_bot, 1))))
    mid_hi = min(h, max(mid_lo + 1, iz_bot + int(0.75 * max(iz_top - iz_bot, 1))))
    mid_w_max = float(np.max(row_w[mid_lo:mid_hi])) if mid_hi > mid_lo else float(np.max(row_w))
    chin_candidates = np.flatnonzero(row_ok & (row_w >= 0.22 * max(mid_w_max, 1e-4)))
    iz_chin = int(chin_candidates[0]) if chin_candidates.size > 0 else iz_bot
    # Step slightly up from hairline bottom edge so chin sits solidly on front skin
    chin_z = float(zs_arr[min(iz_top, iz_chin + max(1, int(round(0.03 * max(iz_top - iz_chin, 1)))))])
    forehead_z = float(zs_arr[iz_top])
    head_h = max(forehead_z - chin_z, 0.5 * raw_h, 1e-4)

    # Robust face center X & half-width from mid-face smoothed silhouette
    mid_rows = np.flatnonzero(row_ok & (zs_arr >= chin_z + 0.20 * head_h) & (zs_arr <= forehead_z - 0.20 * head_h))
    if mid_rows.size > 0:
        x_center = float(np.median(0.5 * (smooth_xl[mid_rows] + smooth_xr[mid_rows])))
        mid_half_w = float(0.5 * np.median(row_w[mid_rows]))
    else:
        x_center = float(0.5 * (x_min_v + x_max_v))
        mid_half_w = float(0.5 * max(x_max_v - x_min_v, 1e-4))
    mid_half_w = max(mid_half_w, 1e-4)

    # 17-point smoothed silhouette profile for template outer contour fitting
    profile_zs = np.linspace(float(zs_arr[iz_bot]), forehead_z, 17)
    sil_prof: list[list[float]] = []
    for pz in profile_zs:
        xl_i = float(np.interp(pz, zs_arr, smooth_xl))
        xr_i = float(np.interp(pz, zs_arr, smooth_xr))
        if xr_i <= xl_i + 1e-5:
            xl_i, xr_i = x_center - 0.5 * mid_half_w, x_center + 0.5 * mid_half_w
        sil_prof.append([round(float(pz), 6), round(xl_i, 6), round(xr_i, 6)])

    # 2. Nose tip: most prominent -Y in central mid-face
    nose_band = (
        front_mask
        & np.isfinite(depth_arr)
        & (np.abs(xs_arr[None, :] - x_center) <= 0.28 * mid_half_w)
        & (zs_arr[:, None] >= chin_z + 0.16 * head_h)
        & (zs_arr[:, None] <= forehead_z - 0.25 * head_h)
    )
    if np.any(nose_band):
        nys, nxs = np.where(nose_band)
        best_n = int(np.argmin(depth_arr[nys, nxs]))
        nose_z = float(zs_arr[nys[best_n]])
        nose_y = float(depth_arr[nys[best_n], nxs[best_n]])
    else:
        nose_z = float(chin_z + 0.34 * head_h)
        nose_y = float(d_p05)

    def _front_y_box(xt: float, zt: float, rx_b: float, rz_b: float, fallback: float) -> float:
        m = (
            front_mask
            & np.isfinite(depth_arr)
            & (np.abs(xs_arr[None, :] - xt) <= rx_b)
            & (np.abs(zs_arr[:, None] - zt) <= rz_b)
        )
        return float(np.percentile(depth_arr[m], 15.0)) if np.any(m) else float(fallback)

    chin_y = _front_y_box(x_center, chin_z + 0.03 * head_h, 0.20 * mid_half_w, 0.06 * head_h, nose_y + 0.18 * depth_span)
    forehead_y = _front_y_box(x_center, forehead_z - 0.10 * head_h, 0.35 * mid_half_w, 0.08 * head_h, nose_y + 0.10 * depth_span)

    # Geometric baseline defaults
    mouth_z = float(chin_z + 0.48 * max(nose_z - chin_z, 0.15 * head_h))
    mouth_half_width = float(0.24 * mid_half_w)
    mouth_corner_dz = 0.0
    eye_z_geom = float(nose_z + 0.22 * max(forehead_z - nose_z, 0.3 * head_h))
    eye_lx = float(x_center - 0.44 * mid_half_w)
    eye_rx_pos = float(x_center + 0.44 * mid_half_w)
    eye_lz = eye_z_geom
    eye_rz_pos = eye_z_geom
    eye_rx = float(0.24 * mid_half_w)
    eye_rz = float(0.115 * head_h)
    eye_tilt = 0.0
    default_curve_pts = [-0.88 + 0.22 * i for i in range(9)]
    eye_upper_curve = [round(math.sqrt(max(0.0, 1.0 - s * s)), 4) for s in default_curve_pts]
    eye_lower_curve = [round(-math.sqrt(max(0.0, 1.0 - s * s)), 4) for s in default_curve_pts]
    landmark_source = "raster_geometry"

    # 3. Adaptive skin-color model & saliency eye/mouth refinement
    inner_margin_x = 0.03 * mid_half_w
    inner_front = (
        front_mask
        & (xs_arr[None, :] >= smooth_xl[:, None] + inner_margin_x)
        & (xs_arr[None, :] <= smooth_xr[:, None] - inner_margin_x)
    )
    safety_band = (
        inner_front
        & (zs_arr[:, None] >= chin_z + 0.16 * head_h)
        & (zs_arr[:, None] <= forehead_z - 0.20 * head_h)
    )
    if int(np.sum(safety_band)) >= 40:
        skin_samples = rgb_arr[safety_band]
        skin_rgb = np.median(skin_samples, axis=0)
        skin_lum = float(0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2])
        lum = 0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
        color_dist = np.linalg.norm(rgb_arr - skin_rgb[None, None, :], axis=2)
        sat = np.max(rgb_arr, axis=2) - np.min(rgb_arr, axis=2)
        skin_sat = float(np.median(sat[safety_band]))
        mad_col = max(0.055, float(np.median(color_dist[safety_band])))
        dark_drop = skin_lum - lum

        # Wide vertical eye search zone covering low chibi eyes to tall adult faces
        eye_search = (
            inner_front
            & (zs_arr[:, None] >= chin_z + 0.24 * head_h)
            & (zs_arr[:, None] <= forehead_z - 0.14 * head_h)
            & (np.abs(xs_arr[None, :] - x_center) >= 0.06 * mid_half_w)
            & (np.abs(xs_arr[None, :] - x_center) <= 0.88 * mid_half_w)
        )
        saliency = (
            eye_search
            & (
                (color_dist > max(0.14, 2.35 * mad_col))
                | (dark_drop > 0.13)
                | ((sat - skin_sat) > 0.14)
            )
        )

        # Bridge 1px gaps horizontally so upper/lower eye parts unite cleanly
        sal_bridge = saliency.copy()
        if w > 2:
            sal_bridge[:, 1:-1] |= saliency[:, :-2] & saliency[:, 2:]

        left_blobs = [
            b
            for b in _extract_4cc_blobs(sal_bridge & (xs_arr[None, :] < x_center - 0.04 * mid_half_w), min_area=5)
            if (b["ix1"] - b["ix0"] + 1) * dx <= 0.82 * mid_half_w
            and (b["iy1"] - b["iy0"] + 1) * dz <= 0.44 * head_h
        ]
        right_blobs = [
            b
            for b in _extract_4cc_blobs(sal_bridge & (xs_arr[None, :] > x_center + 0.04 * mid_half_w), min_area=5)
            if (b["ix1"] - b["ix0"] + 1) * dx <= 0.82 * mid_half_w
            and (b["iy1"] - b["iy0"] + 1) * dz <= 0.44 * head_h
        ]

        # Score candidate pairs (left, right), separating brows from true eyes
        def _blob_stats(b: dict) -> dict:
            cx_b = float(xs_arr[int(round(b["cx"]))]) if w > 1 else x_center
            cz_b = float(zs_arr[int(round(b["cy"]))]) if h > 1 else eye_z_geom
            # Weighted centroid using actual world coords of pixels
            py, px = b["pixels"][:, 0], b["pixels"][:, 1]
            cx_w = float(xs_arr[px].mean())
            cz_w = float(zs_arr[py].mean())
            bw = max((b["ix1"] - b["ix0"] + 1) * dx, dx)
            bh = max((b["iy1"] - b["iy0"] + 1) * dz, dz)
            # Internal contrast within padded bbox captures sclera + iris + lash variation
            y0p, y1p = max(0, b["iy0"] - 2), min(h, b["iy1"] + 3)
            x0p, x1p = max(0, b["ix0"] - 2), min(w, b["ix1"] + 3)
            patch_lum = lum[y0p:y1p, x0p:x1p]
            patch_col = color_dist[y0p:y1p, x0p:x1p]
            lum_std = float(np.std(patch_lum)) if patch_lum.size > 0 else 0.0
            col_peak = float(np.percentile(patch_col, 92.0)) if patch_col.size > 0 else 0.0
            return {
                **b,
                "cx_w": cx_w,
                "cz_w": cz_w,
                "bw": bw,
                "bh": bh,
                "lum_std": lum_std,
                "col_peak": col_peak,
            }

        lb_stats = [_blob_stats(b) for b in left_blobs]
        rb_stats = [_blob_stats(b) for b in right_blobs]

        raw_pairs: list[dict] = []
        for bl in lb_stats:
            for br in rb_stats:
                z_diff = abs(bl["cz_w"] - br["cz_w"])
                if z_diff > 0.08 * head_h:
                    continue
                x_asym = abs((bl["cx_w"] - x_center) + (br["cx_w"] - x_center))
                if x_asym > 0.24 * mid_half_w:
                    continue
                dist_l = x_center - bl["cx_w"]
                dist_r = br["cx_w"] - x_center
                if min(dist_l, dist_r) < 0.14 * mid_half_w or max(dist_l, dist_r) > 0.88 * mid_half_w:
                    continue
                w_sim = min(bl["bw"], br["bw"]) / max(bl["bw"], br["bw"], 1e-5)
                h_avg = 0.5 * (bl["bh"] + br["bh"])
                w_avg = 0.5 * (bl["bw"] + br["bw"])
                # Rich eye vs thin eyebrow score
                thick_factor = min(1.0, h_avg / max(0.042 * head_h, 1e-4))
                if h_avg < 0.032 * head_h:
                    thick_factor *= 0.25
                sym_score = math.exp(-((z_diff / (0.04 * head_h)) ** 2)) * math.exp(-((x_asym / (0.08 * mid_half_w)) ** 2))
                richness = 0.5 * (bl["lum_std"] + br["lum_std"]) + 0.35 * min(bl["col_peak"], br["col_peak"])
                area_score = math.sqrt(min(bl["area"], br["area"]) + 1.0)
                score = sym_score * (0.35 + 0.65 * w_sim) * (0.25 + 0.75 * thick_factor) * (0.2 + 2.5 * richness) * area_score
                raw_pairs.append(
                    {
                        "bl": bl,
                        "br": br,
                        "z_avg": 0.5 * (bl["cz_w"] + br["cz_w"]),
                        "h_avg": h_avg,
                        "w_avg": w_avg,
                        "score": score,
                    }
                )

        # Penalize brow pairs that sit directly above a thicker/richer eye pair
        for i, p_hi in enumerate(raw_pairs):
            for j, p_lo in enumerate(raw_pairs):
                if i == j:
                    continue
                dz_pair = p_hi["z_avg"] - p_lo["z_avg"]
                if 0.02 * head_h <= dz_pair <= 0.22 * head_h:
                    if p_lo["h_avg"] >= 1.05 * p_hi["h_avg"] or p_lo["score"] >= 0.55 * p_hi["score"]:
                        p_hi["score"] *= 0.08

        best_pair = max(raw_pairs, key=lambda p: p["score"]) if raw_pairs else None
        if best_pair is not None:
            bl = best_pair["bl"]
            br = best_pair["br"]
            landmark_source = "raster_symmetry"

            # Grow adjacent sclera (bright, low-saturation pixels) around each eye blob
            def _refine_eye_contour(b: dict, flip_s: bool) -> tuple[float, float, float, float, float, list[float], list[float]]:
                pad_px = max(3, int(round(0.035 * mid_half_w / max(dx, 1e-6))))
                pad_pz = max(2, int(round(0.025 * head_h / max(dz, 1e-6))))
                y0e, y1e = max(0, b["iy0"] - pad_pz), min(h, b["iy1"] + pad_pz + 1)
                x0e, x1e = max(0, b["ix0"] - pad_px), min(w, b["ix1"] + pad_px + 1)
                # Keep inside silhouette
                blob_mask = np.zeros((h, w), dtype=bool)
                blob_mask[b["pixels"][:, 0], b["pixels"][:, 1]] = True
                sclera_cand = (
                    inner_front
                    & (lum > min(0.95, skin_lum + 0.025))
                    & (sat < max(0.14, skin_sat + 0.05))
                )
                roi_mask = np.zeros((h, w), dtype=bool)
                roi_mask[y0e:y1e, x0e:x1e] = True
                # Only allow sclera within tight neighborhood of core eye pixels
                grown = blob_mask.copy()
                for _ in range(3):
                    dil = grown.copy()
                    dil[1:, :] |= grown[:-1, :]
                    dil[:-1, :] |= grown[1:, :]
                    dil[:, 1:] |= grown[:, :-1]
                    dil[:, :-1] |= grown[:, 1:]
                    grown |= dil & roi_mask & (saliency | sclera_cand)

                eys, exs = np.where(grown & roi_mask)
                if eys.size < 4:
                    eys, exs = b["pixels"][:, 0], b["pixels"][:, 1]
                x_vals = xs_arr[exs]
                z_vals = zs_arr[eys]
                ex0, ex1 = np.percentile(x_vals, [3.0, 97.0])
                ez0, ez1 = np.percentile(z_vals, [3.0, 97.0])
                ecx = float(0.5 * (ex0 + ex1))
                ecz = float(0.5 * (ez0 + ez1))
                erx = float(max(0.14 * mid_half_w, min(0.38 * mid_half_w, 0.5 * (ex1 - ex0) * 1.04)))
                erz = float(max(0.055 * head_h, min(0.18 * head_h, 0.5 * (ez1 - ez0) * 1.08)))

                # Sample 9 horizontal bins s in [-0.88, 0.88] (positive s = outer corner if normalized)
                s_bins = np.linspace(-0.88, 0.88, 9)
                half_bin = 0.16
                up_c: list[float] = []
                lo_c: list[float] = []
                s_norm_raw = (x_vals - ecx) / max(erx, 1e-4)
                s_norm = (-s_norm_raw) if flip_s else s_norm_raw
                for sb in s_bins:
                    bm = np.abs(s_norm - sb) <= half_bin
                    ell = math.sqrt(max(0.0, 1.0 - sb * sb))
                    if np.any(bm):
                        zt = float(np.percentile(z_vals[bm], 94.0))
                        zb = float(np.percentile(z_vals[bm], 6.0))
                        up_v = max(0.05, min(1.35, (zt - ecz) / max(erz, 1e-4)))
                        lo_v = min(-0.05, max(-1.35, (zb - ecz) / max(erz, 1e-4)))
                    else:
                        up_v = max(0.05, ell)
                        lo_v = min(-0.05, -ell)
                    up_c.append(up_v)
                    lo_c.append(lo_v)

                # Tilt angle from outer vs inner mid-Z (damped on tall round eyes where x-midpoint inverts)
                z_inner = 0.5 * (up_c[1] + lo_c[1]) * erz
                z_outer = 0.5 * (up_c[-2] + lo_c[-2]) * erz
                tilt = math.atan2(z_outer - z_inner, max(1.3 * erx, 1e-4))
                aspect_damp = max(0.0, min(1.0, (erx / max(erz, 1e-5) - 0.85) / 0.25))
                tilt = float(max(-0.35, min(0.35, tilt * aspect_damp)))
                return ecx, ecz, erx, erz, tilt, up_c, lo_c

            # Left eye (-X) outer corner is at -X -> flip_s=True; Right eye (+X) outer corner is at +X -> flip_s=False
            elx, elz, el_rx, el_rz, el_tilt, el_up, el_lo = _refine_eye_contour(bl, flip_s=True)
            erx_c, erz_c, er_rx, er_rz, er_tilt, er_up, er_lo = _refine_eye_contour(br, flip_s=False)

            # Blend slight asymmetry cleanly while preserving individual center X/Z
            eye_lx = elx
            eye_rx_pos = erx_c
            eye_lz = float(0.85 * elz + 0.15 * erz_c)
            eye_rz_pos = float(0.85 * erz_c + 0.15 * elz)
            eye_rx = float(0.5 * (el_rx + er_rx))
            eye_rz = float(0.5 * (el_rz + er_rz))
            eye_tilt = float(0.5 * (el_tilt + er_tilt))
            eye_upper_curve = [round(0.5 * (a + b), 4) for a, b in zip(el_up, er_up)]
            eye_lower_curve = [round(0.5 * (a + b), 4) for a, b in zip(el_lo, er_lo)]

        # 4. Vertical-gradient + lip-color mouth line detection
        m_z_lo = chin_z + 0.16 * max(nose_z - chin_z, 0.12 * head_h)
        m_z_hi = nose_z - 0.08 * max(nose_z - chin_z, 0.12 * head_h)
        vgrad = np.zeros((h, w), dtype=np.float64)
        if h > 2:
            vgrad[1:-1, :] = np.linalg.norm(rgb_arr[2:, :, :] - rgb_arr[:-2, :, :], axis=2)

        mouth_band = (
            inner_front
            & (zs_arr[:, None] >= m_z_lo)
            & (zs_arr[:, None] <= m_z_hi)
            & (np.abs(xs_arr[None, :] - x_center) <= 0.36 * mid_half_w)
        )
        if np.any(mouth_band):
            lip_red = np.maximum(0.0, (rgb_arr[:, :, 0] - rgb_arr[:, :, 1]) - float(skin_rgb[0] - skin_rgb[1]))
            dark_lip = np.maximum(0.0, skin_lum - lum)
            m_score = (1.15 * dark_lip + 0.85 * color_dist + 0.75 * vgrad + 0.90 * lip_red) * mouth_band
            row_scores = np.sum(m_score, axis=1)
            m_rows = np.flatnonzero(row_scores > 0)
            if m_rows.size > 0:
                iz_best = int(m_rows[int(np.argmax(row_scores[m_rows]))])
                peak_val = float(row_scores[iz_best])
                near_rows = m_rows[row_scores[m_rows] >= 0.38 * peak_val]
                mouth_z = float(np.average(zs_arr[near_rows], weights=row_scores[near_rows]))
                # Width from pixels exceeding threshold near mouth_z
                m_pix_mask = mouth_band & (np.abs(zs_arr[:, None] - mouth_z) <= 0.045 * head_h) & (m_score > max(0.05, 0.25 * float(np.max(m_score))))
                if int(np.sum(m_pix_mask)) >= 3:
                    mys, mxs = np.where(m_pix_mask)
                    mx0, mx1 = np.percentile(xs_arr[mxs], [5.0, 95.0])
                    est_hw = 0.5 * (mx1 - mx0)
                    if est_hw >= 0.08 * mid_half_w:
                        mouth_half_width = float(max(0.14 * mid_half_w, min(0.36 * mid_half_w, est_hw)))
                    # Mouth corner curve (positive = smiling up, negative = downturned)
                    z_center_m = zs_arr[mys][np.abs(xs_arr[mxs] - x_center) <= 0.45 * mouth_half_width]
                    z_corner_m = zs_arr[mys][np.abs(xs_arr[mxs] - x_center) >= 0.55 * mouth_half_width]
                    if z_center_m.size > 0 and z_corner_m.size > 0:
                        mouth_corner_dz = float(max(-0.02 * head_h, min(0.02 * head_h, np.mean(z_corner_m) - np.mean(z_center_m))))

    mouth_y = _front_y_box(x_center, mouth_z, 0.22 * mid_half_w, 0.05 * head_h, nose_y + 0.08 * depth_span)
    eye_l_y = _front_y_box(eye_lx, eye_lz, 0.16 * mid_half_w, 0.06 * head_h, nose_y + 0.12 * depth_span)
    eye_r_y = _front_y_box(eye_rx_pos, eye_rz_pos, 0.16 * mid_half_w, 0.06 * head_h, nose_y + 0.12 * depth_span)

    bbox_min_x = float(np.min(smooth_xl[row_ok])) if np.any(row_ok) else x_min_v
    bbox_max_x = float(np.max(smooth_xr[row_ok])) if np.any(row_ok) else x_max_v
    face_width = float(max(bbox_max_x - bbox_min_x, 2.0 * mid_half_w, 1e-4))
    face_height = float(max(forehead_z - z_min_v, head_h, 1e-4))

    return {
        "landmark_source": landmark_source,
        "chin": [round(x_center, 6), round(chin_y, 6), round(chin_z, 6)],
        "mouth_center": [round(x_center, 6), round(mouth_y, 6), round(mouth_z, 6)],
        "mouth_half_width": round(mouth_half_width, 6),
        "mouth_corner_dz": round(mouth_corner_dz, 6),
        "nose_tip": [round(x_center, 6), round(nose_y, 6), round(nose_z, 6)],
        "eye_l": [round(eye_lx, 6), round(eye_l_y, 6), round(eye_lz, 6)],
        "eye_r": [round(eye_rx_pos, 6), round(eye_r_y, 6), round(eye_rz_pos, 6)],
        "eye_rx": round(eye_rx, 6),
        "eye_rz": round(eye_rz, 6),
        "eye_tilt": round(eye_tilt, 6),
        "eye_upper_curve": eye_upper_curve,
        "eye_lower_curve": eye_lower_curve,
        "silhouette_profile": sil_prof,
        "forehead_top": [round(x_center, 6), round(forehead_y, 6), round(forehead_z, 6)],
        "head_center": [
            round(x_center, 6),
            round(float(0.5 * (d_p05 + d_p95)), 6),
            round(float(0.5 * (chin_z + forehead_z)), 6),
        ],
        "face_width": round(face_width, 6),
        "face_height": round(face_height, 6),
        "face_depth": round(depth_span, 6),
        "bbox_min": [round(bbox_min_x, 6), round(float(d_p05), 6), round(chin_z - 0.04 * head_h, 6)],
        "bbox_max": [round(bbox_max_x, 6), round(float(d_p95), 6), round(forehead_z, 6)],
    }


__all__ = [
    "ellipse_mouth_profile",
    "gaussian_width_warp",
    "build_cotangent_laplacian",
    "biharmonic_interpolate",
    "compute_projection_stats",
    "compute_uv_metrics",
    "detect_face_landmarks_from_raster",
]
