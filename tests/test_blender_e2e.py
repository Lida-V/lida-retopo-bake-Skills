# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""End-to-end Blender verification tests: addon ZIP packaging, register/unregister, and Tripo pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_ZIP_SCRIPT = REPO_ROOT / "scripts" / "build_addon_zip.py"
CLI_PATH = REPO_ROOT / "addon" / "lida_retopo_bake" / "cli.py"


def _resolve_blender_exe() -> Path | None:
    env_val = os.environ.get("BLENDER_EXE", "").strip()
    if env_val:
        return Path(env_val)
    found = shutil.which("blender")
    return Path(found) if found else None


def _resolve_sample_zip() -> Path | None:
    env_val = os.environ.get("LIDA_SAMPLE_ZIP", "").strip()
    if env_val:
        return Path(env_val)
    return next(iter(sorted(REPO_ROOT.glob("tripo_convert_*.zip"))), None)


BLENDER_EXE = _resolve_blender_exe()
SAMPLE_ZIP = _resolve_sample_zip()

PREVIEW_FILES = (
    "01_compare_full_front.png",
    "02_compare_face_closeup.png",
    "03_face_wireframe.png",
    "04_mouth_open_textured.png",
    "05_mouth_open_solid.png",
    "05b_eye_blink_wire.png",
    "05c_joints_wireframe.png",
    "05d_hands_wireframe.png",
    "05e_feet_wireframe.png",
    "06_uv_checker.png",
    "07_uv_layout_face.png",
    "08_uv_layout_body.png",
    "09_uv_layout_clothes.png",
    "10_uv_layout_hair.png",
    "11_uv_layout_shoes_acc.png",
)

BY_PART_ATLAS_PREFIXES = (
    "Atlas_Face",
    "Atlas_Body",
    "Atlas_Clothes",
    "Atlas_Hair",
    "Atlas_Shoes_Acc",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@unittest.skipUnless(
    BLENDER_EXE is not None and BLENDER_EXE.is_file(),
    f"Blender executable not found: {BLENDER_EXE}",
)
class TestAddonZipAndBlenderE2E(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="lida_e2e_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_build_zip_and_register_unregister(self):
        res_build = subprocess.run(
            [sys.executable, str(BUILD_ZIP_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(
            res_build.returncode, 0, msg=res_build.stdout + "\n" + res_build.stderr
        )
        zip_path = REPO_ROOT / "dist" / "lida_retopo_bake-1.0.0.zip"
        self.assertTrue(zip_path.exists(), f"Addon ZIP not found at {zip_path}")

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            self.assertTrue(
                any(n.endswith("lida_retopo_bake/__init__.py") for n in names),
                "Missing lida_retopo_bake/__init__.py in ZIP",
            )
            self.assertTrue(
                any(n.endswith("lida_retopo_bake/core/hand_template.py") for n in names),
                "Missing lida_retopo_bake/core/hand_template.py in ZIP",
            )
            self.assertFalse(
                any("__pycache__" in n or n.endswith(".pyc") for n in names),
                "ZIP must not contain __pycache__ or .pyc files",
            )

        # Install and register/unregister in an isolated user resource directory
        user_res_dir = self.tmpdir / "blender_user"
        user_res_dir.mkdir(parents=True, exist_ok=True)
        probe_script = self.tmpdir / "probe_addon.py"
        probe_script.write_text(
            f"""
import bpy
bpy.ops.preferences.addon_install(filepath=r"{zip_path}", overwrite=True)
bpy.ops.preferences.addon_enable(module="lida_retopo_bake")
assert "lida_retopo_bake" in bpy.context.preferences.addons
bpy.ops.preferences.addon_disable(module="lida_retopo_bake")
assert "lida_retopo_bake" not in bpy.context.preferences.addons
print("ADDON_REGISTER_UNREGISTER_OK")
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["BLENDER_USER_RESOURCES"] = str(user_res_dir)
        res_bl = subprocess.run(
            [
                str(BLENDER_EXE),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(probe_script),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        self.assertEqual(
            res_bl.returncode, 0, msg=res_bl.stdout + "\n" + res_bl.stderr
        )
        self.assertIn("ADDON_REGISTER_UNREGISTER_OK", res_bl.stdout)

    @unittest.skipUnless(
        SAMPLE_ZIP is not None and SAMPLE_ZIP.is_file(),
        f"Sample model ZIP missing: {SAMPLE_ZIP}",
    )
    def test_tripo_pipeline_e2e(self):
        hash_before = _sha256(SAMPLE_ZIP)
        out_dir = self.tmpdir / "pipeline_out"
        report_path = out_dir / "audit_report.json"

        res = subprocess.run(
            [
                str(BLENDER_EXE),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(CLI_PATH),
                "--",
                "pipeline",
                "--input",
                str(SAMPLE_ZIP),
                "--output-dir",
                str(out_dir),
                "--report",
                str(report_path),
                "--resolution",
                "1024",
                "--atlas-mode",
                "BY_PART_ATLAS",
                "--non-face-mode",
                "STRUCTURED_HYBRID",
                "--joint-style",
                "DIAMOND_FAN",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        self.assertIn(res.returncode, (0, 2), msg=res.stdout + "\n" + res.stderr)
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)

        # Input ZIP must be completely untouched
        hash_after = _sha256(SAMPLE_ZIP)
        self.assertEqual(hash_before, hash_after, "Input ZIP SHA256 changed!")

        # Report JSON
        self.assertTrue(report_path.exists(), "Audit report JSON missing")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn(report.get("status"), ("ok", "warning"))
        self.assertIn("schema", report)
        audit_rep = report.get("audit", {})
        self.assertIn("schema", audit_rep)
        self.assertEqual(audit_rep.get("status"), "ok")
        self.assertEqual(audit_rep.get("warnings"), [])
        self.assertIn("unverified", audit_rep)
        self.assertEqual(audit_rep["summary"]["total_wire_edges"], 0)
        self.assertEqual(audit_rep["summary"]["total_non_manifold_edges"], 0)

        face_audit = audit_rep["meshes"]["Retopo_Face"]
        self.assertAlmostEqual(face_audit["geometry"]["quad_ratio"], 1.0, places=6)
        self.assertEqual(face_audit["uv"]["flipped_faces"], 0)
        self.assertAlmostEqual(face_audit["uv"]["out_of_bounds_rate"], 0.0, places=6)

        mouth_top = face_audit["mouth_topology"]
        self.assertEqual(mouth_top["wire_edges"], 0)
        self.assertLess(mouth_top["jaw_max_disp"], 1e-6)
        self.assertEqual(mouth_top["protrusion_count"], 0)
        self.assertFalse(mouth_top.get("lower_lip_v_kink", False))
        self.assertTrue(mouth_top.get("has_eye_loops", False))
        self.assertTrue(mouth_top.get("has_eyeballs", False))
        self.assertEqual(mouth_top.get("eye_blink_protrusion_count", 0), 0)

        # Non-face UV anti-shattering & zero flip checks
        for m_name, m_data in audit_rep["meshes"].items():
            uv_m = m_data["uv"]
            self.assertEqual(uv_m["flipped_faces"], 0, f"{m_name} has flipped UV faces")
            self.assertAlmostEqual(uv_m["out_of_bounds_rate"], 0.0, places=6)
            if m_name != "Retopo_Face" and "tiny_fragment_ratio" in uv_m:
                self.assertLessEqual(
                    uv_m["tiny_fragment_ratio"],
                    0.25,
                    f"{m_name} tiny_fragment_ratio too high: {uv_m['tiny_fragment_ratio']}",
                )

        # Joint topology audit checks for main limb/neck joints + V3 ring tilt, hands, boots
        joint_audit = audit_rep.get("joint_topology") or audit_rep.get("joints") or {}
        joints_map = joint_audit.get("joints", {})
        self.assertTrue(joints_map, "Missing joint_topology results in audit")
        for j_name in ("knee_l", "knee_r", "elbow_l", "elbow_r", "neck"):
            if j_name in joints_map:
                j_info = joints_map[j_name]
                self.assertGreaterEqual(j_info.get("cross_section_loops", 0), 3, j_name)
                self.assertGreaterEqual(j_info.get("quad_ratio", 0.0), 0.90, j_name)
                self.assertGreaterEqual(j_info.get("bend_90_volume_ratio", 0.0), 0.70, j_name)

        # V4 diamond joints + torso + clothes high quad ratio checks
        clothes_audit = audit_rep["meshes"].get("Retopo_clothes", {})
        self.assertGreaterEqual(
            clothes_audit.get("geometry", {}).get("quad_ratio", 0.0),
            0.85,
            f"Retopo_clothes quad_ratio too low: {clothes_audit.get('geometry')}",
        )
        dia_joints = joint_audit.get("diamond_joints_present", [])
        self.assertTrue(dia_joints, "Missing V4 diamond_joints_present in joint_topology")
        self.assertTrue(
            joint_audit.get("torso_sleeves_stitched", False),
            f"Expected torso_sleeves_stitched=True in joint_topology: {joint_audit}",
        )
        for j_req in ("waist", "hip", "knee_l", "knee_r", "elbow_l", "elbow_r"):
            self.assertIn(j_req, joints_map, f"Missing V4 joint '{j_req}' in joint_topology")
            self.assertGreaterEqual(joints_map[j_req].get("cross_section_loops", 0), 3, j_req)
            self.assertGreaterEqual(joints_map[j_req].get("quad_ratio", 0.0), 0.90, j_req)

        # V3 limb/sock ring horizontal tilt checks
        self.assertIn("leg_ring_tilt", joint_audit)
        self.assertIn("sock_ring_tilt", joint_audit)
        for t_name in ("leg_ring_tilt", "sock_ring_tilt"):
            t_info = joint_audit[t_name]
            self.assertGreater(t_info.get("rings_checked", 0), 0, t_name)
            self.assertLess(t_info["ring_tilt_deg_mean"], 2.0, t_name)
            self.assertLess(t_info["ring_tilt_deg_max"], 6.0, t_name)
        self.assertLess(joint_audit["ring_tilt_deg_mean"], 2.0)
        self.assertLess(joint_audit["ring_tilt_deg_max"], 6.0)

        # V3 5-finger 100%-quad hands checks
        hands_map = joint_audit.get("hands", {})
        self.assertTrue(hands_map, "Missing V3 hands metrics in joint_topology")
        for h_side in ("hand_l", "hand_r"):
            self.assertIn(h_side, hands_map)
            h_info = hands_map[h_side]
            self.assertAlmostEqual(h_info["quad_ratio"], 1.0, places=6, msg=h_side)
            finger_loops = h_info.get("finger_joint_loops", {})
            self.assertEqual(len(finger_loops), 5, f"{h_side} must report 5 fingers")
            for f_name, f_cnt in finger_loops.items():
                self.assertGreaterEqual(f_cnt, 3, f"{h_side}.{f_name} loops < 3")

        # V3 L-shaped quad boot checks
        boots_map = joint_audit.get("boots", {})
        self.assertTrue(boots_map, "Missing V3 boots metrics in joint_topology")
        for b_side in ("boot_l", "boot_r"):
            self.assertIn(b_side, boots_map)
            b_info = boots_map[b_side]
            self.assertGreaterEqual(b_info["quad_ratio"], 0.85, b_side)

        # .blend output & Source_HighPoly hidden check
        blend_files = list(out_dir.glob("*.blend"))
        self.assertTrue(blend_files, "No .blend file produced in output_dir")
        self.assertGreater(blend_files[0].stat().st_size, 10000)
        res_vis = subprocess.run(
            [
                str(BLENDER_EXE),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python-expr",
                f"import bpy; bpy.ops.wm.open_mainfile(filepath=r'{blend_files[0]}', load_ui=False, use_scripts=False); src=bpy.data.collections.get('Source_HighPoly'); assert src is not None and src.hide_viewport, 'Source_HighPoly not hidden'; assert all(o.hide_viewport for o in src.objects if o.type=='MESH'), 'Source meshes visible'; print('SOURCE_HIDDEN_OK')",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(res_vis.returncode, 0, msg=res_vis.stdout + "\n" + res_vis.stderr)
        self.assertIn("SOURCE_HIDDEN_OK", res_vis.stdout)

        # Baked 5-atlas PNG textures
        for atlas_prefix in BY_PART_ATLAS_PREFIXES:
            self.assertTrue(
                list(out_dir.rglob(f"{atlas_prefix}_BaseColor.png")),
                f"Missing {atlas_prefix}_BaseColor.png",
            )
            self.assertTrue(
                list(out_dir.rglob(f"{atlas_prefix}_Normal.png")),
                f"Missing {atlas_prefix}_Normal.png",
            )
            self.assertTrue(
                list(out_dir.rglob(f"{atlas_prefix}_AO.png")),
                f"Missing {atlas_prefix}_AO.png",
            )

        # 8 verification preview images
        for name in PREVIEW_FILES:
            matches = list(out_dir.rglob(name))
            self.assertTrue(matches, f"Missing preview render {name}")
            self.assertGreater(matches[0].stat().st_size, 1000, f"Empty preview {name}")


if __name__ == "__main__":
    unittest.main()
