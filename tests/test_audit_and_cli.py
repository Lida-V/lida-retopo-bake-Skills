# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""CLI safety guards, exit codes, and audit snapshot/report tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_PARENT = REPO_ROOT / "addon"
CLI_PATH = REPO_ROOT / "addon" / "lida_retopo_bake" / "cli.py"


def _resolve_blender_exe() -> Path | None:
    env_val = os.environ.get("BLENDER_EXE", "").strip()
    if env_val:
        return Path(env_val)
    found = shutil.which("blender")
    return Path(found) if found else None


BLENDER_EXE = _resolve_blender_exe()

if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))


def _run_cli(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    cmd = [
        str(BLENDER_EXE),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(CLI_PATH),
        "--",
        *args,
    ]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


class TestReportHelper(unittest.TestCase):
    def test_make_report_schema_and_required_keys(self):
        from lida_retopo_bake.core import make_report

        rep = make_report("lida.test/v1", status="ok", count=3)
        self.assertEqual(rep["schema"], "lida.test/v1")
        self.assertEqual(rep["status"], "ok")
        self.assertIsInstance(rep["warnings"], list)
        self.assertIsInstance(rep["unverified"], list)
        self.assertEqual(rep["count"], 3)

    def test_v2_core_constants_present(self):
        from lida_retopo_bake import core

        for const_name in (
            "VG_EYE_RIM_L",
            "VG_EYE_RIM_R",
            "VG_EYE_UPPER_L",
            "VG_EYE_LOWER_L",
            "VG_EYE_UPPER_R",
            "VG_EYE_LOWER_R",
            "VG_EYE_INNER_WALL",
            "VG_EYE_BALL_L",
            "VG_EYE_BALL_R",
            "MAT_EYE_SURFACE",
            "ATLAS_MODES",
            "RETOPO_MODES",
            "VG_HAND_WRIST",
            "VG_HAND_PALM",
            "VG_FINGER_THUMB",
            "VG_FINGER_INDEX",
            "VG_FINGER_MIDDLE",
            "VG_FINGER_RING",
            "VG_FINGER_PINKY",
        ):
            self.assertTrue(hasattr(core, const_name), f"Missing V2 constant: {const_name}")
        self.assertIn("BY_PART_ATLAS", core.ATLAS_MODES)
        self.assertIn("TWO_ATLAS", core.ATLAS_MODES)
        self.assertIn("SINGLE_ATLAS", core.ATLAS_MODES)
        self.assertIn("STRUCTURED_HYBRID", core.RETOPO_MODES)


@unittest.skipUnless(
    BLENDER_EXE is not None and BLENDER_EXE.is_file(),
    f"Blender executable not found: {BLENDER_EXE}",
)
class TestCLISafetyAndExitCodes(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="lida_cli_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_cli_help_and_subcommands(self):
        res = _run_cli(["--help"])
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        combined = res.stdout + res.stderr
        for sub in (
            "inspect",
            "face-retopo",
            "mouth-build",
            "retopo",
            "shrinkwrap",
            "uv",
            "bake",
            "audit",
            "preview",
            "pipeline",
        ):
            self.assertIn(sub, combined, f"Missing subcommand {sub} in --help output")

    def test_pipeline_help_v2_options(self):
        res = _run_cli(["pipeline", "--help"])
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        combined = res.stdout + res.stderr
        self.assertIn("BY_PART_ATLAS", combined)
        self.assertIn("STRUCTURED_HYBRID", combined)

    def test_invalid_arguments_exit_code_2(self):
        res = _run_cli(["unknown-subcommand-xyz"])
        self.assertEqual(res.returncode, 2, msg=res.stdout + "\n" + res.stderr)

    def test_missing_input_returns_nonzero_and_writes_report(self):
        missing_input = self.tmpdir / "does_not_exist.zip"
        report_path = self.tmpdir / "err_report.json"
        out_dir = self.tmpdir / "out_missing"
        res = _run_cli(
            [
                "pipeline",
                "--input",
                str(missing_input),
                "--output-dir",
                str(out_dir),
                "--report",
                str(report_path),
            ]
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(res.returncode, (1, 2))
        self.assertTrue(report_path.exists(), "Error JSON report should be written on failure")
        data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("status"), "error")

    def test_reject_existing_output_without_force(self):
        dummy_zip = self.tmpdir / "dummy_input.zip"
        dummy_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        existing_dir = self.tmpdir / "existing_out"
        existing_dir.mkdir(parents=True, exist_ok=True)
        (existing_dir / "marker.txt").write_text("keep", encoding="utf-8")
        report_path = self.tmpdir / "existing_report.json"

        res = _run_cli(
            [
                "pipeline",
                "--input",
                str(dummy_zip),
                "--output-dir",
                str(existing_dir),
                "--report",
                str(report_path),
            ]
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual((existing_dir / "marker.txt").read_text(encoding="utf-8"), "keep")
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(data.get("status"), "error")

    def test_reject_same_path_as_input(self):
        fake_blend = self.tmpdir / "model.blend"
        fake_blend.write_bytes(b"placeholder")
        report_path = self.tmpdir / "same_path_report.json"

        # Try commands that take --input and --output (e.g. retopo or shrinkwrap or face-retopo)
        res = _run_cli(
            [
                "retopo",
                "--input",
                str(fake_blend),
                "--output",
                str(fake_blend),
                "--report",
                str(report_path),
                "--force",
            ]
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(fake_blend.read_bytes(), b"placeholder")
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(data.get("status"), "error")


if __name__ == "__main__":
    unittest.main()
