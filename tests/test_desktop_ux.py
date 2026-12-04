"""Unit tests for Phase 2 desktop UX: frozen paths, port selection, and graceful R handling."""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import paths, r_runtime
import run as launcher


class TestDesktopUXAndPackaging(unittest.TestCase):
    def test_paths_normal_and_frozen_resolution(self) -> None:
        self.assertFalse(paths.is_frozen())
        self.assertEqual(paths.get_resource_dir(), ROOT_DIR)
        self.assertTrue((paths.get_frontend_dir() / "index.html").is_file())
        self.assertTrue(bool(paths.get_app_version()))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / "frontend").mkdir()
            # Simulate PyInstaller _MEIPASS
            with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(
                sys, "_MEIPASS", str(tmp_path), create=True
            ):
                self.assertTrue(paths.is_frozen())
                self.assertEqual(paths.get_resource_dir(), tmp_path.resolve())
                self.assertEqual(paths.get_frontend_dir(), tmp_path.resolve() / "frontend")

            # Simulate CONCEPTLAB_DATA_DIR override
            data_override = tmp_path / "custom_data"
            with mock.patch.dict(os.environ, {"CONCEPTLAB_DATA_DIR": str(data_override)}):
                resolved = paths.get_data_root()
                self.assertEqual(resolved, data_override.resolve())
                self.assertTrue(resolved.is_dir())

    def test_find_available_port_skips_busy_port(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            busy_port = blocker.getsockname()[1]

            chosen = launcher.find_available_port("127.0.0.1", busy_port, max_tries=20)
            self.assertNotEqual(chosen, busy_port)
            self.assertGreater(chosen, 0)

    def test_graceful_missing_r_status(self) -> None:
        url = r_runtime.get_r_install_url()
        self.assertTrue(url.startswith("https://cran.r-project.org/"))

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(r_runtime, "find_rscript", return_value=None):
                st = r_runtime.get_r_status(tmpdir)
                self.assertFalse(st["available"])
                self.assertIsNone(st["rscript_path"])
                self.assertEqual(st["install_url"], url)
                self.assertIn("not detected", st["message"].lower())
                self.assertGreater(len(st["r_learners"]), 0)
                self.assertTrue(all(not lr["installed"] for lr in st["r_learners"]))


if __name__ == "__main__":
    unittest.main()
