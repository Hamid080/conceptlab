"""Path resolution helpers that work in source, PyInstaller, and Nuitka builds."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller or Nuitka compiled binary."""
    if getattr(sys, "frozen", False):
        return True
    if hasattr(sys, "_MEIPASS"):
        return True
    if "__compiled__" in globals():
        return True
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "__compiled__"):
        return True
    return False


def get_resource_dir() -> Path:
    """Return the directory containing bundled read-only assets (e.g. frontend/, VERSION)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass).resolve()

    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "frontend").exists():
            return exe_dir
        mac_resources = exe_dir.parent / "Resources"
        if (mac_resources / "frontend").exists():
            return mac_resources
        return exe_dir

    return Path(__file__).resolve().parent.parent


def get_frontend_dir() -> Path:
    """Return the path to the bundled frontend static directory."""
    return get_resource_dir() / "frontend"


def get_data_root() -> Path:
    """Return the writable root directory for ConceptLab runtime data (data/projects, data/r_libs)."""
    override = os.environ.get("CONCEPTLAB_DATA_DIR", "").strip()
    if override:
        root = Path(override).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    if is_frozen():
        if os.environ.get("CONCEPTLAB_PORTABLE", "").strip().lower() in ("1", "true", "yes"):
            root = Path(sys.executable).resolve().parent
        elif sys.platform == "win32":
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
            root = base / "ConceptLab"
        elif sys.platform == "darwin":
            root = Path.home() / "Library" / "Application Support" / "ConceptLab"
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
            root = base / "ConceptLab"
        root.mkdir(parents=True, exist_ok=True)
        return root

    return get_resource_dir()


def get_app_version() -> str:
    """Read application version from bundled VERSION file."""
    vfile = get_resource_dir() / "VERSION"
    if vfile.is_file():
        try:
            return vfile.read_text(encoding="utf-8").strip() or "3.0.0"
        except Exception:
            pass
    return "3.0.0"
