"""Cross-platform standalone binary builder & packager for ConceptLab.

Usage:
  python scripts/build.py                 # Build standalone binary in dist/ConceptLab (or .app on macOS)
  python scripts/build.py --smoke-test    # Build and verify /api/health, /, and /api/r/status
  python scripts/build.py --package       # Also create macOS .dmg or Linux .tar.gz
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_NAME = "ConceptLab"

HIDDEN_IMPORTS = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "anyio._backends._asyncio",
    "multipart",
    "python_multipart",
    "sklearn.utils._cython_blas",
    "sklearn.neighbors._typedefs",
    "sklearn.neighbors._quad_tree",
    "sklearn.tree._utils",
    "sklearn.utils._weight_vector",
]


def read_version() -> str:
    vfile = ROOT_DIR / "VERSION"
    if vfile.is_file():
        return vfile.read_text(encoding="utf-8").strip() or "3.0.0"
    return "3.0.0"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_pyinstaller(clean: bool = True) -> Path:
    dist_dir = ROOT_DIR / "dist"
    build_dir = ROOT_DIR / "build"
    if clean:
        for d in (dist_dir, build_dir):
            if d.exists():
                shutil.rmtree(d)

    sep = os.pathsep
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        APP_NAME,
        "--paths",
        str(ROOT_DIR),
        "--add-data",
        f"{ROOT_DIR / 'frontend'}{sep}frontend",
        "--add-data",
        f"{ROOT_DIR / 'VERSION'}{sep}.",
        "--add-data",
        f"{ROOT_DIR / 'LICENSE'}{sep}.",
        "--collect-submodules",
        "backend",
    ]

    if sys.platform == "darwin":
        cmd.append("--windowed")
        cmd.extend(["--osx-bundle-identifier", "org.conceptlab.app"])

    for mod in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])

    cmd.append(str(ROOT_DIR / "run.py"))

    print("Running PyInstaller:")
    print(" ", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)

    if sys.platform == "darwin":
        app_bundle = dist_dir / f"{APP_NAME}.app"
        if app_bundle.exists():
            return app_bundle
    return dist_dir / APP_NAME


def resolve_executable(bundle_path: Path) -> Path:
    if sys.platform == "darwin" and bundle_path.suffix == ".app":
        return bundle_path / "Contents" / "MacOS" / APP_NAME
    if sys.platform == "win32":
        return bundle_path / f"{APP_NAME}.exe"
    return bundle_path / APP_NAME


def smoke_test_binary(bundle_path: Path, timeout: float = 35.0) -> None:
    exe = resolve_executable(bundle_path)
    if not exe.is_file():
        raise FileNotFoundError(f"Built executable not found at {exe}")

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    print(f"Smoke-testing built binary: {exe} on {base_url}")

    with tempfile.TemporaryDirectory() as tmpdir:
        env = os.environ.copy()
        env["CONCEPTLAB_DATA_DIR"] = tmpdir
        proc = subprocess.Popen(
            [str(exe), "--host", "127.0.0.1", "--port", str(port), "--no-browser"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            deadline = time.monotonic() + timeout
            healthy = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"Binary exited prematurely (code {proc.returncode}):\n{out}")
                try:
                    with urllib.request.urlopen(f"{base_url}/api/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            payload = json.loads(resp.read().decode("utf-8"))
                            assert payload.get("status") == "ok", f"Unexpected health payload: {payload}"
                            healthy = True
                            break
                except Exception:
                    time.sleep(0.4)

            if not healthy:
                raise RuntimeError(f"Built binary did not become healthy within {timeout}s.")

            with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8", errors="replace")
                assert "ConceptLab" in html

            with urllib.request.urlopen(f"{base_url}/api/r/status", timeout=10.0) as resp:
                assert resp.status == 200
                r_payload = json.loads(resp.read().decode("utf-8"))
                assert "r_status" in r_payload

            print("Smoke test PASSED: /api/health, /, and /api/r/status returned 200 OK.")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def package_artifact(bundle_path: Path) -> Path:
    dist_dir = ROOT_DIR / "dist"
    if sys.platform == "darwin":
        dmg_path = dist_dir / f"{APP_NAME}-macOS.dmg"
        if dmg_path.exists():
            dmg_path.unlink()
        with tempfile.TemporaryDirectory() as staging:
            stage_dir = Path(staging)
            target_app = stage_dir / f"{APP_NAME}.app"
            shutil.copytree(bundle_path, target_app, symlinks=True)
            os.symlink("/Applications", stage_dir / "Applications")
            subprocess.run(
                [
                    "hdiutil",
                    "create",
                    "-volname",
                    APP_NAME,
                    "-srcfolder",
                    str(stage_dir),
                    "-ov",
                    "-format",
                    "UDZO",
                    str(dmg_path),
                ],
                check=True,
            )
        print(f"Created macOS DMG: {dmg_path}")
        return dmg_path

    if sys.platform.startswith("linux"):
        tar_path = dist_dir / f"{APP_NAME}-Linux.tar.gz"
        if tar_path.exists():
            tar_path.unlink()
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(bundle_path, arcname=APP_NAME)
        print(f"Created Linux archive: {tar_path}")
        return tar_path

    # On Windows, Inno Setup compiles dist/ConceptLab into dist/ConceptLab-Windows-Setup.exe
    print(f"Windows bundle ready for Inno Setup at: {bundle_path}")
    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone ConceptLab binaries.")
    parser.add_argument("--no-clean", action="store_true", help="Do not delete existing build/ and dist/ directories")
    parser.add_argument("--smoke-test", action="store_true", help="Launch the compiled binary and verify HTTP health")
    parser.add_argument("--package", action="store_true", help="Package into platform archive (.dmg / .tar.gz)")
    args = parser.parse_args()

    print(f"Building {APP_NAME} v{read_version()} on {sys.platform} ({sys.version.split()[0]})")
    bundle_path = build_pyinstaller(clean=not args.no_clean)
    print(f"Built bundle: {bundle_path}")

    if args.smoke_test:
        smoke_test_binary(bundle_path)

    if args.package:
        package_artifact(bundle_path)


if __name__ == "__main__":
    main()
