"""CLI & desktop launcher for the ConceptLab local web workbench."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def find_available_port(host: str, preferred_port: int, max_tries: int = 50) -> int:
    """Return preferred_port if available, otherwise the next free local TCP port."""
    bind_host = host or "127.0.0.1"
    for offset in range(max_tries):
        candidate = preferred_port + offset
        if candidate > 65535:
            break
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((bind_host, candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def wait_for_server(host: str, port: int, timeout: float = 15.0) -> bool:
    """Wait until the local HTTP server accepts TCP connections."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _open_browser_when_ready(host: str, port: int, url: str) -> None:
    if wait_for_server(host, port, timeout=15.0):
        try:
            webbrowser.open(url)
        except Exception:
            pass


def _launch_pywebview(host: str, port: int, url: str, asgi_app: object) -> bool:
    """Launch ConceptLab in a native desktop window using pywebview if installed."""
    try:
        import webview  # type: ignore[import-not-found]
    except ImportError:
        print("  [info] pywebview is not installed; falling back to default web browser.")
        return False

    config = uvicorn.Config(asgi_app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if not wait_for_server(host, port, timeout=15.0):
        print("  [warn] Local server did not respond in time.")
        server.should_exit = True
        return False

    webview.create_window(
        "ConceptLab — Conceptual Framework & Causal Super Learner Lab",
        url,
        width=1360,
        height=880,
        min_size=(960, 640),
    )
    webview.start()
    server.should_exit = True
    return True


def main() -> None:
    _configure_stdio_utf8()

    parser = argparse.ArgumentParser(description="Start the ConceptLab local web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Preferred bind port (default: 8765)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the default web browser automatically (enabled by default in compiled builds)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on startup",
    )
    parser.add_argument(
        "--desktop",
        action="store_true",
        help="Open inside a native desktop window via pywebview (falls back to browser if unavailable)",
    )
    args = parser.parse_args()

    # Ensure source root is importable when invoked outside the repo directory
    if not getattr(sys, "frozen", False):
        root = Path(__file__).resolve().parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

    from backend.app import app as asgi_app
    from backend.paths import get_app_version, get_data_root, is_frozen

    chosen_port = find_available_port(args.host, args.port)
    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{browser_host}:{chosen_port}"
    version = get_app_version()

    print("=" * 64)
    print(f"  ConceptLab v{version} -- Conceptual Framework & Causal Super Learner")
    if chosen_port != args.port:
        print(f"  Port {args.port} was busy; automatically bound to port {chosen_port}.")
    print(f"  Open in browser: {url}")
    print(f"  Data directory:  {get_data_root() / 'data'}")
    print("=" * 64)

    if args.desktop and not args.reload:
        if _launch_pywebview(args.host, chosen_port, url, asgi_app):
            return

    should_open_browser = (args.open_browser or is_frozen()) and not args.no_browser
    if should_open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, chosen_port, url),
            daemon=True,
        ).start()

    if args.reload and not is_frozen():
        uvicorn.run(
            "backend.app:app",
            host=args.host,
            port=chosen_port,
            reload=True,
            log_level="info",
        )
    else:
        uvicorn.run(
            asgi_app,
            host=args.host,
            port=chosen_port,
            reload=False,
            log_level="info",
        )


if __name__ == "__main__":
    main()
