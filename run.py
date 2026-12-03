"""CLI launcher for the ConceptLab local web workbench."""

from __future__ import annotations

import argparse
import sys
import threading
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


def main() -> None:
    _configure_stdio_utf8()

    parser = argparse.ArgumentParser(description="Start the ConceptLab local web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--open-browser", action="store_true", help="Open the default web browser automatically")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("  ConceptLab -- Conceptual Framework & Causal Super Learner Lab")
    print(f"  Open in browser: {url}")
    print("=" * 64)

    if args.open_browser:
        threading.Timer(1.3, lambda: webbrowser.open(url)).start()

    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
