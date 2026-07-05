from __future__ import annotations

import argparse
import sys
import threading
import webbrowser


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the survey harness web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-open", action="store_true", help="Don't auto-open the browser.")
    args = parser.parse_args()

    from src.harness.web.server import serve

    if not args.no_open:
        url = f"http://{args.host}:{args.port}/"
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
