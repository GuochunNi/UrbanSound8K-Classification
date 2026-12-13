"""Local UrbanSound8K demo. Open only on the loopback interface."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import traceback
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser

from engine import Engine, MAX_BYTES, project_path

ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
HERE = Path(__file__).resolve().parent
IDENTITY = b"UrbanSound8K local demo v1"
LOCK = threading.BoundedSemaphore(2)
INFER = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, media="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        host = self.headers.get("Host")
        return host in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}") and (
            self.headers.get("Origin") in (None, "http://" + host))

    def do_GET(self):
        if not self.local():
            return self.reply({"error": "Local requests only."}, status=403)
        path = urlsplit(self.path).path
        if path in ASSETS:
            filename, media = ASSETS[path]
            return self.reply((HERE / filename).read_bytes(), media)
        if path == "/health":
            return self.reply(IDENTITY, "text/plain")
        if path == "/catalog":
            return self.reply(self.server.engine.info)
        self.reply({}, status=404)

    def do_POST(self):
        if not self.local() or self.headers.get("X-UrbanSound") != "1":
            return self.reply({"error": "Local requests only."}, status=403)
        if not LOCK.acquire(False):
            return self.reply({"error": "Busy. Try again in a moment."}, status=429)
        try:
            engine = self.server.engine
            index = None
            if self.path.startswith("/sample/") and self.path[8:].isdigit():
                index = int(self.path[8:])
                if not 0 <= index < len(engine.paths):
                    raise ValueError("Unknown sample.")
                data = engine.paths[index].read_bytes()
            elif self.path == "/upload":
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("Choose a nonempty WAV up to 32 MB.")
                self.connection.settimeout(30)
                data = self.rfile.read(size)
            else:
                return self.reply({"error": "Unknown route."}, status=404)
            with INFER:
                result = engine.analyze(data, index)
            self.reply(result)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        except ValueError as exc:
            self.reply({"error": str(exc)}, status=400)
        except Exception:
            traceback.print_exc()
            self.reply({"error": "Analysis failed. Check the WAV and the local console."}, status=500)
        finally:
            LOCK.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    for port in range(args.port, args.port+10):
        url = f"http://127.0.0.1:{port}/"
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            try:
                with urlopen(url+"health", timeout=.5) as response:
                    if response.read(128) != IDENTITY:
                        continue
            except OSError:
                continue
            print("Already running at", url)
            if not args.no_browser:
                webbrowser.open(url)
            return
        break
    else:
        raise RuntimeError("No free local port. Try app.py --port 8890")
    with server:
        print("Loading three models ...", flush=True)
        server.engine = Engine(project_path())
        print(f"Ready at {url}  |  Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
