"""Loopback-only local dashboard. No telemetry, persistence or audio uploads elsewhere."""

from __future__ import annotations
import argparse, json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit
from .audio import ROOT, MAX_BYTES
from .infer import analyze

FILES = {
    "/": ("soundatlas/index.html", "text/html; charset=utf-8"),
    "/app.js": ("soundatlas/app.js", "text/javascript"),
    "/style.css": ("soundatlas/style.css", "text/css"),
    "/example.wav": ("assets/example.wav", "audio/wav"),
    "/metrics.json": ("reports/metrics.json", "application/json"),
}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def error(self, n, msg):
        self.reply(n, json.dumps({"error": msg}).encode())

    def parse_request(self):
        if not super().parse_request():
            return False
        allowed = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }
        if self.headers.get("Host", "") not in allowed:
            self.error(403, "Loopback host required.")
            return False
        return True

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            return self.reply(200, b'{"status":"ok"}')
        if path == "/api/example":
            return self.reply(
                200,
                json.dumps(
                    analyze((ROOT / "assets/example.wav").read_bytes())
                ).encode(),
            )
        if path not in FILES:
            return self.error(404, "Not found")
        name, ctype = FILES[path]
        self.reply(200, (ROOT / name).read_bytes(), ctype)

    def do_POST(self):
        if self.path != "/api/analyze":
            return self.error(404, "Not found")
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.error(403, "Cross-origin request refused.")
        if self.headers.get_content_type() not in (
            "audio/wav",
            "audio/x-wav",
            "application/octet-stream",
        ):
            return self.error(415, "Send WAV bytes with Content-Type: audio/wav.")
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.error(411, "Content-Length required.")
        if not 0 < n <= MAX_BYTES:
            return self.error(413, "Choose a WAV file up to 8 MiB.")
        try:
            payload = analyze(self.rfile.read(n))
        except ValueError as e:
            return self.error(422, str(e))
        self.reply(200, json.dumps(payload).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8792)
    args = ap.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as http:
        print(f"SoundAtlas: http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
