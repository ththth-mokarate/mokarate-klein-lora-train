#!/usr/bin/env python3
"""File server for the Mokarate Klein LoRA training container.

Salad's readiness probe hits /ready.  The operator harvests train.log,
sample images, and checkpoint .safetensors files from the output directory
through the gateway while training is still running.  Range requests are
supported so a 92 MB rank-32 checkpoint can be fetched in resumable chunks.
"""

import json
import os
import re
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = os.path.abspath(os.environ.get("OUTPUT_DIR", "/app/ai-toolkit/output"))
os.makedirs(ROOT, exist_ok=True)


class DualStackServer(ThreadingHTTPServer):
    """Listen on IPv6 with V6ONLY off; Salad's gateway routes over IPv6."""

    address_family = socket.AF_INET6

    def server_bind(self):
        try:
            self.socket.setsockopt(
                socket.IPPROTO_IPV6, getattr(socket, "IPV6_V6ONLY", 26), 0
            )
        except OSError:
            pass
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, body: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/ready":
            self.send_bytes(b"ok", "text/plain")
            return
        if path == "/status":
            done_path = os.path.join(ROOT, "TRAINING_DONE")
            body = json.dumps(
                {
                    "dataset_profile": os.environ.get("DATASET_PROFILE", ""),
                    "run_name": os.environ.get("RUN_NAME", ""),
                    "training_done": os.path.isfile(done_path),
                    "done_marker": (
                        open(done_path, encoding="utf-8").read().strip()
                        if os.path.isfile(done_path)
                        else None
                    ),
                }
            ).encode()
            self.send_bytes(body, "application/json")
            return

        rel = path.lstrip("/")
        full = os.path.abspath(os.path.join(ROOT, rel))
        if full != ROOT and not full.startswith(ROOT + os.sep):
            self.send_error(403)
            return
        if os.path.isdir(full):
            entries = []
            for name in sorted(os.listdir(full)):
                item = os.path.join(full, name)
                entries.append(
                    {
                        "name": name,
                        "bytes": os.path.getsize(item) if os.path.isfile(item) else None,
                        "is_dir": os.path.isdir(item),
                    }
                )
            self.send_bytes(json.dumps(entries).encode(), "application/json")
            return
        if not os.path.isfile(full):
            self.send_error(404)
            return

        size = os.path.getsize(full)
        range_header = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                if match.group(1):
                    start = int(match.group(1))
                if match.group(2):
                    end = min(int(match.group(2)), size - 1)
                status = 206
        if start > end or start >= size:
            self.send_error(416)
            return

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(full, "rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


if __name__ == "__main__":
    DualStackServer(("::", 3000), Handler).serve_forever()
