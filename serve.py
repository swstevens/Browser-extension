"""
Local dev server for test.html.
Adds application/wasm MIME type so WebAssembly.instantiateStreaming works correctly.

Usage:
  uv run python serve.py          # serves on http://localhost:8080
  uv run python serve.py 9000     # custom port
"""

import http.server
import mimetypes
import sys

mimetypes.add_type("application/wasm", ".wasm")

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080

handler = http.server.SimpleHTTPRequestHandler
server = http.server.HTTPServer(("127.0.0.1", port), handler)
print(f"Serving at http://localhost:{port}/test.html")
print("Press Ctrl+C to stop.")
server.serve_forever()
