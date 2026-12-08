import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"  # 384-dimension vectors
PORT = 8080

print(f"Loading {MODEL} (first run downloads it from Hugging Face)...")
model = TextEmbedding(MODEL)
print(f"Ready on http://localhost:{PORT}  (Ctrl+C to stop)")

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/health":
            self._send(200, {"status": "ok", "model": MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        inputs = data.get("inputs", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        vectors = [v.tolist() for v in model.embed(inputs)]
        print(f"embedded {len(inputs)} text(s)")
        self._send(200, vectors)

    def log_message(self, *args):
        pass

ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()