import hmac
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import Resolver
from .providers import Network, candidates
from .state import Store


def serve(settings, folder, port, token):
    token = token or secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            raw = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(200, {"status": "ok"}) if self.path == "/health" else self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return self.reply(401, {"error": "A valid local bearer token is required"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536:
                    return self.reply(413, {"error": "Invalid request size"})
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                store = Store(folder)
                try:
                    if self.path == "/v1/resolve":
                        result = Resolver(store, settings, data).run()
                    elif self.path == "/v1/search":
                        notes = []
                        found = candidates(Network(store, settings["online"]), data["title"], data.get("artist", ""),
                                           settings["providers"], notes)
                        result = {"candidates": list(found), "notes": notes}
                    else:
                        return self.reply(404, {"error": "Unknown route"})
                finally:
                    store.db.close()
                self.reply(200, result)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                self.reply(400, {"error": str(exc)})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Lyric-MPVmerger listening on http://127.0.0.1:{server.server_port}\nBearer token: {token}", flush=True)
        server.serve_forever()
