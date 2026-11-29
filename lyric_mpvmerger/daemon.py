"""Shared persistent local GPU/CPU inference daemon for Lyric-MPVmerger.

Keeps ONNX Wav2Vec2 weights resident across OP/ED requests, episode changes, and multiple
mpv / Seanime / Stremio instances without duplicating VRAM, with configurable idle unloading and
clean shutdown.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .onnx_inference import OnnxSingingEngine, find_onnx_model
from .state import ROOT, Problem, atomic_write


INFO_FILENAME = "daemon.json"
LOCK_FILENAME = "daemon.lock"


def _info_path(store_folder: Path) -> Path:
    return Path(store_folder) / INFO_FILENAME


def _lock_path(store_folder: Path) -> Path:
    return Path(store_folder) / LOCK_FILENAME


def _read_info(store_folder: Path) -> dict | None:
    p = _info_path(store_folder)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _http_request(port: int, path: str, token: str, method: str = "GET",
                  body: bytes | None = None, timeout: float = 2.0) -> tuple[int, bytes]:
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/octet-stream"
    req = Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers, method=method)
    with urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def daemon_status(store_folder: Path) -> dict | None:
    info = _read_info(store_folder)
    if not info or not info.get("port") or not info.get("token"):
        return None
    try:
        status, raw = _http_request(int(info["port"]), "/health", str(info["token"]), timeout=0.8)
        if status == 200:
            data = json.loads(raw.decode("utf-8"))
            data["pid"] = info.get("pid")
            data["port"] = info.get("port")
            return data
    except (OSError, ValueError, URLError):
        return None
    return None


def _matches_settings(health: dict, settings: dict, model_path: Path) -> bool:
    want_dev = str(settings.get("inference_device", "auto")).lower()
    if health.get("configured_device") and health.get("configured_device") != want_dev:
        return False
    if health.get("model_path") and Path(health["model_path"]).resolve() != model_path.resolve():
        return False
    return True


def _detached_flags() -> int:
    if os.name != "nt":
        return 0
    return (
        getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    )


def _daemon_command(store_folder: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        cmd = [sys.executable]
    else:
        cmd = [sys.executable, str(ROOT / "run.py")]
    cfg = os.environ.get("LYRIC_MPVMERGER_CONFIG")
    if cfg:
        cmd.extend(["--config", cfg])
    cmd.extend(["--home", str(store_folder), "daemon"])
    return cmd


def _acquire_start_lock(store_folder: Path, wait_seconds: float = 6.0) -> Path | None:
    lock = _lock_path(store_folder)
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
            return lock
        except FileExistsError:
            # Break stale locks older than 20 seconds.
            try:
                if time.time() - lock.stat().st_mtime > 20:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.1)
    return None


def ensure_daemon(settings: dict, store_folder: Path, warmup: bool = False) -> tuple[int, str]:
    """Connect to the shared local inference daemon, starting it once if needed."""
    store_folder = Path(store_folder).resolve()
    located = find_onnx_model(store_folder, settings)
    if not located:
        raise Problem("ONNX singing model not found.")
    model_path, _ = located

    health = daemon_status(store_folder)
    if health and _matches_settings(health, settings, model_path):
        info = _read_info(store_folder)
        if info:
            if warmup and not health.get("loaded"):
                try:
                    _http_request(int(info["port"]), "/v1/warmup", str(info["token"]), method="POST", body=b"", timeout=1.0)
                except OSError:
                    pass
            return int(info["port"]), str(info["token"])

    lock = _acquire_start_lock(store_folder)
    try:
        # Re-check after acquiring startup lock (another mpv window may have just started it).
        health = daemon_status(store_folder)
        if health and _matches_settings(health, settings, model_path):
            info = _read_info(store_folder)
            if info:
                return int(info["port"]), str(info["token"])
        elif health:
            stop_daemon(store_folder)

        _info_path(store_folder).unlink(missing_ok=True)
        cmd = _daemon_command(store_folder)
        kwargs: dict = dict(
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        if os.name == "nt":
            kwargs["creationflags"] = _detached_flags()
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(cmd, **kwargs)

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            health = daemon_status(store_folder)
            if health:
                info = _read_info(store_folder)
                if info:
                    if warmup and not health.get("loaded"):
                        try:
                            _http_request(int(info["port"]), "/v1/warmup", str(info["token"]),
                                          method="POST", body=b"", timeout=1.0)
                        except OSError:
                            pass
                    return int(info["port"]), str(info["token"])
            time.sleep(0.1)
    finally:
        if lock is not None:
            lock.unlink(missing_ok=True)

    raise Problem("Lyric-MPVmerger inference daemon did not start in time.")


def warmup_daemon(settings: dict, store_folder: Path) -> dict:
    """Start the shared daemon and asynchronously preload ONNX weights into GPU/RAM."""
    port, token = ensure_daemon(settings, store_folder, warmup=True)
    try:
        _, raw = _http_request(port, "/v1/warmup", token, method="POST", body=b"", timeout=2.0)
        return json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return {"status": "warming", "port": port}


def infer_via_daemon(pcm_bytes: bytes, settings: dict, store_folder: Path, timeout: float = 180.0) -> bytes:
    """Send 16 kHz PCM bytes to the persistent inference daemon and return <f2 scores."""
    port, token = ensure_daemon(settings, store_folder, warmup=False)
    status, raw = _http_request(port, "/v1/infer", token, method="POST", body=pcm_bytes, timeout=timeout)
    if status != 200 or not raw or len(raw) % 64:
        raise Problem("Inference daemon returned invalid acoustic scores.")
    return raw


def stop_daemon(store_folder: Path) -> dict:
    store_folder = Path(store_folder).resolve()
    info = _read_info(store_folder)
    if not info or not info.get("port") or not info.get("token"):
        return {"status": "not_running"}
    try:
        _http_request(int(info["port"]), "/v1/shutdown", str(info["token"]), method="POST", body=b"", timeout=2.0)
    except OSError:
        pass
    _info_path(store_folder).unlink(missing_ok=True)
    return {"status": "stopped"}


def run_daemon(settings: dict, store_folder: Path) -> None:
    """Run the persistent local ONNX inference daemon until idle timeout or shutdown."""
    store_folder = Path(store_folder).resolve()
    located = find_onnx_model(store_folder, settings)
    if not located:
        raise Problem("ONNX singing model not found.")
    model_path, _ = located
    engine = OnnxSingingEngine(model_path, settings)
    token = secrets.token_urlsafe(32)
    idle_limit = int(settings.get("daemon_idle_seconds", 300))
    configured_device = str(settings.get("inference_device", "auto")).lower()

    state_lock = threading.Lock()
    state = {"last_used": time.monotonic(), "active": 0, "warming": False, "shutdown": False}
    stop_event = threading.Event()

    def touch(delta: int = 0) -> None:
        with state_lock:
            state["active"] = max(0, state["active"] + delta)
            state["last_used"] = time.monotonic()

    def start_warmup() -> None:
        with state_lock:
            if engine.loaded or state["warming"]:
                state["last_used"] = time.monotonic()
                return
            state["warming"] = True
            state["last_used"] = time.monotonic()

        def _bg():
            try:
                engine.ensure_loaded()
            except Exception:
                pass
            finally:
                with state_lock:
                    state["warming"] = False
                    state["last_used"] = time.monotonic()

        threading.Thread(target=_bg, name="lyric-mpvmerger-warmup", daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # Silent loopback daemon

        def _auth(self) -> bool:
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not self._auth():
                return self._send_json(401, {"error": "Unauthorized"})
            if self.path == "/health":
                with state_lock:
                    idle = round(time.monotonic() - state["last_used"], 1)
                    warming = state["warming"]
                    active = state["active"]
                return self._send_json(200, {
                    "status": "ok",
                    "loaded": engine.loaded,
                    "warming": warming,
                    "active": active,
                    "provider": engine.provider,
                    "configured_device": configured_device,
                    "model_path": str(model_path),
                    "load_seconds": engine.load_seconds,
                    "requests": engine.requests,
                    "idle_seconds": idle,
                    "idle_limit": idle_limit,
                })
            self._send_json(404, {"error": "Unknown route"})

        def do_POST(self):
            if not self._auth():
                return self._send_json(401, {"error": "Unauthorized"})
            size = int(self.headers.get("Content-Length", 0))
            if self.path == "/v1/warmup":
                if size > 0:
                    self.rfile.read(min(size, 65536))
                start_warmup()
                return self._send_json(200, {
                    "status": "ready" if engine.loaded else "warming",
                    "provider": engine.provider,
                    "model_path": str(model_path),
                })
            if self.path == "/v1/unload":
                if size > 0:
                    self.rfile.read(min(size, 65536))
                engine.unload()
                return self._send_json(200, {"status": "unloaded"})
            if self.path == "/v1/shutdown":
                if size > 0:
                    self.rfile.read(min(size, 65536))
                self._send_json(200, {"status": "shutting_down"})
                stop_event.set()
                threading.Thread(target=server.shutdown, daemon=True).start()
                return
            if self.path == "/v1/infer":
                if not 0 < size <= 64 * 1024 * 1024:
                    return self._send_json(413, {"error": "Invalid audio payload size"})
                pcm = self.rfile.read(size)
                touch(+1)
                try:
                    raw = engine.infer(pcm)
                except Exception as exc:
                    return self._send_json(500, {"error": str(exc)})
                finally:
                    touch(-1)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(404, {"error": "Unknown route"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_port
    info_path = _info_path(store_folder)
    atomic_write(info_path, json.dumps({
        "pid": os.getpid(),
        "port": port,
        "token": token,
        "model_path": str(model_path),
        "configured_device": configured_device,
        "started": time.time(),
    }, ensure_ascii=False).encode("utf-8"))

    # Preload model immediately if configured
    if settings.get("preload_model", True):
        start_warmup()

    def _idle_watchdog():
        while not stop_event.wait(10.0):
            if idle_limit <= 0:
                continue
            with state_lock:
                active = state["active"]
                warming = state["warming"]
                idle = time.monotonic() - state["last_used"]
            if active == 0 and not warming and idle >= idle_limit:
                engine.unload()
                stop_event.set()
                server.shutdown()
                return

    threading.Thread(target=_idle_watchdog, name="lyric-mpvmerger-idle", daemon=True).start()

    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        engine.unload()
        server.server_close()
        current = _read_info(store_folder)
        if current and current.get("pid") == os.getpid():
            info_path.unlink(missing_ok=True)
