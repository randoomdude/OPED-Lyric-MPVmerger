import argparse
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from lyric_mpvmerger.daemon import daemon_status, run_daemon, stop_daemon, warmup_daemon
from lyric_mpvmerger.engine import Resolver, learn
from lyric_mpvmerger.media import hidden, remote, source_path
from lyric_mpvmerger.model_files import install
from lyric_mpvmerger.onnx_inference import available_providers, find_onnx_model
from lyric_mpvmerger.providers import Network, candidates, lrc_lines
from lyric_mpvmerger.readings import has_mecab
from lyric_mpvmerger.review import write_review
from lyric_mpvmerger.server import serve
from lyric_mpvmerger.state import ROOT, Problem, Store, atomic_write, config, executable, worker_python


def output(value):
    sys.stdout.buffer.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def clock(value):
    seconds = 0.
    for piece in value.split(":"):
        seconds = seconds * 60 + float(piece)
    return seconds


def choose_media():
    if os.name == "nt":
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        script = (ROOT / "windows/choose.ps1").read_text(encoding="utf-8-sig")
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        p = subprocess.run([str(shell), "-NoLogo", "-NoProfile", "-STA", "-EncodedCommand", encoded],
                           capture_output=True, creationflags=hidden())
        if p.returncode:
            raise Problem("The Windows episode picker could not open. You can also drop an episode onto Lyric-MPVmerger.exe.")
        return json.loads(p.stdout) if p.stdout.strip() else []
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    root = tk.Tk()
    root.title("Lyric-MPVmerger")
    root.resizable(False, False)
    box = ttk.Frame(root, padding=18)
    box.grid()
    picked = []
    def file():
        path = filedialog.askopenfilename(title="Choose an episode", filetypes=[
            ("Video files", "*.mkv *.mp4 *.webm *.avi *.m4v *.mov *.ts"), ("All files", "*.*")])
        if path:
            picked.extend((path, "", 0))
            root.destroy()
    def stream():
        url = entry.get().strip()
        if not remote(url):
            messagebox.showerror("Open stream", "Enter a playable HTTP or HTTPS video URL.")
            return
        show = title.get().strip()
        ep = episode.get().strip()
        if ep and not ep.isdecimal():
            messagebox.showerror("Open stream", "Enter an episode number.")
            return
        picked.extend((url, show, int(ep) if ep else 0))
        root.destroy()
    ttk.Button(box, text="Open episode file…", command=file).grid(row=0, column=0, columnspan=2, sticky="ew")
    ttk.Separator(box).grid(row=1, columnspan=2, sticky="ew", pady=14)
    ttk.Label(box, text="Stream URL").grid(row=2, column=0, sticky="w")
    entry = ttk.Entry(box, width=52)
    entry.grid(row=3, columnspan=2, sticky="ew", pady=(3, 9))
    ttk.Label(box, text="Series title (if missing from URL)").grid(row=4, column=0, sticky="w")
    ttk.Label(box, text="Episode").grid(row=4, column=1, sticky="w")
    title, episode = ttk.Entry(box, width=39), ttk.Entry(box, width=8)
    title.grid(row=5, column=0, sticky="ew", padx=(0, 7))
    episode.grid(row=5, column=1, sticky="ew")
    ttk.Button(box, text="Play stream in mpv", command=stream).grid(row=6, columnspan=2, sticky="ew", pady=(13, 0))
    root.mainloop()
    return picked


def player(settings, source, series="", episode=0):
    if not source:
        picked = choose_media()
        if not picked:
            return
        source, series, episode = picked
    env = os.environ.copy()
    if getattr(sys, "frozen", False):
        env["LYRIC_MPVMERGER_EXE"] = sys.executable
    else:
        env["LYRIC_MPVMERGER_ENTRY"] = str(ROOT / "run.py")
        env["LYRIC_MPVMERGER_PYTHON"] = sys.executable
    env["LYRIC_MPVMERGER_SERIES"] = series
    env["LYRIC_MPVMERGER_EPISODE"] = str(episode) if episode else ""
    source = source_path(source)
    env["LYRIC_MPVMERGER_OVERRIDE_SOURCE"] = source
    proc = subprocess.Popen([executable("mpv", settings), "--script=" + str(ROOT / "mpv/lyric_mpvmerger.lua"),
                             "--", source], env=env, creationflags=hidden(),
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"status": "playing", "pid": proc.pid}


def install_mpv(folder):
    root = Path(folder).resolve() if folder else (Path(os.environ["APPDATA"]) / "mpv" if os.name == "nt" else Path.home() / ".config/mpv")
    script = root / "scripts/lyric_mpvmerger.lua"
    opts = root / "script-opts/lyric_mpvmerger.conf"
    line = "engine=" + sys.executable if getattr(sys, "frozen", False) else "python=" + sys.executable + "\nentry=" + str(ROOT / "run.py")
    contents = [(script, (ROOT / "mpv/lyric_mpvmerger.lua").read_bytes()), (opts, (line + "\n").encode())]
    for file, data in contents:
        if file.exists() and file.read_bytes() != data:
            raise Problem(f"An existing Lyric-MPVmerger file differs at {file}. Choose a separate mpv config folder or move it first.")
    for file, data in contents:
        atomic_write(file, data)
    return {"status": "installed", "script": str(script), "settings": str(opts)}


def main():
    parser = argparse.ArgumentParser(prog="Lyric-MPVmerger", description="Japanese opening and ending lyrics for mpv")
    parser.add_argument("--config")
    parser.add_argument("--home", help="Library, reports and generated tracks folder")
    parser.add_argument("--offline", action="store_true", help="Use cached providers and local media or the supplied stream")
    sub = parser.add_subparsers(dest="action")
    play = sub.add_parser("play")
    gen = sub.add_parser("generate", help="Resolve an episode and write its lyric tracks locally")
    for p in (play, gen):
        p.add_argument("source", nargs="?" if p is play else None)
        p.add_argument("--series", default="")
        p.add_argument("--episode", type=int, default=0)
    gen.add_argument("--mal-id", type=int)
    gen.add_argument("--slot", choices=["OP", "ED"])
    gen.add_argument("--out-dir", type=Path)
    gen.add_argument("--lyrics", type=Path, help="Use your own UTF-8 text or LRC file as the only lyric source")
    gen.add_argument("--start", type=clock, help="Start of the supplied lyric recording in this episode")
    gen.add_argument("--end", type=clock, help="End of the supplied lyric recording in this episode")
    request = sub.add_parser("resolve", help="Read a UTF-8 JSON player request")
    inputs = request.add_mutually_exclusive_group()
    inputs.add_argument("--request", type=Path)
    inputs.add_argument("--request-json")
    look = sub.add_parser("search")
    look.add_argument("--title", required=True)
    look.add_argument("--artist", default="")
    save = sub.add_parser("learn", help="Save a user-reviewed song to the reusable library")
    save.add_argument("source")
    save.add_argument("--ass", required=True)
    save.add_argument("--slot", choices=["OP", "ED"], required=True)
    save.add_argument("--start", type=clock, required=True)
    save.add_argument("--end", type=clock, required=True)
    save.add_argument("--title", required=True)
    save.add_argument("--series", default="")
    styles = save.add_mutually_exclusive_group()
    styles.add_argument("--style", action="append", help="ASS lyric style; repeat for ruby layers")
    styles.add_argument("--lyrics-only", action="store_true", help="Every Dialogue event in this input is a lyric")
    sub.add_parser("setup-model", help="Download and verify the Japanese karaoke alignment model (1.26 GB)")
    sub.add_parser("daemon", help="Run the persistent local ONNX GPU/CPU inference daemon")
    sub.add_parser("warmup", help="Start the inference daemon and preload weights asynchronously")
    sub.add_parser("daemon-status", help="Inspect the running inference daemon")
    sub.add_parser("daemon-stop", help="Unload weights and stop the inference daemon")
    ins = sub.add_parser("install-mpv")
    ins.add_argument("--directory")
    server = sub.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    view = sub.add_parser("open-report")
    view.add_argument("path")
    sub.add_parser("doctor")
    if len(sys.argv) > 1 and (Path(sys.argv[1]).is_file() or remote(sys.argv[1])):
        sys.argv.insert(1, "play")
    args = parser.parse_args()
    settings = config(args.config)
    if args.config:
        os.environ["LYRIC_MPVMERGER_CONFIG"] = str(Path(args.config).resolve())
    if args.home:
        os.environ["LYRIC_MPVMERGER_HOME"] = str(Path(args.home).resolve())
    if args.offline or os.environ.get("LYRIC_MPVMERGER_OFFLINE") == "1":
        settings["online"] = False
        os.environ["LYRIC_MPVMERGER_OFFLINE"] = "1"
    action = args.action or "play"
    if action == "play":
        return player(settings, getattr(args, "source", None), getattr(args, "series", ""), getattr(args, "episode", 0))
    if action == "install-mpv":
        return install_mpv(args.directory)
    store = Store()
    try:
        if action == "setup-model":
            return {"status": "verified", "model": install(store.folder)}
        if action == "daemon":
            run_daemon(settings, store.folder)
            return None
        if action == "warmup":
            if not settings.get("preload_model", True):
                return {"status": "disabled"}
            if not find_onnx_model(store.folder, settings):
                return {"status": "no_onnx_model"}
            return warmup_daemon(settings, store.folder)
        if action == "daemon-status":
            return daemon_status(store.folder) or {"status": "stopped"}
        if action == "daemon-stop":
            return stop_daemon(store.folder)
        if action == "doctor":
            result = {}
            for name in ("mpv", "ffmpeg", "ffprobe"):
                try:
                    result[name] = executable(name, settings)
                except Problem as exc:
                    result[name] = str(exc)
            from lyric_mpvmerger.model_files import REVISION
            model_home = Path(os.environ.get("LYRIC_MPVMERGER_MODEL_HOME") or store.folder / "models")
            onnx_hit = find_onnx_model(store.folder, settings)
            result.update(
                data=str(store.folder),
                furigana_engine="fugashi+unidic-lite" if has_mecab() else "pykakasi",
                onnx_providers=available_providers(),
                onnx_model=str(onnx_hit[0]) if onnx_hit else None,
                daemon=daemon_status(store.folder) or {"status": "stopped"},
                singing_model=bool(onnx_hit) or (model_home / REVISION / "model.safetensors").is_file(),
            )
            interpreter = worker_python(settings, store.folder)
            result["legacy_python"] = interpreter
            if interpreter:
                probe = "import importlib.util as u,json; print(json.dumps({n:u.find_spec(n) is not None for n in ('torch','transformers','whisper')}))"
                try:
                    p = subprocess.run([interpreter, "-c", probe], capture_output=True, timeout=6, creationflags=hidden())
                    if p.returncode == 0:
                        result["legacy_packages"] = json.loads(p.stdout)
                except (ValueError, OSError, subprocess.TimeoutExpired):
                    result["legacy_packages"] = "Python package check unavailable"
            return result
        if action == "search":
            notes = []
            result = list(candidates(Network(store, settings["online"]), args.title, args.artist, settings["providers"], notes))
            return dict(candidates=result, notes=notes)
        if action == "learn":
            return learn(store, settings, args.source, args.ass, args.slot, args.start, args.end, args.title,
                         args.series, None if args.lyrics_only else set(args.style) if args.style else "merger")
        if action == "open-report":
            path = Path(args.path).resolve()
            if path.parent != store.folder / "reports" or path.suffix != ".json" or not path.is_file():
                raise Problem("Choose a generated Lyric-MPVmerger report.")
            view_path = write_review(path, json.loads(path.read_text(encoding="utf-8")))
            if os.name == "nt":
                os.startfile(str(view_path))
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(view_path)])
            return
        if action == "serve":
            return serve(settings, store.folder, args.port, os.environ.get("LYRIC_MPVMERGER_TOKEN"))
        if action == "resolve":
            if args.request:
                with args.request.open("rb") as packet:
                    raw = packet.read(131073)
            else:
                raw = args.request_json.encode("utf-8") if args.request_json else sys.stdin.buffer.read(131073)
            if len(raw) > 131072:
                raise Problem("The player request is too large.")
            hint = json.loads(raw)
        else:
            hint = dict(path=args.source, series=args.series, episode=args.episode, mal_id=args.mal_id, slot=args.slot)
            if args.lyrics:
                if not args.slot:
                    raise Problem("Choose --slot OP or --slot ED for your lyric file.")
                source_text = args.lyrics.read_text(encoding="utf-8-sig")
                lines = lrc_lines(source_text) if args.lyrics.suffix.lower() == ".lrc" else [{"text": s} for s in source_text.splitlines() if s.strip()]
                if not 1 <= len(lines) <= 600:
                    raise Problem("Supply between 1 and 600 nonempty source lines.")
                hint["lyrics"] = {"title": args.lyrics.stem, "source": "Supplied text · " + args.lyrics.name, "lines": lines}
            if args.start is not None or args.end is not None:
                if not args.lyrics or args.start is None or args.end is None:
                    raise Problem("Use --lyrics, --start and --end together for a manual recording window.")
                hint["window"] = (args.start, args.end)
        if not isinstance(hint, dict) or not isinstance(hint.get("path"), str):
            raise Problem("An episode path or HTTP URL is required.")
        result = Resolver(store, settings, hint).run()
        if action == "generate" and args.out_dir:
            show = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", result["series"]).strip(". ")[:75] or "Episode"
            prefix = f"{show} - {result['episode']:02}" if result["episode"] else show
            exports = []
            for track in result["tracks"]:
                original = Path(track["path"])
                name = f"{prefix} {track['slot'].replace('/', '-')}.{original.stem[:8]}.ass"
                target = args.out_dir / name
                atomic_write(target, original.read_bytes())
                exports.append(str(target.resolve()))
            original = Path(result["report"])
            target = args.out_dir / f"{prefix} review.{original.stem[:8]}.json"
            atomic_write(target, original.read_bytes())
            exports.extend([str(target.resolve()), str(write_review(target, json.loads(original.read_text(encoding="utf-8"))).resolve())])
            result["exported"] = exports
        return result
    finally:
        store.db.close()


if __name__ == "__main__":
    try:
        if os.name == "nt" and getattr(sys, "frozen", False) and (len(sys.argv) == 1 or sys.argv[1] == "play" or Path(sys.argv[1]).is_file()):
            import ctypes
            ids = (ctypes.c_ulong * 2)()
            if ctypes.windll.kernel32.GetConsoleProcessList(ids, 2) == 1:
                console = ctypes.windll.kernel32.GetConsoleWindow
                console.restype = ctypes.c_void_p
                ctypes.windll.user32.ShowWindow(ctypes.c_void_p(console()), 0)
        result = main()
        if result is not None:
            output(result)
    except (ValueError, OSError, KeyError, TypeError) as error:
        output({"status": "error", "message": str(error)})
        if os.name == "nt" and (len(sys.argv) == 1 or sys.argv[1] == "play"):
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(error), "Lyric-MPVmerger", 0x10)
        sys.exit(1)
