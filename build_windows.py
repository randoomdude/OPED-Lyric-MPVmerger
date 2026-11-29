"""Build the Windows folder, including the editable source and upstream notices."""

import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def notices(destination):
    destination.mkdir(exist_ok=True)
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", destination / "Python.txt")
    packages = "numpy rapidfuzz pykakasi fugashi unidic-lite jaconv deprecated wrapt requests urllib3 certifi charset-normalizer idna pyinstaller onnxruntime-directml".split()
    for package in packages:
        try:
            dist = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        sub = destination / (package + "-" + dist.version)
        names = {"license", "licenses", "licence", "copying", "notice"}
        for f in dist.files or []:
            if f.name.split(".")[0].lower() not in names or ".dist-info" not in str(f):
                continue
            file = sub.joinpath(*f.parts[1:])
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(f), file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Build this distribution on Windows.")
    dest = args.dist_dir.resolve() / "Lyric-MPVmerger"
    if dest == ROOT:
        parser.error("Choose an output directory separate from the app source.")
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="lyric-mpvmerger-build-") as tmp:
        scratch = Path(tmp)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--console", "--name", "Lyric-MPVmerger",
                        "--collect-all", "pykakasi", "--collect-all", "fugashi", "--collect-all", "unidic_lite",
                        "--collect-all", "rapidfuzz", "--collect-all", "onnxruntime",
                        "--exclude-module", "tkinter", "--exclude-module", "torch", "--exclude-module", "transformers",
                        "--distpath", str(scratch / "dist"), "--workpath", str(scratch / "work"),
                        "--specpath", str(scratch / "spec"), str(ROOT / "run.py")], check=True)
        bundle = scratch / "dist/Lyric-MPVmerger"
        for folder in ("mpv", "lyric_mpvmerger", "windows", "tests"):
            shutil.copytree(ROOT / folder, bundle / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("run.py", "build_windows.py", "requirements.txt", "README.md", "config.json"):
            shutil.copy2(ROOT / name, bundle / name)
        notices(bundle / "licenses")
        shutil.copytree(bundle, dest, dirs_exist_ok=True)
    print(dest)


if __name__ == "__main__":
    main()
