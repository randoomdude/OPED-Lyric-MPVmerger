"""Install the pinned Japanese singing model into the local data directory."""

import hashlib
import os
import tempfile
from pathlib import Path

import requests

from .state import Problem, atomic_write


REPO = "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
REVISION = "2ab2b5f46539ee284703c281f286b01d2410ee12"
WEIGHTS_SHA256 = "4d1d6fbb543534ab32bcceac5f5a42052c7fde3d16a83cbbce858473d5735042"
WEIGHTS_SIZE = 1261938632


def install(folder):
    target = Path(folder) / "models" / REVISION
    target.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
    for name in ("config.json", "vocab.json", "README.md"):
        response = requests.get(url + name, timeout=25)
        response.raise_for_status()
        atomic_write(target / name, response.content)
    weights = target / "model.safetensors"
    if weights.exists() and weights.stat().st_size == WEIGHTS_SIZE:
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == WEIGHTS_SHA256:
                return str(target)
    with tempfile.NamedTemporaryFile(dir=target, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        check = hashlib.sha256()
        with requests.get(url + weights.name, stream=True, timeout=(15, 90)) as r, partial.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(1024 * 1024):
                check.update(chunk)
                f.write(chunk)
        if check.hexdigest() != WEIGHTS_SHA256 or partial.stat().st_size != WEIGHTS_SIZE:
            raise Problem("The singing model failed its checksum. Run setup-model again.")
        os.replace(partial, weights)
    finally:
        partial.unlink(missing_ok=True)
    return str(target)
