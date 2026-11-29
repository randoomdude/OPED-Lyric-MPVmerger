"""Native ONNX Runtime (DirectML GPU + CPU fallback) inference for the Wav2Vec2 karaoke CTC model."""

from __future__ import annotations

import gc
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from .model_files import REVISION
from .state import ROOT, Problem


def model_search_dirs(store_folder: Path | str | None = None) -> list[Path]:
    """Return candidate model directories in portable-first priority order."""
    dirs: list[Path] = []
    env_home = os.environ.get("LYRIC_MPVMERGER_MODEL_HOME")
    if env_home:
        dirs.append(Path(env_home) / REVISION)
    # Portable relative path next to Lyric-MPVmerger.exe / repo root
    dirs.append(ROOT / "models" / REVISION)
    if store_folder is not None:
        dirs.append(Path(store_folder) / "models" / REVISION)
    seen: set[str] = set()
    unique: list[Path] = []
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def wants_gpu(settings: dict) -> bool:
    device = str(settings.get("inference_device", "auto")).lower()
    if device == "cpu":
        return False
    provs = available_providers()
    return "DmlExecutionProvider" in provs or "CUDAExecutionProvider" in provs


def find_onnx_model(store_folder: Path | str | None, settings: dict) -> tuple[Path, Path] | None:
    """Locate (onnx_model_path, vocab_json_path) according to device & precision preference."""
    precision = str(settings.get("inference_precision", "auto")).lower()
    use_gpu = wants_gpu(settings)

    if precision == "fp16":
        names = ("model_fp16.onnx", "model_fp32.onnx", "model.onnx", "model_int8.onnx")
    elif precision == "fp32":
        names = ("model_fp32.onnx", "model.onnx", "model_fp16.onnx", "model_int8.onnx")
    elif precision == "int8":
        names = ("model_int8.onnx", "model_fp32.onnx", "model.onnx", "model_fp16.onnx")
    elif use_gpu:
        # On GPU (DirectML / CUDA), FP16 uses half the VRAM & loads 1.6x faster with identical alignment count.
        names = ("model_fp16.onnx", "model_fp32.onnx", "model.onnx", "model_int8.onnx")
    else:
        # On CPU, prefer INT8 if available, else FP32.
        names = ("model_int8.onnx", "model_fp32.onnx", "model.onnx", "model_fp16.onnx")

    dirs = model_search_dirs(store_folder)
    for name in names:
        for directory in dirs:
            vocab = directory / "vocab.json"
            candidate = directory / name
            if vocab.is_file() and candidate.is_file() and candidate.stat().st_size > 1_000_000:
                return candidate, vocab
    return None


def find_vocab(store_folder: Path | str | None) -> Path | None:
    for directory in model_search_dirs(store_folder):
        vocab = directory / "vocab.json"
        if vocab.is_file():
            return vocab
    return None


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    m = x.max(axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class OnnxSingingEngine:
    """Thread-safe resident ONNX Runtime Wav2Vec2 inference engine with GPU + CPU fallback."""

    def __init__(self, model_path: Path, settings: dict):
        self.model_path = Path(model_path)
        self.settings = dict(settings)
        self._lock = threading.Lock()
        self._session = None
        self._input_name = "input_values"
        self._output_name = "logits"
        self.provider = "unloaded"
        self.load_seconds = 0.0
        self.requests = 0

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def _create_session(self, providers: list[str]):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if providers[0] == "DmlExecutionProvider":
            # DirectML requires sequential execution & disabled memory pattern for dynamic sequence lengths.
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.enable_mem_pattern = False
        else:
            so.intra_op_num_threads = min(6, os.cpu_count() or 1)
        return ort.InferenceSession(str(self.model_path), sess_options=so, providers=providers)

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            if not self.model_path.is_file():
                raise Problem(f"ONNX singing model not found at {self.model_path}.")
            t0 = time.perf_counter()
            device = str(self.settings.get("inference_device", "auto")).lower()
            provs = available_providers()
            attempts: list[list[str]] = []
            if device != "cpu":
                if "DmlExecutionProvider" in provs:
                    attempts.append(["DmlExecutionProvider", "CPUExecutionProvider"])
                if "CUDAExecutionProvider" in provs:
                    attempts.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
            attempts.append(["CPUExecutionProvider"])

            last_exc = None
            for provider_list in attempts:
                try:
                    sess = self._create_session(provider_list)
                    self._session = sess
                    self._input_name = sess.get_inputs()[0].name
                    self._output_name = sess.get_outputs()[0].name
                    active = sess.get_providers()
                    self.provider = active[0] if active else provider_list[0]
                    self.load_seconds = round(time.perf_counter() - t0, 3)
                    return
                except Exception as exc:
                    last_exc = exc
                    if device == "gpu" and provider_list[0] != "CPUExecutionProvider":
                        continue
            raise Problem(f"Could not initialize ONNX Runtime session: {last_exc}")

    def unload(self) -> None:
        with self._lock:
            if self._session is not None:
                self._session = None
                self.provider = "unloaded"
                gc.collect()

    def infer(self, pcm_bytes: bytes) -> bytes:
        """Compute <f2 (N, 32) log-softmax acoustic matrix from 16 kHz mono s16le PCM bytes."""
        if not pcm_bytes or len(pcm_bytes) < 800:
            raise Problem("Audio clip is too short for singing alignment.")
        self.ensure_loaded()
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        stride = 320
        frames = (len(samples) - 400) // stride + 1
        if frames <= 0:
            raise Problem("Audio clip has no valid acoustic frames.")
        with self._lock:
            if self._session is None:
                self.ensure_loaded()
            sess = self._session
            parts = []
            for first in range(0, frames, 600):
                last = min(frames, first + 600)
                lo, hi = max(0, first - 90), min(frames, last + 90)
                clip = samples[lo * stride:(hi - 1) * stride + 400]
                clip = (clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)
                logits = sess.run([self._output_name], {self._input_name: clip[None, :].astype(np.float32)})[0][0]
                scores = _log_softmax(logits)
                parts.append(scores[first - lo:last - lo].astype("<f2"))
            self.requests += 1
        return np.concatenate(parts).tobytes()
