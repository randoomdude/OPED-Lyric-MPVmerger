"""Locate a TV recording using independent spectral matches across the song."""

import numpy as np

from .media import extract
from .state import Problem


RATE = 8000
HOP = 400
FRAME = 1024
STEP = HOP / RATE
BANDS = 24
EDGES = np.round(np.geomspace(8, 500, BANDS + 1)).astype(int)
WINDOW = np.hanning(FRAME).astype("f")


def signature(pcm):
    samples = np.frombuffer(pcm, dtype="<i2")
    if len(samples) < FRAME:
        return np.empty((0, BANDS), dtype="f")
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
    bands = np.empty((len(frames), BANDS), dtype="f")
    for start in range(0, len(frames), 384):
        block = frames[start:start + 384] * WINDOW
        power = np.abs(np.fft.rfft(block)) ** 2
        energy = np.add.reduceat(power[:, :EDGES[-1]], EDGES[:-1], axis=1) / np.diff(EDGES)
        bands[start:start + len(block)] = np.log1p(energy / 25000.0)
    # Local spectral contrast suppresses level and broad EQ changes between encodes.
    padded = np.pad(bands, ((0, 0), (2, 2)), mode="edge")
    contrast = bands - (padded[:, :-4] + padded[:, 4:]) / 2
    contrast /= np.maximum(np.linalg.norm(contrast, axis=1, keepdims=True), 1.0)
    return np.ascontiguousarray(contrast, dtype="f")


def encode(sig):
    return np.round(sig * 120).astype("i1").tobytes()


def decode(blob):
    return np.frombuffer(blob, dtype="i1").reshape(-1, BANDS).astype("f") / 120


def locate(ref, target):
    n = len(ref)
    if n < 7 / STEP or len(target) < n or float(ref.std(axis=0).mean()) < .045:
        return None
    # Four separated sections must agree on one offset. Reject repeated/ambiguous placements.
    anchors = np.linspace(.08 * n, .92 * n, 52).astype(int)
    count = len(target) - n + 1
    scores = np.zeros(count, dtype="f")
    for pos in anchors:
        scores += np.einsum("ij,j->i", target[pos:pos + count], ref[pos])
    scores /= len(anchors)
    best = int(np.argmax(scores))
    other = scores.copy()
    radius = round(1.25 / STEP)
    other[max(0, best - radius):best + radius + 1] = -1
    rival = float(np.max(other))
    compared = np.einsum("ij,ij->i", ref, target[best:best + n])
    parts = [float(block.mean()) for block in np.array_split(compared[int(n * .06):int(n * .94)], 4)]
    score = sum(parts) / len(parts)
    if score < .66 or min(parts) < .49 or float(scores[best]) - rival < .105:
        return None
    return best * STEP, round(score, 4)


def find_across(ref, sections):
    matches = []
    for offset, sig in sections:
        match = locate(ref, sig)
        if match:
            matches.append((offset + match[0], match[1]))
    if len(matches) > 1:
        return None
    return matches[0] if matches else None


def sample(media, settings, start, duration):
    pcm = extract(media, settings, start, duration, RATE)
    if len(pcm) < RATE * 2 * 7:
        raise Problem("Less than seven seconds of reference audio could be read.")
    sig = signature(pcm)
    return sig, len(pcm) / (RATE * 2)
