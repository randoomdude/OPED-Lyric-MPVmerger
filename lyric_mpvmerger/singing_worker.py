"""Compute acoustic evidence with the Japanese karaoke CTC model, entirely on this PC."""

import os
import sys


def main():
    import numpy as np
    import torch
    from transformers import Wav2Vec2ForCTC

    torch.set_num_threads(min(5, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2ForCTC.from_pretrained(sys.argv[1], local_files_only=True).to(device).eval()
    samples = np.frombuffer(sys.stdin.buffer.read(), dtype="<i2").astype("f") / 32768
    stride = 320
    frames = (len(samples) - 400) // stride + 1
    parts = []
    with torch.inference_mode():
        for first in range(0, frames, 600):
            last = min(frames, first + 600)
            lo, hi = max(0, first - 90), min(frames, last + 90)
            clip = samples[lo * stride:(hi - 1) * stride + 400]
            clip = (clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)
            scores = model(torch.from_numpy(clip)[None].to(device)).logits[0].log_softmax(-1)
            parts.append(scores[first - lo:last - lo].cpu().numpy().astype("<f2"))
    sys.stdout.buffer.write(np.concatenate(parts).tobytes())


if __name__ == "__main__":
    main()
