"""External optional worker. The frozen player starts this in the user's Whisper environment."""

import json
import os
import sys
from pathlib import Path


def main():
    import numpy as np
    import torch
    import whisper

    weights = Path(sys.argv[1])
    if not weights.is_file():
        raise ValueError("Cached Whisper weights are required.")
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(str(weights), device=device)
    audio = np.frombuffer(sys.stdin.buffer.read(), dtype="<i2").astype("f") / 32768
    result = model.transcribe(audio, language="ja", task="transcribe", word_timestamps=True,
                              condition_on_previous_text=False, temperature=0, fp16=device == "cuda",
                              verbose=None)
    tokens = []
    for segment in result["segments"]:
        if segment.get("no_speech_prob", 0) > .65 or segment.get("avg_logprob", 0) < -1.3:
            continue
        for word in segment.get("words") or []:
            if word.get("probability", 1) >= .25 and word["end"] > word["start"]:
                tokens.append({"text": word["word"], "start": word["start"], "end": word["end"]})
    sys.stdout.buffer.write(json.dumps(tokens, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    main()
