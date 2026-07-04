#!/usr/bin/env python3
"""
Re-transcribe the 1145-1435s window, where the first full-file pass fell into a
repetition loop ("Маніфест Хараўэй гэта таксама і феміністычны маніфест" x10)
and lost ~4.7 min of real speech.

Anti-loop settings vs. the main run:
  * condition_on_previous_text=False  -- the loop is fed by conditioning each
    window on the (already looping) previous text; cutting that breaks it.
  * no_repeat_ngram_size=3            -- hard-forbids repeating any 3-gram.
  * temperature fallback list         -- lets Whisper escape a degenerate beam.
Word timestamps are offset back to absolute file time and saved so the splice
step can drop the looped segments and insert these.
"""
import json
import time
from pathlib import Path

import numpy as np

AUDIO = "audio227.wav"
SCRIPT = "initial_prompt227.txt"
OUT = "whisper_window227.json"
W_START, W_END = 1143.0, 1436.0
MODEL, COMPUTE = "large-v3", "int8"


def main():
    import torchaudio
    from faster_whisper import WhisperModel
    import transcribe227 as t   # reuse the name-prompt builder

    prompt = t.build_name_prompt(Path(SCRIPT).read_text(encoding="utf-8"))

    wav, sr = torchaudio.load(AUDIO)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000); sr = 16000
    clip = wav.squeeze(0).numpy().astype(np.float32)[int(W_START * sr):int(W_END * sr)]

    print(f"Loading {MODEL} and re-transcribing [{W_START},{W_END}]s ...", flush=True)
    model = WhisperModel(MODEL, device="cpu", compute_type=COMPUTE)
    t0 = time.time()
    segments, _ = model.transcribe(
        clip, language="be", task="transcribe", beam_size=5,
        initial_prompt=prompt, word_timestamps=True,
        vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
        no_repeat_ngram_size=3,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )

    out = []
    for seg in segments:
        words = [{"start": w.start + W_START, "end": w.end + W_START, "word": w.word}
                 for w in (seg.words or [])]
        out.append({"id": seg.id, "start": seg.start + W_START,
                    "end": seg.end + W_START, "text": seg.text, "words": words})
        print(f"  {seg.start + W_START:7.1f}s {seg.text.strip()[:75]}", flush=True)

    Path(OUT).write_text(json.dumps({"w_start": W_START, "w_end": W_END, "segments": out},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.0f}s. {len(out)} segments -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
