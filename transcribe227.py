#!/usr/bin/env python3
"""
Single-speaker Belarusian transcription for video227.

Changes vs. the old diarize_transcribe.py pipeline:
  * No pyannote diarization. One speaker => speaker labels are pointless, and
    faster-whisper's built-in Silero VAD gives clean speech boundaries without
    the HF-token dependency or the extra model download.
  * language forced to "be" throughout (no per-speaker mapping).
  * word_timestamps=True: we need per-word timing so a later pass can rebuild
    subtitle cues to proper line-length / reading-speed conventions instead of
    dumping one Whisper chunk per cue.
  * initial_prompt is seeded with the proper names pulled straight from the
    speaker's prepared script (initial_prompt227.txt), so Whisper is biased
    toward the correct spelling of names/terms it would otherwise mangle.

Output: whisper_raw227.json  (segments + per-word timestamps). This is the
expensive artifact; downstream reconciliation / subtitle / hunspell passes all
read it so Whisper only ever runs once.
"""
import json
import re
import sys
import time
from pathlib import Path

AUDIO = "audio227.wav"
SCRIPT = "initial_prompt227.txt"
RAW_OUT = "whisper_raw227.json"
MODEL = "large-v3"
COMPUTE = "int8"


def build_name_prompt(script_text, max_chars=850):
    """Pull distinctive proper nouns / terms from the prepared script to use as
    a spelling prior. We take multi-word Capitalized Cyrillic sequences plus any
    Latin-script tokens (foreign names/titles/URLs), dedupe preserving order,
    and cap the length so it stays within Whisper's usable prompt window."""
    names = []
    seen = set()

    def add(tok):
        tok = tok.strip(" ,.;:—–-\"'“”«»()")
        if len(tok) < 3:
            return
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            names.append(tok)

    # Multi-word Capitalized Cyrillic runs (personal names, org names).
    for m in re.finditer(r"[А-ЯЁЎІ][а-яёўіА-ЯЁЎІ'’]+(?:\s+[А-ЯЁЎІ][а-яёўіА-ЯЁЎІ'’]+)+", script_text):
        add(m.group(0))
    # Latin-script tokens/phrases (foreign titles, acronyms, URLs).
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9'’.:/\-]{2,}(?:\s+[A-Za-z0-9'’.:/\-]+)*", script_text):
        add(m.group(0))

    out = []
    total = 0
    for n in names:
        if total + len(n) + 2 > max_chars:
            break
        out.append(n)
        total += len(n) + 2
    return ", ".join(out)


def main():
    from faster_whisper import WhisperModel

    script_text = Path(SCRIPT).read_text(encoding="utf-8")
    prompt = build_name_prompt(script_text)
    print(f"Name/term prompt ({len(prompt)} chars):\n{prompt}\n", flush=True)

    print(f"Loading faster-whisper '{MODEL}' (cpu/{COMPUTE})...", flush=True)
    model = WhisperModel(MODEL, device="cpu", compute_type=COMPUTE)

    print("Transcribing (be, VAD on, word timestamps)...", flush=True)
    t0 = time.time()
    segments, info = model.transcribe(
        AUDIO,
        language="be",
        task="transcribe",
        beam_size=5,
        initial_prompt=prompt,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=True,
    )

    out_segments = []
    for seg in segments:  # generator -> triggers actual work
        words = [
            {"start": w.start, "end": w.end, "word": w.word}
            for w in (seg.words or [])
        ]
        out_segments.append({
            "id": seg.id,
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
            "words": words,
        })
        # progress ping every ~20 segments
        if seg.id % 20 == 0:
            print(f"  seg {seg.id} @ {seg.end:7.1f}s  {seg.text.strip()[:70]}", flush=True)

    payload = {
        "audio": AUDIO,
        "model": MODEL,
        "language": info.language,
        "duration": info.duration,
        "prompt": prompt,
        "segments": out_segments,
    }
    Path(RAW_OUT).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    n_words = sum(len(s["words"]) for s in out_segments)
    print(f"\nDone in {time.time()-t0:.0f}s. {len(out_segments)} segments, {n_words} words -> {RAW_OUT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
