# Belarusian Lecture → Subtitles Pipeline

Turn a single-speaker **Belarusian** lecture video into a clean plain-text
transcript plus **Belarusian and Russian** subtitle files (`.srt`), properly
line-broken and timed.

Whisper's Belarusian is only so-so (it's a low-resource language) and its raw
subtitle cues come out as walls of text. This pipeline fixes both by:

1. **Transcribing** with `faster-whisper` (large-v3), forced to Belarusian, with
   word-level timestamps.
2. **Reconciling** the transcript against the speaker's *prepared script* — where
   the speaker read the script, the correct spelling from the script is snapped
   in; ad-libs are kept as spoken.
3. **Normalising the Belarusian alphabet** (removing Russian/Ukrainian letters
   `и щ ъ ї є ґ`) and applying a growing **corrections dictionary**.
4. **Re-segmenting** into standard subtitle cues (≤42 chars/line, ≤2 lines,
   ~17–20 characters/second reading speed, breaks at pauses/punctuation).
5. **Translating** the cues to Russian (close language pair) with timings kept 1:1.

> **Note:** filenames are currently hard-coded to one lecture (`video227` /
> `audio227.wav` / `initial_prompt227.txt`). To run it on a new video, change the
> constants at the top of each script (`AUDIO`, `SCRIPT`, `RAW`, etc.).

---

## Requirements

- **Python 3.9+** with: `faster-whisper`, `torch`, `torchaudio`, `numpy`
  ```bash
  pip3 install faster-whisper torch torchaudio numpy
  ```
- **ffmpeg** — to extract audio from the video (`brew install ffmpeg`).
- **Hunspell + a Belarusian dictionary** — for the spell-check QA pass:
  ```bash
  brew install hunspell
  # then install a be_BY dictionary so `hunspell -d be_BY` works
  ```
- *(Legacy `diarize_transcribe.py` only)* `pyannote.audio` and a free Hugging
  Face token (`HF_TOKEN`) for speaker diarization.

You bring your own **video** and **prepared script** — those are never committed
(see `.gitignore`).

---

## How to run (per lecture)

```bash
# 0. Extract 16 kHz mono audio from the video
ffmpeg -i video227.mp4 -ac 1 -ar 16000 -vn audio227.wav

# 1. Transcribe -> whisper_raw227.json (slow: ~real-time-ish on CPU)
python3 transcribe227.py

# 1b. (Only if Whisper falls into a repetition loop and drops a stretch of
#      speech) re-transcribe just that window and splice it back in:
python3 retranscribe_window.py     # edit W_START / W_END for the bad span
python3 splice_window.py

# 2. Build the Belarusian transcript + SRT + spell-check QA file
python3 build_be.py
#    -> transcript_be.txt, video227_be.srt, belarusian_qa_flags227.txt, cues_be227.json

# 3. Copyedit loop: fix words in belarusian_qa_flags227.txt, re-extract them into
#    be_corrections.json, re-run build_be.py. The flag count shrinks each round.

# 4. Translate cues to Russian -> ru_texts227.json (done with an LLM; DeepL does
#    NOT support Belarusian as a source language).

# 5. Build the Russian SRT (reuses the Belarusian cue timings 1:1)
python3 build_ru.py
#    -> video227_ru.srt, transcript_ru.txt
```

---

## What's in this repo

| File | Role |
|------|------|
| `transcribe227.py` | Whisper transcription (be, VAD, word timestamps, name-prompt from the script). |
| `retranscribe_window.py` | Re-transcribe one time window with anti-repetition settings (fixes Whisper loops). |
| `splice_window.py` | Splice a re-transcribed window back into the raw Whisper output. |
| `build_be.py` | Script reconciliation → corrections → subtitle segmentation → Belarusian outputs. |
| `be_postcorrect.py` | Belarusian alphabet normalisation + corrections-dictionary logic (imported by `build_be.py`). |
| `build_ru.py` | Builds the Russian SRT/transcript from the cues + the Russian translations. |
| `be_corrections.json` | The **corrections dictionary**: `words` (garbled→correct, applied globally), `phrases` (multi-word fixes), `keep` (correct words Hunspell wrongly flags). Grows as you copyedit; reusable across videos. |
| `diarize_transcribe.py` | **Legacy**: the earlier multi-speaker variant (pyannote diarization + per-speaker language). Not needed for single-speaker jobs. |

### Not committed (see `.gitignore`)
Videos/audio (`*.mp4`, `*.wav`), the prepared script (`initial_prompt*.txt`), all
generated transcripts/subtitles (`*.srt`, `transcript_*.txt`), Whisper caches
(`whisper_*.json`, `cues_*.json`), QA/working files, logs and backups.

---

## How the corrections dictionary works

`be_corrections.json` is the key to low-effort copyediting. When you fix a
misspelled word once, it's added here and then applied to **every** occurrence in
this and future videos. `be_postcorrect.py`:

- normalises non-Belarusian letters first (`и`→`і`/`ы` decided by the dictionary,
  `щ`→`шч`, `ъ`→`'`, `ї`→`і`, `є`→`е`, `ґ`→`г`), then
- applies the dictionary, resolving chains (a partial fix whose output is itself
  fixable), and
- flags only genuinely-unknown words via `hunspell -l` for your review.

---

*Built with [Claude Code](https://claude.com/claude-code).*
