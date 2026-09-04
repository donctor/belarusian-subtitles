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

# Podcast → Readable Transcripts Pipeline

A second, related pipeline for a different job: turning **29 podcast
episodes** (45-90 min, 1-3 speakers, mostly Russian or Belarusian with one
Ukrainian+Belarusian mixed episode and one all-English episode) into clean,
speaker-labelled **Markdown transcripts** for the production team to
proofread. No subtitles, no time cues — just publishable prose, saved with
enough structure (YAML front matter) that Claude can read a finished
transcript afterward and draft titles / pull social-media highlights without
re-parsing it.

It shares the Belarusian alphabet-normalisation + corrections dictionary
(`be_corrections.json`) with the lecture pipeline above — fixing a word once
benefits both — and reuses `diarize_transcribe.py`'s audio loading and
pyannote diarization. What's different: no prepared-script reconciliation
(podcasts are conversational, there's nothing to reconcile against),
multi-speaker by default with a per-speaker language map, and paragraph
output instead of timed cues.

## Files

| File | Role |
|------|------|
| `podcast_transcribe.py` | Per-episode pipeline: diarize → transcribe per speaker turn → paragraph breaks on pauses → Belarusian post-correction → Markdown transcript (+ Hunspell QA file if the episode has Belarusian speech). |
| `run_podcasts.py` | Batch runner: processes every episode listed in `episodes.json`. |
| `episodes.example.json` | Template for `episodes.json` (copy it and fill in your 29 real episodes — the real file is gitignored since it lists private filenames). |

## Setup (once per computer)

```bash
pip install -r requirements.txt
```

installs `numpy`, `torch`, `torchaudio`, `faster-whisper`, `pyannote.audio`.
You also need, separately (not installed by pip):
- **ffmpeg** — Mac: `brew install ffmpeg`; Windows: `winget install ffmpeg` (or
  download from ffmpeg.org and add it to PATH); Linux: your package manager.
- **A free Hugging Face token**, for speaker diarization — see steps 1-5 in
  `diarize_transcribe.py`'s module docstring. Once you have it:
  - Mac/Linux (Terminal): `export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx`
  - Windows (PowerShell): `$env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxx"`
  - Not needed at all for a single-speaker episode (`--max-speakers 1`), or
    any episode run with `--no-diarize` (multiple speakers, same language,
    don't need telling apart): diarization is skipped entirely and the whole
    file is transcribed directly with Whisper's own silence detection instead
    — faster, and no pyannote/HF dependency for that episode. `run_podcasts.py`
    does this automatically for every episode not marked `"mixed": true` in
    `episodes.json` — diarization only runs for episodes where different
    speakers genuinely speak different languages and need routing separately.
    A `--no-diarize` transcript has no per-speaker breakdown (its Markdown
    body is just flowing text, no `### speaker` headings) — use it when you
    only need readable text, not who-said-what.

  This only lasts for that one terminal window — you'll need to set it again
  next time you open a new terminal to run the pipeline, unless you add it to
  your shell profile / Windows environment variables permanently.
- **hunspell** + a `be_BY` dictionary — only needed for the Belarusian QA
  spell-check pass (`*_be_qa_flags.txt`); everything else works without it.

## How to run

```bash
# 0. Extract 16 kHz mono audio (same as the lecture pipeline)
ffmpeg -i ep01.mp4 -ac 1 -ar 16000 -vn podcasts/ep01/audio.wav

# 1. Single-language episode (the common case — most of the 29):
python3 podcast_transcribe.py podcasts/ep01/audio.wav --transcribe \
    --slug ep01 --title "Episode 1" --language ru \
    --episode-dir podcasts/ep01
#    -> podcasts/ep01/ep01_transcript.md
#       (+ ep01_be_qa_flags.txt if --language be)

# 2. Mixed-language episode (e.g. the Ukrainian+Belarusian one): identify
#    speakers first, edit the language map, then transcribe.
python3 podcast_transcribe.py podcasts/ep03/audio.wav --identify \
    --episode-dir podcasts/ep03
#    -> edit podcasts/ep03/speaker_languages.json, e.g.:
#       { "SPEAKER_00": {"language": "uk", "name": "..."},
#         "SPEAKER_01": {"language": "be", "name": "..."} }
python3 podcast_transcribe.py podcasts/ep03/audio.wav --transcribe \
    --slug ep03 --title "Episode 3" --episode-dir podcasts/ep03

# 3. Or process all 29 in one go:
cp episodes.example.json episodes.json   # then fill in your real episodes
python3 run_podcasts.py
```

`--language` sets the default for any speaker not listed in
`speaker_languages.json` (Whisper codes: `ru`, `be`, `uk`, `en`). Diarization
is capped at 3 speakers by default (`--max-speakers`, matches this batch —
raise or pass `0` to let pyannote infer freely).

## Transcript format

```markdown
---
slug: "ep01"
title: "Episode 1"
audio_file: "audio.wav"
duration_min: 58.3
languages: ["ru"]
speakers:
  - id: SPEAKER_00
    name: "SPEAKER_00"
    language: "ru"
    speaking_time_min: 31.2
  - id: SPEAKER_01
    name: "SPEAKER_01"
    language: "ru"
    speaking_time_min: 27.1
transcribed_with: "faster-whisper large-v3"
diarization: pyannote/speaker-diarization-3.1
generated_at: "2026-09-02T12:00:00Z"
status: draft
---

# Episode 1

### SPEAKER_00 (Russian)

Первый абзац этой реплики...

Второй абзац той же реплики (после паузы).

### SPEAKER_01 (Russian)

...
```

Fill in real speaker names either by hand-editing the `.md` afterward, or by
setting `"name"` in `speaker_languages.json` before running `--transcribe` so
names appear in the headings from the start. `status: draft` in the front
matter is meant to be flipped to `reviewed`/`published` by the production
team once a transcript has been proofread — Claude can then be pointed at
the reviewed file to draft a title or pull highlights, reading the front
matter for context (speakers, language, duration) and the body for content.

---

*Built with [Claude Code](https://claude.com/claude-code).*
