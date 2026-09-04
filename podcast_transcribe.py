#!/usr/bin/env python3
"""
Podcast -> readable transcript pipeline (no subtitles, no time cues).

For 1-3 speaker podcast episodes (45-90 min), mostly Russian or Belarusian,
occasionally Ukrainian or English, sometimes mixed per speaker. Produces a
clean, speaker-labelled Markdown transcript for the production team to
proofread, with YAML front matter so Claude can later read it back and draft
titles / find social-media highlights without re-parsing prose.

How this differs from the lecture pipeline (transcribe227.py / build_be.py):
  * No prepared script to reconcile against -- podcasts are conversational,
    so there is no script-reconciliation pass. Text quality comes straight
    from faster-whisper, plus (for Belarusian only) the SAME alphabet
    normalisation + corrections dictionary (be_corrections.json) the lecture
    pipeline uses -- both projects grow that one dictionary together.
  * Multi-speaker by default (pyannote diarization, reused from
    diarize_transcribe.py), with a per-speaker language map so a Ukrainian
    speaker and a Belarusian speaker in the same episode each get
    transcribed in their own language.
  * Output is flowing paragraphs under a speaker heading, not timed cues --
    there's nothing here for building an .srt.

SETUP: see diarize_transcribe.py's module docstring (same faster-whisper /
pyannote / HF_TOKEN requirements).

USAGE
    # 0. One-off, only needed for a MIXED-language episode (to tell which
    #    SPEAKER_xx label is which real person / language):
    python3 podcast_transcribe.py podcasts/ep03/audio.wav --identify \\
        --episode-dir podcasts/ep03
    # -> edit podcasts/ep03/speaker_languages.json (see below)

    # 1. Single-language episode (the common case -- no --identify needed):
    python3 podcast_transcribe.py podcasts/ep01/audio.wav --transcribe \\
        --slug ep01 --title "Episode 1" --language ru \\
        --episode-dir podcasts/ep01

    # 2. Mixed-language episode, using the file edited in step 0:
    python3 podcast_transcribe.py podcasts/ep03/audio.wav --transcribe \\
        --slug ep03 --title "Episode 3" --episode-dir podcasts/ep03

speaker_languages.json format (per episode, optional):
    {
      "SPEAKER_00": {"language": "uk", "name": "Full Name"},
      "SPEAKER_01": {"language": "be", "name": "Full Name"}
    }
  A plain string value (e.g. "SPEAKER_00": "ru") also works -- it's treated
  as the language, with the speaker id used as the display name. Any speaker
  NOT listed here falls back to --language.

Outputs (written into --episode-dir, default = the audio file's directory):
    <slug>_transcript.md       the deliverable
    <slug>_be_qa_flags.txt     Hunspell spell-check flags, only if the
                                episode has any Belarusian speech (manual
                                copyedit aid, same spirit as the lecture
                                pipeline's QA file)
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import diarize_transcribe as dt
import be_postcorrect as pc

DEFAULT_MODEL = "large-v3"
DEFAULT_COMPUTE_TYPE = "int8"
PARAGRAPH_PAUSE_SECONDS = 1.6   # silence this long inside a turn -> new paragraph
LANGUAGE_NAMES = {"ru": "Russian", "be": "Belarusian", "uk": "Ukrainian", "en": "English"}


# ---------------------------------------------------------------------------
# speaker_languages.json (language + display name per speaker)
# ---------------------------------------------------------------------------

def load_speaker_map(path):
    """Returns {speaker_id: {"language": ..., "name": ...}}. Missing file ->
    empty map (every speaker then falls back to --language)."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for speaker, v in raw.items():
        if isinstance(v, str):
            out[speaker] = {"language": v, "name": speaker}
        else:
            out[speaker] = {"language": v.get("language"), "name": v.get("name", speaker)}
    return out


def resolve_speaker(speaker_id, speaker_map, default_language):
    entry = speaker_map.get(speaker_id, {})
    language = entry.get("language") or default_language
    name = entry.get("name") or speaker_id
    return language, name


# ---------------------------------------------------------------------------
# transcription (word-level, so we can still break paragraphs on pauses)
# ---------------------------------------------------------------------------

def transcribe_clip_words(model, audio_np, sr, seg, language, initial_prompt, vad_filter=False):
    clip = audio_np[int(seg["start"] * sr):int(seg["end"] * sr)]
    segments, info = model.transcribe(
        clip,
        language=language,
        task="transcribe",
        initial_prompt=initial_prompt or None,
        beam_size=5,
        word_timestamps=True,
        # Diarization already segmented speech for multi-speaker episodes, so
        # Whisper's own VAD would be redundant there; for the single-speaker
        # fast path (one clip = the whole file) it's needed to skip silences.
        vad_filter=vad_filter,
        vad_parameters=dict(min_silence_duration_ms=500) if vad_filter else None,
        condition_on_previous_text=True,
    )
    words = []
    for s in segments:
        for w in (s.words or []):
            words.append({"start": seg["start"] + w.start, "end": seg["start"] + w.end, "text": w.word})
    return words, info.language


_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?;:%…»”)])")
_SPACE_AFTER_OPEN = re.compile(r"([«“(])\s+")


def join_words(words):
    t = " ".join(w["text"].strip() for w in words if w["text"].strip())
    t = _SPACE_BEFORE_PUNCT.sub(r"\1", t)
    t = _SPACE_AFTER_OPEN.sub(r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def paragraphs_from_words(words, pause=PARAGRAPH_PAUSE_SECONDS):
    paras, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["start"] - words[i - 1]["end"] >= pause):
            paras.append(cur)
            cur = []
        cur.append(w)
    if cur:
        paras.append(cur)
    return paras


def apply_be_postcorrection(text, word_corr, phrase_corr):
    tokens = [{"text": t} for t in text.split(" ") if t]
    pc.correct_words(tokens, word_corr)
    return pc.apply_phrases(" ".join(t["text"] for t in tokens), phrase_corr)


# ---------------------------------------------------------------------------
# Hunspell QA pass for Belarusian paragraphs only (same idea as build_be.py's
# hunspell_flags, simplified -- everything here is spoken/ad-lib text, there
# is no "came from the prepared script" distinction for podcasts)
# ---------------------------------------------------------------------------

_PUNCT = "«»\"'“”„…,.!?;:—–-()[]%*/’ʼ"


def hunspell_flags_for_turns(turns, allowlist):
    import subprocess

    tokens, seen = [], set()
    for turn in turns:
        if turn["language"] != "be":
            continue
        for para in turn["paragraphs"]:
            for surface in re.findall(r"[а-яёўі'’А-ЯЁЎІ-]+", para):
                bare = surface.strip(_PUNCT).lower()
                if not bare or bare in seen or surface.strip(_PUNCT) in allowlist:
                    continue
                seen.add(bare)
                tokens.append(surface.strip(_PUNCT))
    if not tokens:
        return {}
    lproc = subprocess.run(["hunspell", "-d", "be_BY", "-l"],
                            input="\n".join(tokens) + "\n", capture_output=True, text=True)
    unknown = set(lproc.stdout.split())
    tokens = [t for t in tokens if t in unknown]
    if not tokens:
        return {}
    proc = subprocess.run(["hunspell", "-d", "be_BY", "-a"],
                           input="\n".join(tokens) + "\n", capture_output=True, text=True)
    flags, idx = {}, 0
    for line in proc.stdout.splitlines():
        if not line or line[0] == "@":
            continue
        code = line[0]
        if code == "&":
            sugg = line.split(":", 1)[1].strip().split(", ") if ":" in line else []
            flags[tokens[idx]] = sugg[:4]
            idx += 1
        elif code == "#":
            flags[tokens[idx]] = []
            idx += 1
        elif code in "*+-":
            idx += 1
        if idx >= len(tokens):
            break
    return flags


def write_qa_file(turns, path):
    allowlist = pc.load_allowlist()
    flags = hunspell_flags_for_turns(turns, allowlist)
    lines = [f"Belarusian words flagged by Hunspell (be_BY): {len(flags)} unique\n"]
    for turn in turns:
        if turn["language"] != "be":
            continue
        for para in turn["paragraphs"]:
            hits = [(tok, flags[tok.strip(_PUNCT)]) for tok in
                    re.findall(r"[а-яёўі'’А-ЯЁЎІ-]+", para)
                    if tok.strip(_PUNCT) in flags]
            if hits:
                lines.append(f"=== {turn['name']} ===")
                lines.append(para)
                for tok, sugg in hits:
                    lines.append(f"  {tok}  ->  {', '.join(sugg) if sugg else '(no suggestion)'}")
                lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return len(flags)


# ---------------------------------------------------------------------------
# Markdown transcript
# ---------------------------------------------------------------------------

def format_hms(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def yaml_str(value):
    return json.dumps(value, ensure_ascii=False)


def write_markdown(turns, speaker_stats, duration_seconds, audio_path, args, diarized=True):
    languages_present = sorted({t["language"] for t in turns})
    speakers_yaml = []
    for speaker_id, stats in speaker_stats.items():
        speakers_yaml.append(
            f"  - id: {speaker_id}\n"
            f"    name: {yaml_str(stats['name'])}\n"
            f"    language: {yaml_str(stats['language'])}\n"
            f"    speaking_time_min: {stats['seconds'] / 60:.1f}"
        )

    diarization_note = ("pyannote/speaker-diarization-3.1" if diarized
                         else "none -- whole file transcribed directly, speakers not separated")

    front_matter = [
        "---",
        f"slug: {yaml_str(args.slug)}",
        f"title: {yaml_str(args.title or args.slug)}",
        f"audio_file: {yaml_str(os.path.basename(audio_path))}",
        f"duration_min: {duration_seconds / 60:.1f}",
        f"languages: [{', '.join(yaml_str(l) for l in languages_present)}]",
        "speakers:",
        *speakers_yaml,
        f"transcribed_with: {yaml_str(f'faster-whisper {args.model}')}",
        f"diarization: {yaml_str(diarization_note)}",
        f"generated_at: {yaml_str(datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))}",
        "status: draft",
        "---",
        "",
    ]

    body = [f"# {args.title or args.slug}", ""]
    for turn in turns:
        if turn["speaker"] == "ALL":
            # Speakers weren't separated (--no-diarize) -- a per-speaker
            # heading here would just be misleading, so skip straight to text.
            for para in turn["paragraphs"]:
                body.append(para)
                body.append("")
            continue
        lang_tag = LANGUAGE_NAMES.get(turn["language"], turn["language"])
        body.append(f"### {turn['name']} ({lang_tag})")
        body.append("")
        for para in turn["paragraphs"]:
            body.append(para)
            body.append("")

    Path(args.transcript_out).write_text("\n".join(front_matter + body), encoding="utf-8")


# ---------------------------------------------------------------------------
# main transcribe pass
# ---------------------------------------------------------------------------

def transcribe_mode(audio_path, hf_token, args):
    waveform, sr, audio_np = dt.load_audio(audio_path)

    single_speaker = args.max_speakers == 1
    skip_diarization = args.no_diarize or single_speaker
    if skip_diarization:
        # Either genuinely one speaker, or --no-diarize (multiple speakers,
        # same language, caller doesn't need them told apart -- just a
        # readable transcript). Either way: no pyannote, no HF token, no
        # ~1-2GB model download, no slow diarization pass. Transcribe the
        # whole file in one go, using Whisper's own VAD to skip silences
        # instead of diarized turns.
        reason = "max-speakers=1" if single_speaker else "--no-diarize"
        print(f"{reason} -- skipping diarization, transcribing the whole file directly.")
        duration = len(audio_np) / sr
        # SPEAKER_00 is accurate for a genuine single speaker; ALL is an
        # honest label when --no-diarize is used on a multi-speaker episode
        # (write_markdown renders it without a misleading per-speaker header).
        sentinel = "SPEAKER_00" if single_speaker else "ALL"
        merged = [{"start": 0.0, "end": duration, "speaker": sentinel}]
    else:
        raw_segments = dt.get_diarization(
            audio_path, waveform, sr, hf_token, args.force_diarize, args.min_segment,
            args.min_speakers, args.max_speakers,
        )
        merged = dt.merge_segments(raw_segments, args.merge_gap)
        print(f"{len(raw_segments)} raw diarized turns merged into {len(merged)} segments to transcribe.")

    speaker_map = load_speaker_map(args.speaker_langs_file)
    model = dt.load_whisper_model(args.model, args.compute_type, args.cpu_threads)
    word_corr, phrase_corr = pc.load_corrections()

    turns = []
    speaker_stats = {}
    t0 = time.time()
    for i, seg in enumerate(merged, start=1):
        language, name = resolve_speaker(seg["speaker"], speaker_map, args.language)
        if seg["speaker"] == "ALL" and seg["speaker"] not in speaker_map:
            name = "All speakers"
        words, _ = transcribe_clip_words(model, audio_np, sr, seg, language, args.glossary,
                                          vad_filter=skip_diarization)
        if not words:
            continue
        para_texts = []
        for para_words in paragraphs_from_words(words):
            text = join_words(para_words)
            if language == "be":
                text = apply_be_postcorrection(text, word_corr, phrase_corr)
            if text:
                para_texts.append(text)
        if not para_texts:
            continue
        turns.append({
            "speaker": seg["speaker"], "name": name, "language": language,
            "start": seg["start"], "end": seg["end"], "paragraphs": para_texts,
        })
        stats = speaker_stats.setdefault(seg["speaker"], {"name": name, "language": language, "seconds": 0.0})
        stats["seconds"] += seg["end"] - seg["start"]
        preview = " ".join(para_texts)[:80]
        print(f"[{i}/{len(merged)}] {name} ({language}) {format_hms(seg['start'])}: {preview}")

    if not turns:
        sys.exit("No speech transcribed -- check the audio file and diarization.")

    duration_seconds = len(audio_np) / sr
    write_markdown(turns, speaker_stats, duration_seconds, audio_path, args, diarized=not skip_diarization)
    print(f"\nWrote {args.transcript_out}")

    if any(t["language"] == "be" for t in turns):
        n_flags = write_qa_file(turns, args.qa_out)
        print(f"Wrote {args.qa_out} ({n_flags} flagged words)")

    print(f"Done in {time.time() - t0:.0f}s.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="Path to audio file (any format ffmpeg/torchaudio can read)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--identify", action="store_true", help="Diarize + sample each speaker to identify language (see diarize_transcribe.py)")
    mode.add_argument("--transcribe", action="store_true", help="Full pipeline -> <slug>_transcript.md")

    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Or set HF_TOKEN env var")
    parser.add_argument("--slug", help="Short id used in output filenames (default: audio filename stem)")
    parser.add_argument("--title", help="Episode title for the transcript header (default: --slug)")
    parser.add_argument("--episode-dir", help="Directory for outputs + speaker_languages.json (default: audio file's directory)")
    parser.add_argument("--language", default="ru", help="Default language for speakers not listed in speaker_languages.json: ru, be, uk, or en")

    parser.add_argument("--model", default=DEFAULT_MODEL, help="faster-whisper model for --transcribe")
    parser.add_argument("--identify-model", default="medium", help="faster-whisper model for --identify")
    parser.add_argument("--compute-type", default=DEFAULT_COMPUTE_TYPE)
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--merge-gap", type=float, default=dt.MERGE_GAP_SECONDS)
    parser.add_argument("--min-segment", type=float, default=dt.MIN_SEGMENT_SECONDS)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=3, help="Podcasts here are capped at 3 speakers; pass 0/None to let pyannote infer freely")
    parser.add_argument("--glossary", default="", help="Optional initial_prompt text: guest names, terms, etc.")
    parser.add_argument("--glossary-file", help="Read glossary text from a file instead of --glossary")
    parser.add_argument("--force-diarize", action="store_true")
    parser.add_argument("--no-diarize", action="store_true",
                         help="Skip diarization even with multiple speakers: transcribe the whole file "
                              "in one pass, no per-speaker breakdown, no HF token needed. Use for "
                              "single-language multi-speaker episodes where you just need readable text.")

    args = parser.parse_args()

    if args.max_speakers == 0:
        args.max_speakers = None
    if args.glossary_file:
        args.glossary = Path(args.glossary_file).read_text(encoding="utf-8").strip()

    audio_stem = Path(args.audio).stem
    args.slug = args.slug or audio_stem
    episode_dir = Path(args.episode_dir) if args.episode_dir else Path(args.audio).parent
    episode_dir.mkdir(parents=True, exist_ok=True)
    args.speaker_langs_file = str(episode_dir / "speaker_languages.json")
    args.transcript_out = str(episode_dir / f"{args.slug}_transcript.md")
    args.qa_out = str(episode_dir / f"{args.slug}_be_qa_flags.txt")

    # --transcribe with --no-diarize or max-speakers=1 skips diarization
    # entirely (see transcribe_mode), so it never touches pyannote and needs
    # no HF token.
    needs_hf_token = args.identify or not (args.no_diarize or args.max_speakers == 1)
    if needs_hf_token and not args.hf_token:
        sys.exit(
            "No Hugging Face token. Pass --hf-token or set HF_TOKEN env var. Needs 'read' "
            "access + accepted terms for pyannote/speaker-diarization-3.1 and "
            "pyannote/segmentation-3.0 (see diarize_transcribe.py's module docstring)."
        )

    if args.identify:
        dt.identify_mode(args.audio, args.hf_token, args)
    else:
        transcribe_mode(args.audio, args.hf_token, args)


if __name__ == "__main__":
    main()
