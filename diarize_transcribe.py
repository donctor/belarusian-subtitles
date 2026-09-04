#!/usr/bin/env python3
"""
Fast two-pass speaker diarization + multilingual transcription.

Pass 1 (--identify):
    Diarizes the full audio once (pyannote) and transcribes only the single
    longest turn per speaker with auto language detection, so you can tell
    which SPEAKER_xx label is which real person / language. Writes a
    `speaker_languages.json` template with its best guesses for you to edit.

Pass 2 (--transcribe):
    Reuses the diarization result (cached from Pass 1, or run fresh if
    missing), transcribes every segment with the language forced per speaker
    from speaker_languages.json, and writes transcript.srt + transcript.txt.

WHY THIS IS FASTER THAN THE NAIVE VERSION
------------------------------------------
1. The audio is decoded into memory exactly ONCE (torchaudio), then every
   diarized segment is a plain in-memory numpy slice. No ffmpeg subprocess,
   no temp .wav files, no repeated disk reads.
2. Adjacent same-speaker diarization turns that are close together in time
   (see MERGE_GAP_SECONDS) are stitched into one longer segment before
   transcribing. A discussion has a lot of short back-and-forth turns;
   merging them can cut the number of Whisper calls dramatically, and
   Whisper is also *more* accurate on longer utterances (more context)
   than on tiny fragments.
3. Diarization itself is only ever run once per audio file: --identify
   caches its result to `<audio>.diarization_cache.json`, and --transcribe
   reuses that cache instead of re-running pyannote (unless --force-diarize
   or the audio file has changed).
4. Transcription uses faster-whisper (CTranslate2) instead of openai-whisper.
   CTranslate2 has no Apple Metal/MPS backend (only CPU and CUDA), so on
   Apple Silicon it always runs on CPU -- but its int8-quantized CPU kernels
   (via Apple's Accelerate/oneDNN) are, in practice, several times faster
   than openai-whisper's PyTorch implementation even when the latter is
   pointed at the MPS GPU. That's because (a) openai-whisper's MPS support
   has historically had ops that silently fall back to CPU anyway, negating
   the GPU benefit, and (b) CTranslate2's int8 inference has much lower
   per-call overhead. faster-whisper is a thin wrapper around the *same*
   OpenAI Whisper checkpoints (just converted to CTranslate2 format), so
   accuracy/WER is essentially unchanged -- you get the speed without
   trading away reliability. Diarization (pyannote/PyTorch) is a different
   story: PyTorch *does* have real MPS support, so that step is still sent
   to the GPU when available, with a fallback to CPU if a particular op
   isn't implemented for MPS.

SETUP (run once in Terminal):
    pip3 install --upgrade pyannote.audio faster-whisper torch torchaudio

You also need a free Hugging Face token, because pyannote's models are
"gated" (free, but you have to click-accept terms first):
    1. Create an account at https://huggingface.co/join
    2. Accept terms at https://huggingface.co/pyannote/speaker-diarization-3.1
    3. Accept terms at https://huggingface.co/pyannote/segmentation-3.0
    4. Accept terms at https://huggingface.co/pyannote/speaker-diarization-community-1
       (newer pyannote.audio releases pull this in as an internal dependency
       of the 3.1 pipeline even though you never reference it by name; if
       you're on an older pyannote.audio you may not need this one, but
       accepting it costs nothing if you don't)
    5. Create a read-access token at https://huggingface.co/settings/tokens
    6. Either `export HF_TOKEN=hf_xxx` before running, or pass --hf-token.

USAGE:
    python3 diarize_transcribe.py audio127.wav --identify
    # -> read the printed samples + edit speaker_languages.json
    python3 diarize_transcribe.py audio127.wav --transcribe
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_TRANSCRIBE_MODEL = "large-v3"
DEFAULT_IDENTIFY_MODEL = "medium"
# CTranslate2 (faster-whisper's backend) only supports "cpu" or "cuda" -- there
# is no Metal/MPS device, so on Apple Silicon this always means CPU. int8 is
# the fastest + most memory-efficient compute type for CPU inference there.
DEFAULT_COMPUTE_TYPE = "int8"
MIN_SEGMENT_SECONDS = 0.4   # drop micro-fragments (breaths, "mm", etc.)
MERGE_GAP_SECONDS = 1.0     # stitch same-speaker turns closer than this together
DEFAULT_LANGUAGE = "ru"

# Glossary extracted from the old TurboScribe transcript (video127.txt) and
# confirmed by the user. TurboScribe transcribed the Belarusian speaker's
# audio as if it were Russian, so several of these names came out garbled
# (e.g. "Солов" -> Solow, "Акион" -> Aghion) -- the corrected spellings below
# are what we bias Whisper towards. This is used only as a spelling prior via
# initial_prompt, never as source text to "correct".
GLOSSARY_TERMS = [
    # Speakers
    "Дмитрий Крук", "Анатолий Харитончик", "Валентин",
    # Economists referenced in the discussion
    "Роберт Солоу", "Николас Калдор", "Тревор Сван",
    "Йозеф Алоиз Шумпетер", "Филипп Агийон", "Питер Ховитт",
    "Дарон Аджемоглу", "Эдмунд Фелпс", "Уильям Баумоль",
    "Чед Джонс", "Пол Ромер",
    "Адам Смит", "Давид Рикардо", "Альфред Маршалл", "Карл Маркс", "Николай Кондратьев",
    # Recurring terms/concepts
    "искусственный интеллект", "общефакторная производительность",
    "остаток Солоу", "трудосберегающий прогресс", "трудозамещающий прогресс",
    "созидательное разрушение", "шумпетерианские модели", "инклюзивный рост",
    "болезнь издержек Баумоля", "стилизованные факты Калдора", "сектор идей",
    "гиперэкспоненциальный рост", "Jobs Market Report",
]
DEFAULT_GLOSSARY_PROMPT = ", ".join(GLOSSARY_TERMS)


# ---------------------------------------------------------------------------
# Audio I/O -- load once, slice in memory
# ---------------------------------------------------------------------------

def _read_via_soundfile(audio_path):
    import soundfile as sf
    return sf.read(str(audio_path), dtype="float32", always_2d=True)  # (frames, channels), sr


def _read_via_ffmpeg(audio_path):
    """Fallback for formats libsndfile can't read directly (some mp3/m4a
    builds): shell out to the ffmpeg CLI (already required by this pipeline
    to extract audio in the first place) to decode to a temporary 16kHz mono
    WAV, then read that with soundfile."""
    import subprocess
    import tempfile

    import soundfile as sf

    fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", tmp_path],
            check=True, capture_output=True,
        )
        return sf.read(tmp_path, dtype="float32", always_2d=True)
    finally:
        os.unlink(tmp_path)


def load_audio(audio_path):
    """Decode the whole file into memory once. Returns (waveform_tensor,
    sample_rate, mono_numpy_array). waveform_tensor is kept around because
    pyannote accepts it directly (avoiding a second read of the file from
    disk); mono_numpy_array is what we slice per-segment for Whisper.

    Reads via soundfile (libsndfile), NOT torchaudio.load(). Recent
    torchaudio versions default to a "torchcodec" backend that needs FFmpeg's
    *shared libraries* wired up in a very particular way (especially fragile
    on Windows, where it fails even with a working `ffmpeg` CLI on PATH);
    soundfile has no such dependency for the plain WAV files this pipeline
    expects, sidestepping that whole failure mode. Non-WAV input falls back
    to shelling out to the ffmpeg CLI.
    """
    import torch

    print(f"Loading audio into memory: {audio_path}")
    try:
        data, sr = _read_via_soundfile(audio_path)
    except Exception as e:
        print(f"  soundfile couldn't read this directly ({e}); decoding via ffmpeg...")
        data, sr = _read_via_ffmpeg(audio_path)

    waveform = torch.from_numpy(data.T)  # (channels, samples)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 16000:
        print(f"  Resampling {sr}Hz -> 16000Hz...")
        import torchaudio
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
        sr = 16000
    audio_np = waveform.squeeze(0).numpy().astype(np.float32)
    return waveform, sr, audio_np


# ---------------------------------------------------------------------------
# Diarization (full audio, run once, cached)
# ---------------------------------------------------------------------------

def diarization_cache_path(audio_path):
    return Path(audio_path).parent / f"{Path(audio_path).stem}.diarization_cache.json"


def _cache_is_fresh(cache_path, audio_path):
    if not cache_path.exists():
        return False
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    st = os.stat(audio_path)
    meta = data.get("_meta", {})
    return meta.get("size") == st.st_size and meta.get("mtime") == st.st_mtime


def save_diarization_cache(cache_path, segments, audio_path):
    st = os.stat(audio_path)
    payload = {"_meta": {"size": st.st_size, "mtime": st.st_mtime}, "segments": segments}
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_diarization_cache(cache_path):
    return json.loads(cache_path.read_text(encoding="utf-8"))["segments"]


def _patch_environment_quirks():
    """Work around two library-version-skew issues seen with recent
    torch/pytorch-lightning/speechbrain releases on this machine. Neither is
    specific to this pipeline's logic -- they're compatibility shims for
    pulling in pyannote's checkpoints, not changes to model behavior:

    1. PyTorch >=2.6 defaults torch.load(weights_only=True), but pyannote's
       checkpoints (via pytorch-lightning's loader) are pickled with plain
       `weights_only=None`, which now resolves to strict mode and rejects
       the checkpoint's non-tensor metadata (e.g. pyannote's own
       `Specifications` class). We trust these official, gated pyannote
       checkpoints, so we force `weights_only=False` for this session only.
    2. speechbrain 1.1.0 registers lazy-loaded optional submodules (e.g. its
       k2/fairseq integrations, which aren't installed and aren't needed for
       diarization). Its guard against being introspected by `inspect.stack()`
       (which happens deep inside pytorch-lightning's checkpoint loader) only
       matches one specific stack frame and misses this call path, so a dunder
       attribute lookup (e.g. `__file__`) ends up trying a real import and
       raising ImportError. We make dunder lookups on these lazy modules fail
       with a plain AttributeError instead, which is what speechbrain's own
       guard is trying to achieve.
    """
    import torch

    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])

    _orig_load = torch.load

    def _patched_load(*args, **kwargs):
        if kwargs.get("weights_only", None) is None:
            kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load

    try:
        import speechbrain.utils.importutils as sb_importutils

        _dunder_skip = {"__file__", "__path__", "__loader__", "__spec__", "__all__", "__package__"}
        _orig_getattr = sb_importutils.LazyModule.__getattr__

        def _safe_lazy_getattr(self, attr):
            if attr in _dunder_skip:
                raise AttributeError(attr)
            return _orig_getattr(self, attr)

        sb_importutils.LazyModule.__getattr__ = _safe_lazy_getattr
    except ImportError:
        pass  # speechbrain not installed / not pulled in by this pyannote version


def run_diarization(waveform, sr, hf_token, min_segment=MIN_SEGMENT_SECONDS,
                     min_speakers=None, max_speakers=None):
    import torch
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    _patch_environment_quirks()

    print("Loading diarization model (first run downloads ~1-2GB, cached after)...")
    try:
        # huggingface_hub renamed use_auth_token -> token in newer releases and
        # pyannote.audio's from_pretrained forwards whichever it was built
        # against; try the current name first, fall back for older installs.
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    pipeline.to(device)

    pyannote_input = {"waveform": waveform, "sample_rate": sr}
    # Speaker-count hints (e.g. podcasts capped at 1-3 speakers) measurably
    # help pyannote avoid spurious extra speakers; omit either to let it
    # infer freely, same as before this was added.
    count_kwargs = {}
    if min_speakers is not None:
        count_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        count_kwargs["max_speakers"] = max_speakers

    print(f"Running diarization on {device} (this can take a while for long files)...")
    try:
        with ProgressHook() as hook:
            diarization = pipeline(pyannote_input, hook=hook, **count_kwargs)
    except (NotImplementedError, RuntimeError) as e:
        if device.type == "mps":
            print(f"  MPS backend raised '{e}'; falling back to CPU for diarization...")
            pipeline.to(torch.device("cpu"))
            with ProgressHook() as hook:
                diarization = pipeline(pyannote_input, hook=hook, **count_kwargs)
        else:
            raise

    # pyannote.audio 4.x wraps the result in a DiarizeOutput object with the
    # actual Annotation at .speaker_diarization; older versions return the
    # Annotation directly (which has no such attribute, so it's unchanged).
    annotation = getattr(diarization, "speaker_diarization", diarization)

    segments = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        if turn.end - turn.start >= min_segment:
            segments.append({"start": turn.start, "end": turn.end, "speaker": speaker})
    segments.sort(key=lambda s: s["start"])
    return segments


def get_diarization(audio_path, waveform, sr, hf_token, force_diarize, min_segment,
                     min_speakers=None, max_speakers=None):
    cache_path = diarization_cache_path(audio_path)
    if not force_diarize and _cache_is_fresh(cache_path, audio_path):
        print(f"Reusing cached diarization: {cache_path}")
        return load_diarization_cache(cache_path)
    segments = run_diarization(waveform, sr, hf_token, min_segment, min_speakers, max_speakers)
    save_diarization_cache(cache_path, segments, audio_path)
    return segments


def merge_segments(raw_segments, max_gap=MERGE_GAP_SECONDS):
    """Stitch consecutive same-speaker turns separated by <= max_gap seconds
    into one longer segment, so Whisper is called far fewer times."""
    if not raw_segments:
        return []
    merged = [dict(raw_segments[0])]
    for seg in raw_segments[1:]:
        last = merged[-1]
        if seg["speaker"] == last["speaker"] and seg["start"] - last["end"] <= max_gap:
            last["end"] = max(last["end"], seg["end"])
        else:
            merged.append(dict(seg))
    return merged


# ---------------------------------------------------------------------------
# Transcription (faster-whisper, in-memory numpy slices, no temp files)
# ---------------------------------------------------------------------------

def load_whisper_model(model_size, compute_type, cpu_threads=0):
    from faster_whisper import WhisperModel

    print(f"Loading faster-whisper model '{model_size}' (device=cpu, compute_type={compute_type})...")
    return WhisperModel(model_size, device="cpu", compute_type=compute_type, cpu_threads=cpu_threads)


def transcribe_clip(model, audio_np, language, initial_prompt):
    segments, info = model.transcribe(
        audio_np,
        language=language,  # None => auto-detect
        task="transcribe",
        initial_prompt=initial_prompt or None,
        beam_size=5,
        vad_filter=False,  # diarization already segmented speech
    )
    text = "".join(s.text for s in segments).strip()
    return text, info.language


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def format_ts(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def write_srt(results, path):
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(str(i))
        lines.append(f"{format_ts(r['start'])} --> {format_ts(r['end'])}")
        lines.append(f"[{r['speaker']}] {r['text']}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_txt(results, path):
    lines = [f"{r['speaker']}: {r['text']}" for r in results]
    Path(path).write_text("\n\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def identify_mode(audio_path, hf_token, args):
    waveform, sr, audio_np = load_audio(audio_path)
    raw_segments = get_diarization(audio_path, waveform, sr, hf_token, args.force_diarize, args.min_segment,
                                    getattr(args, "min_speakers", None), getattr(args, "max_speakers", None))
    merged = merge_segments(raw_segments, args.merge_gap)

    longest_by_speaker = {}
    total_time = {}
    for seg in merged:
        dur = seg["end"] - seg["start"]
        total_time[seg["speaker"]] = total_time.get(seg["speaker"], 0) + dur
        cur = longest_by_speaker.get(seg["speaker"])
        if cur is None or dur > (cur["end"] - cur["start"]):
            longest_by_speaker[seg["speaker"]] = seg

    model = load_whisper_model(args.identify_model, args.compute_type, args.cpu_threads)

    guesses = {}
    print("\n=== SPEAKER SAMPLES ===\n")
    for speaker, seg in sorted(longest_by_speaker.items()):
        clip = audio_np[int(seg["start"] * sr):int(seg["end"] * sr)]
        text, detected_lang = transcribe_clip(model, clip, language=None, initial_prompt=args.glossary)
        guesses[speaker] = detected_lang
        print(f"{speaker}  (total speaking time: {total_time[speaker]:.0f}s)")
        print(f"  longest turn: {format_ts(seg['start'])} --> {format_ts(seg['end'])}")
        print(f"  auto-detected language: {detected_lang}")
        print(f"  sample text: {text[:200]}")
        print()

    langs_path = Path(args.speaker_langs_file)
    if not langs_path.exists():
        langs_path.write_text(json.dumps(guesses, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Wrote initial language guesses to {langs_path} -- EDIT this file to set the "
            f"correct language per speaker ('ru' or 'be'; auto-detect often mislabels "
            f"Belarusian as Russian), then re-run with --transcribe."
        )
    else:
        print(f"{langs_path} already exists -- leaving it untouched. Edit it manually if needed.")


def transcribe_mode(audio_path, hf_token, args):
    waveform, sr, audio_np = load_audio(audio_path)
    raw_segments = get_diarization(audio_path, waveform, sr, hf_token, args.force_diarize, args.min_segment,
                                    getattr(args, "min_speakers", None), getattr(args, "max_speakers", None))
    merged = merge_segments(raw_segments, args.merge_gap)
    print(f"{len(raw_segments)} raw diarized turns merged into {len(merged)} segments to transcribe.")

    speaker_langs = {}
    if Path(args.speaker_langs_file).exists():
        speaker_langs = json.loads(Path(args.speaker_langs_file).read_text(encoding="utf-8"))
    for kv in (args.speaker_lang or []):
        k, v = kv.split("=", 1)
        speaker_langs[k] = v
    if not speaker_langs:
        sys.exit(
            "No speaker language mapping found. Run --identify first to generate "
            f"{args.speaker_langs_file}, or pass --speaker-lang SPEAKER_00=ru (repeatable)."
        )
    print(f"Speaker languages: {speaker_langs}")

    model = load_whisper_model(args.model, args.compute_type, args.cpu_threads)

    results = []
    t0 = time.time()
    for i, seg in enumerate(merged, start=1):
        lang = speaker_langs.get(seg["speaker"], args.default_language)
        clip = audio_np[int(seg["start"] * sr):int(seg["end"] * sr)]
        text, _ = transcribe_clip(model, clip, language=lang, initial_prompt=args.glossary)
        if not text:
            continue
        results.append({**seg, "text": text})
        print(f"[{i}/{len(merged)}] {seg['speaker']} ({lang}) {format_ts(seg['start'])}: {text}")

    write_srt(results, args.srt_out)
    write_txt(results, args.txt_out)
    print(f"\nDone in {time.time() - t0:.0f}s. Wrote {args.srt_out} and {args.txt_out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="Path to audio file (16kHz mono wav recommended)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--identify", action="store_true", help="Diarize + sample each speaker to identify language")
    mode.add_argument("--transcribe", action="store_true", help="Full pipeline -> transcript.srt / transcript.txt")

    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Or set HF_TOKEN env var")
    parser.add_argument("--model", default=DEFAULT_TRANSCRIBE_MODEL, help="faster-whisper model for --transcribe")
    parser.add_argument("--identify-model", default=DEFAULT_IDENTIFY_MODEL, help="faster-whisper model for --identify")
    parser.add_argument("--compute-type", default=DEFAULT_COMPUTE_TYPE, help="int8 (default), int8_float32, float32, ...")
    parser.add_argument("--cpu-threads", type=int, default=0, help="0 = let CTranslate2 pick (uses all cores)")
    parser.add_argument("--merge-gap", type=float, default=MERGE_GAP_SECONDS, help="Seconds; merge same-speaker turns closer than this")
    parser.add_argument("--min-segment", type=float, default=MIN_SEGMENT_SECONDS, help="Drop diarized turns shorter than this (seconds)")
    parser.add_argument("--min-speakers", type=int, default=None, help="Hint pyannote the minimum number of distinct speakers")
    parser.add_argument("--max-speakers", type=int, default=None, help="Hint pyannote the maximum number of distinct speakers")
    parser.add_argument("--default-language", default=DEFAULT_LANGUAGE, help="Fallback language for unmapped speakers")
    parser.add_argument("--glossary", default=DEFAULT_GLOSSARY_PROMPT, help="initial_prompt text; pass '' to disable")
    parser.add_argument("--glossary-file", help="Read glossary text from a file instead of the built-in default")
    parser.add_argument("--speaker-langs-file", default="speaker_languages.json")
    parser.add_argument("--speaker-lang", action="append", help="SPEAKER_00=ru (repeatable, overrides file)")
    parser.add_argument("--force-diarize", action="store_true", help="Ignore cached diarization and re-run pyannote")
    parser.add_argument("--srt-out", default="transcript.srt")
    parser.add_argument("--txt-out", default="transcript.txt")
    args = parser.parse_args()

    if args.glossary_file:
        args.glossary = Path(args.glossary_file).read_text(encoding="utf-8").strip()

    if not args.hf_token:
        sys.exit(
            "No Hugging Face token. Pass --hf-token or set HF_TOKEN env var. Needs 'read' "
            "access + accepted terms for pyannote/speaker-diarization-3.1 and "
            "pyannote/segmentation-3.0 (see this file's module docstring)."
        )

    if args.identify:
        identify_mode(args.audio, args.hf_token, args)
    else:
        transcribe_mode(args.audio, args.hf_token, args)


if __name__ == "__main__":
    main()
