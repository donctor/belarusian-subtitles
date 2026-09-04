#!/usr/bin/env python3
"""
Batch-run podcast_transcribe.py over every episode listed in episodes.json.

episodes.json (gitignored -- lists your real filenames, copy it from
episodes.example.json): a JSON array of

    {
      "slug": "ep01",              required, used in output filenames
      "audio": "podcasts/ep01/audio.wav",   required
      "language": "ru",            required; default language for the episode
      "title": "...",              optional
      "episode_dir": "...",        optional (default: audio file's directory)
      "min_speakers": 1,           optional
      "max_speakers": 3,           optional (default 3 -- these podcasts are
                                    capped at 3 speakers; pass 0 to let
                                    pyannote infer freely)
      "mixed": false,              optional; set true when the episode's
                                    speakers use DIFFERENT languages (e.g. one
                                    Ukrainian speaker + one Belarusian
                                    speaker). On the first run this script
                                    runs --identify and stops for that
                                    episode so you can edit
                                    <episode_dir>/speaker_languages.json; once
                                    that file exists, later runs transcribe
                                    normally using it.
      "glossary_file": "..."       optional: path to a text file of names/
                                    terms to bias Whisper's spelling toward
    }

USAGE
    python3 run_podcasts.py                      # process every episode
    python3 run_podcasts.py --only ep01 ep02      # just these slugs
    python3 run_podcasts.py --force               # re-transcribe even if
                                                    # <slug>_transcript.md
                                                    # already exists
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_CONFIG = "episodes.json"


def episode_dir_for(ep):
    if ep.get("episode_dir"):
        return Path(ep["episode_dir"])
    return Path(ep["audio"]).parent


def run_one(ep, args):
    slug = ep["slug"]
    audio = ep["audio"]
    edir = episode_dir_for(ep)
    transcript_path = edir / f"{slug}_transcript.md"
    speaker_langs_path = edir / "speaker_languages.json"

    if ep.get("mixed") and not speaker_langs_path.exists():
        print(f"=== {slug}: mixed-language episode, no speaker_languages.json yet -- running --identify ===")
        cmd = [sys.executable, "podcast_transcribe.py", audio, "--identify", "--episode-dir", str(edir)]
        if ep.get("max_speakers") is not None:
            cmd += ["--max-speakers", str(ep["max_speakers"])]
        if ep.get("min_speakers") is not None:
            cmd += ["--min-speakers", str(ep["min_speakers"])]
        subprocess.run(cmd, check=True)
        print(f"--> Edit {speaker_langs_path} (set each speaker's language/name), "
              f"then re-run this script to transcribe {slug}.\n")
        return "identify"

    if transcript_path.exists() and not args.force:
        print(f"=== {slug}: {transcript_path} already exists, skipping (use --force to redo) ===")
        return "skipped"

    print(f"=== {slug}: transcribing ===")
    cmd = [sys.executable, "podcast_transcribe.py", audio, "--transcribe",
           "--slug", slug, "--episode-dir", str(edir), "--language", ep["language"]]
    if ep.get("title"):
        cmd += ["--title", ep["title"]]
    if ep.get("max_speakers") is not None:
        cmd += ["--max-speakers", str(ep["max_speakers"])]
    if ep.get("min_speakers") is not None:
        cmd += ["--min-speakers", str(ep["min_speakers"])]
    if ep.get("glossary_file"):
        cmd += ["--glossary-file", ep["glossary_file"]]
    if not ep.get("mixed"):
        # Single-language episode: speakers don't need telling apart, so skip
        # diarization entirely (faster, no HF token/model needed). Only
        # episodes marked "mixed" (different speakers, different languages)
        # actually need diarization to route each speaker to the right
        # language.
        cmd += ["--no-diarize"]
    subprocess.run(cmd, check=True)
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--only", nargs="*", help="Only process these slugs")
    parser.add_argument("--force", action="store_true", help="Re-transcribe even if the output already exists")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        sys.exit(f"{config_path} not found. Copy episodes.example.json to {config_path} and fill in your episodes.")
    episodes = json.loads(config_path.read_text(encoding="utf-8"))
    if args.only:
        episodes = [e for e in episodes if e["slug"] in args.only]

    results = {}
    for ep in episodes:
        try:
            results[ep["slug"]] = run_one(ep, args)
        except subprocess.CalledProcessError as e:
            print(f"!!! {ep['slug']} failed: {e}", file=sys.stderr)
            results[ep["slug"]] = "failed"

    print("\n=== Summary ===")
    for slug, status in results.items():
        print(f"  {slug}: {status}")


if __name__ == "__main__":
    main()
