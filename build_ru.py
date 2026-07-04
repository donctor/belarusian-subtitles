#!/usr/bin/env python3
"""
Build the Russian subtitles from the Belarusian cues.

Timings are taken 1:1 from the Belarusian cues (cues_be227.json) -- because the
translation is done cue-by-cue, every Russian cue maps to exactly one Belarusian
cue and no re-alignment is needed. The Russian text is re-wrapped to the same
subtitle conventions (<=42 chars/line, <=2 lines) since Russian phrasing differs
slightly in length from Belarusian.

Reads:  cues_be227.json, ru_texts227.json ({ "1": "<russian>", ... })
Writes: video227_ru.srt, transcript_ru.txt
"""
import json
from pathlib import Path

import build_be as b   # reuse join_text/fit_lines/wrap_two_lines/ts

CUES = "cues_be227.json"
RU = "ru_texts227.json"
SRT_OUT = "video227_ru.srt"
TXT_OUT = "transcript_ru.txt"


def clean(text):
    # normalise spacing/punctuation the same way the BE side does
    import re
    t = re.sub(r"\s+([,.!?;:%…»”])", r"\1", text)
    t = re.sub(r"([«“(])\s+", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def main():
    cues = json.loads(Path(CUES).read_text(encoding="utf-8"))
    ru = json.loads(Path(RU).read_text(encoding="utf-8"))

    missing = [c["i"] for c in cues if str(c["i"]) not in ru]
    if missing:
        raise SystemExit(f"Missing Russian text for {len(missing)} cues: {missing[:20]}...")

    # Russian phrasing is a bit longer than Belarusian, so a cue's text can
    # exceed 2 lines x 42 chars. Pack each cue's words into as many <=2-line
    # sub-cues as needed, splitting the cue's time range proportionally by
    # character count so nothing overflows and reading speed stays sane.
    def pack(text):
        words = text.split(" ")
        chunks, cur = [], []
        for w in words:
            if b.fit_lines(" ".join(cur + [w])) is None and cur:
                chunks.append(" ".join(cur)); cur = [w]
            else:
                cur.append(w)
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    out, over = [], 0
    for c in cues:
        chunks = pack(clean(ru[str(c["i"])]))
        span = c["end"] - c["start"]
        total = sum(len(ch) for ch in chunks) or 1
        acc = 0.0
        for ch in chunks:
            s = c["start"] + span * acc / total
            acc += len(ch)
            e = c["start"] + span * acc / total
            lines = b.wrap_two_lines(ch)
            if any(len(l) > b.MAX_LINE for l in lines):
                over += 1
            out.append({"start": s, "end": e, "lines": lines})

    srt = []
    for n, e in enumerate(out, 1):
        srt.append(str(n))
        srt.append(f"{b.ts(e['start'])} --> {b.ts(e['end'])}")
        srt.extend(e["lines"])
        srt.append("")
    Path(SRT_OUT).write_text("\n".join(srt), encoding="utf-8")

    # plain-text transcript: paragraph break where the BE cues had a real pause
    paras, cur = [], []
    for i, c in enumerate(cues):
        if cur and (c["start"] - cues[i - 1]["end"] >= 1.6):
            paras.append(cur); cur = []
        cur.append(clean(ru[str(c["i"])]))
    if cur:
        paras.append(cur)
    Path(TXT_OUT).write_text("\n\n".join(" ".join(p) for p in paras), encoding="utf-8")

    print(f"Wrote {SRT_OUT} ({len(out)} cues, {over} over-length lines) and {TXT_OUT}")


if __name__ == "__main__":
    main()
