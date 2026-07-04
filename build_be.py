#!/usr/bin/env python3
"""
Turn the raw Whisper output (whisper_raw227.json) into finished Belarusian
deliverables, using the speaker's prepared script as a correctness reference.

Passes
------
1. RECONCILE against the prepared script (initial_prompt227.txt).
   Whisper's Belarusian is mediocre, but the speaker mostly read a script we
   already have. We align Whisper's word stream to the script's word stream
   (difflib, on a fold-normalised form) and:
     * exact/normalised matches  -> take the SCRIPT's spelling, keep Whisper timing
     * close divergences         -> snap to the script wording (speaker read it,
                                    Whisper misheard), timing spread across the span
     * unmatched Whisper words   -> genuine ad-libs: kept verbatim, flagged for QA
     * unmatched script words    -> speaker skipped them: dropped
   Result: a corrected word stream {start,end,text,source} where source marks
   which words came from the script vs. Whisper ad-libs.

2. HUNSPELL QA on the ad-lib words only (the scripted words are already correct).
   Produces belarusian_qa_flags227.txt for manual review at the end. Flag-only:
   we never auto-"correct" a word to something the speaker may not have said
   (especially risky for proper names not in the dictionary).

3. SUBTITLE SEGMENTATION from the corrected word stream, to real conventions:
   <=42 chars/line, <=2 lines/cue, ~17 CPS target reading speed (cue duration
   scales with text length), sane min/max durations and pause-aware breaks.
   Fixes the old "one Whisper chunk = one wall-of-text cue" problem.

Outputs: transcript_be.txt, video227_be.srt, belarusian_qa_flags227.txt,
         cues_be227.json (for the Russian translation step to map 1:1).
"""
import json
import re
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

import be_postcorrect as pc

WORD_CORR, PHRASE_CORR = pc.load_corrections()
ALLOWLIST = pc.load_allowlist()

RAW = "whisper_raw227.json"
SCRIPT = "initial_prompt227.txt"
TXT_OUT = "transcript_be.txt"
SRT_OUT = "video227_be.srt"
QA_OUT = "belarusian_qa_flags227.txt"
CUES_OUT = "cues_be227.json"

# --- subtitle conventions ---
MAX_LINE = 42          # chars per line
MAX_LINES = 2
MAX_CUE_CHARS = MAX_LINE * MAX_LINES   # 84
CPS_TARGET = 17.0      # chars/sec we time TOWARD when a cue reads too fast
CPS_MAX = 20.0         # above this = too fast; extend the cue if there's room
MIN_DUR = 1.2
MAX_DUR = 7.0
PAUSE_BREAK = 0.9      # a silence >= this forces a cue boundary
GAP = 0.08             # min gap left between consecutive cues

SNAP_RATIO = 0.55      # block-level: diverged run this similar to script -> snap
WORD_SNAP = 0.55       # word-level: garbled word this similar to script word -> snap


# ---------------------------------------------------------------------------
# normalisation / tokenisation
# ---------------------------------------------------------------------------

_PUNCT = "«»\"'“”„…,.!?;:—–-()[]%*/’ʼ"

def norm(tok):
    """Fold to a matching key: lowercase, ё->е, ў->у, ' variants unified, drop
    punctuation. These folds absorb the ё/е and ў/у confusions Whisper makes
    while we still keep the script's real spelling as the output surface."""
    t = tok.strip().lower().replace("ё", "е").replace("ў", "у")
    t = t.replace("’", "'").replace("ʼ", "'").replace("’", "'")
    return t.strip(_PUNCT).strip()


def clean_script(text):
    """Strip the speaker's editing artifacts (bare paragraph numbers, %-timecodes
    like (9%45)) so they don't pollute the reference token stream."""
    text = re.sub(r"\(\s*\d+\s*%\s*\d+\s*\)", " ", text)   # (9%45)
    lines = []
    for ln in text.splitlines():
        # strip leading timecode markers: one or more bare 1-3 digit numbers
        # before the first word, e.g. "53 ", "35 40 ", "32 05 ".
        ln = re.sub(r"^\s*(?:\d{1,3}\s+){1,3}(?=[А-ЯЁЎІ«“\"])", "", ln)
        lines.append(ln)
    return "\n".join(lines)


def tokenize(text):
    return [t for t in re.split(r"\s+", text) if t]


# ---------------------------------------------------------------------------
# pass 1: reconcile
# ---------------------------------------------------------------------------

def spread_timing(script_words, t_start, t_end):
    """Assign a [start,end] to each script word across [t_start,t_end],
    proportional to word length (used when snapping a diverged run)."""
    weights = [max(len(w), 1) for w in script_words]
    total = sum(weights)
    span = max(t_end - t_start, 0.01)
    out = []
    acc = 0
    for w, wt in zip(script_words, weights):
        s = t_start + span * acc / total
        acc += wt
        e = t_start + span * acc / total
        out.append({"start": s, "end": e, "text": w, "source": "script"})
    return out


def reconcile(wwords, swords):
    wnorm = [norm(w["text"]) for w in wwords]
    snorm = [norm(w) for w in swords]
    sm = SequenceMatcher(a=wnorm, b=snorm, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = wwords[i1 + k]
                out.append({"start": w["start"], "end": w["end"],
                            "text": swords[j1 + k], "source": "script"})
        elif tag == "delete":            # whisper words with no script match = ad-lib
            for k in range(i1, i2):
                w = wwords[k]
                out.append({"start": w["start"], "end": w["end"],
                            "text": w["text"].strip(), "source": "whisper"})
        elif tag == "insert":            # script words the speaker skipped -> drop
            continue
        elif tag == "replace":
            wseg, sseg = wwords[i1:i2], swords[j1:j2]
            if len(wseg) == len(sseg):
                # aligned run (isolated garbled words between matches): snap each
                # whisper word to its script counterpart when they're close.
                for w, s in zip(wseg, sseg):
                    r = SequenceMatcher(a=norm(w["text"]), b=norm(s)).ratio()
                    if r >= WORD_SNAP:
                        out.append({"start": w["start"], "end": w["end"],
                                    "text": s, "source": "script"})
                    else:
                        out.append({"start": w["start"], "end": w["end"],
                                    "text": w["text"].strip(), "source": "whisper"})
                continue
            ratio = SequenceMatcher(a=" ".join(wnorm[i1:i2]),
                                    b=" ".join(snorm[j1:j2]), autojunk=False).ratio()
            if sseg and ratio >= SNAP_RATIO:
                # speaker read the script; Whisper misheard -> trust the script
                t0 = wseg[0]["start"]
                t1 = wseg[-1]["end"]
                out.extend(spread_timing(sseg, t0, t1))
            else:                        # genuine paraphrase / ad-lib -> keep Whisper
                for w in wseg:
                    out.append({"start": w["start"], "end": w["end"],
                                "text": w["text"].strip(), "source": "whisper"})
    return out


# ---------------------------------------------------------------------------
# pass 1b: salvage out-of-order / repeated quotes
# ---------------------------------------------------------------------------
# The in-order alignment can't catch spans that appear out of sequence -- most
# visibly the teaser montage at 0:00, whose sentences are clips lifted from
# later in the lecture. For each run of consecutive ad-lib words we split it
# into sentences and search the WHOLE script (order-independent) for a strong
# contiguous match; only a high-confidence hit is snapped, so genuine ad-libs
# (which have no script twin) are left alone.

SALVAGE_RATIO = 0.75
SALVAGE_COVER = 0.70
SALVAGE_MIN_WORDS = 4

# Hand-verified fixes for the 0:00 teaser montage: its sentences are clips from
# later in the lecture, but Whisper garbled them past the salvage threshold
# (drops initial г, writes -ае as -ая, і/и confusion). Keys are matched in the
# normalised space (lowercase, ў->у, ё->е, no punctuation); values are the
# correct text (four are verbatim from the script; the "супярэчнасць" line is a
# teaser paraphrase not in the script, so its orthography is corrected by hand).
TEASER_OVERRIDES = [
    ("захавання контролю",
     "Рэгуляванне інтэрнэту неабходнае для захавання кантролю над грамадствам."),
    ("цікавая у гэтых історіі",
     "Гэта самае цікавае ў гэтай гісторыі."),
    ("свагінной технікі",
     "Вытворчасць ваеннай тэхнікі павялічылася ў чатыры разы."),
    ("свабода інтернету стварала",
     "Гэтая ўяўная свабода інтэрнэту стварала ілюзію:"),
    # the leading "І" here is already emitted as a standalone matched token by
    # reconcile, so this override starts at "мы" to avoid duplicating it.
    ("термінова вырашаць",
     "мы бачым такую супярэчнасць, якую трэба тэрмінова вырашаць."),
    ("прэвітанне",
     "Прывітанне!"),
]


def find_script_span(rnorm, snorm):
    sm = SequenceMatcher(None, snorm, rnorm, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
    if not blocks:
        return None
    a0 = blocks[0].a
    a1 = blocks[-1].a + blocks[-1].size
    span = a1 - a0
    matched = sum(b.size for b in blocks)
    if span <= 0:
        return None
    ratio = 2 * matched / (len(rnorm) + span)
    cover = matched / len(rnorm)
    if ratio >= SALVAGE_RATIO and cover >= SALVAGE_COVER:
        return (a0, a1, ratio)
    return None


def _sentence_chunks(run):
    chunk = []
    for w in run:
        chunk.append(w)
        if w["text"].strip()[-1:] in ".!?…":
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def salvage(corrected, swords):
    snorm = [norm(s) for s in swords]
    out = []
    i, n = 0, len(corrected)
    while i < n:
        if corrected[i]["source"] != "whisper":
            out.append(corrected[i]); i += 1; continue
        j = i
        while j < n and corrected[j]["source"] == "whisper":
            j += 1
        for chunk in _sentence_chunks(corrected[i:j]):
            ck = " ".join(norm(w["text"]) for w in chunk)
            ov = next((txt for key, txt in TEASER_OVERRIDES if key in ck), None)
            if ov:
                out.extend(spread_timing(ov.split(), chunk[0]["start"], chunk[-1]["end"]))
                continue
            rnorm = [norm(w["text"]) for w in chunk]
            hit = find_script_span(rnorm, snorm) if len(chunk) >= SALVAGE_MIN_WORDS else None
            if hit:
                a0, a1, _ = hit
                out.extend(spread_timing(swords[a0:a1], chunk[0]["start"], chunk[-1]["end"]))
            else:
                out.extend(chunk)
        i = j
    return out


# ---------------------------------------------------------------------------
# pass 2: hunspell QA on ad-lib words
# ---------------------------------------------------------------------------

def hunspell_flags(words):
    tokens = []
    seen = set()
    for w in words:
        if w["source"] != "whisper":
            continue
        bare = norm(w["text"])
        if not bare or not re.search(r"[а-яёўі]", bare):
            continue
        if bare in seen:
            continue
        surface = w["text"].strip(_PUNCT)
        if surface in ALLOWLIST:          # correct word Hunspell wrongly flags
            continue
        # year-plural suffix fragments ("-ых", "-ым"...) are reattached to the
        # preceding number at render time; don't flag the bare token.
        if re.fullmatch(r"(ых|ым|ые|ыя|ных|ага|аў|я|м|х)", surface):
            continue
        seen.add(bare)
        tokens.append(surface)
    if not tokens:
        return {}
    # `hunspell -l` is the reliable "which words are misspelled" list; the
    # ispell-pipe `-a` format is fragile to parse (its line<->word alignment
    # drifts and mis-attributes suggestions). So filter to the truly-unknown set
    # with -l first, then read suggestions from -a on THAT set only, where every
    # line is a &/# result and the index stays aligned.
    lproc = subprocess.run(["hunspell", "-d", "be_BY", "-l"],
                           input="\n".join(tokens) + "\n", capture_output=True, text=True)
    unknown = set(lproc.stdout.split())
    tokens = [t for t in tokens if t in unknown]
    if not tokens:
        return {}
    proc = subprocess.run(["hunspell", "-d", "be_BY", "-a"],
                          input="\n".join(tokens) + "\n",
                          capture_output=True, text=True)
    flags = {}
    idx = 0
    for line in proc.stdout.splitlines():
        if not line or line[0] == "@":
            continue
        code = line[0]
        if code == "&":                         # unknown, has suggestions
            sugg = line.split(":", 1)[1].strip().split(", ") if ":" in line else []
            flags[tokens[idx]] = sugg[:4]
            idx += 1
        elif code == "#":                       # unknown, no suggestion
            flags[tokens[idx]] = []
            idx += 1
        elif code in "*+-":                      # recognised (shouldn't occur here)
            idx += 1
        if idx >= len(tokens):
            break
    return flags


# ---------------------------------------------------------------------------
# pass 3: subtitle segmentation
# ---------------------------------------------------------------------------

def join_text(words):
    t = " ".join(w["text"].strip() for w in words if w["text"].strip())
    t = re.sub(r"\s+([,.!?;:%…»”])", r"\1", t)     # no space before closing punct
    t = re.sub(r"([«“(])\s+", r"\1", t)            # no space after opening
    # rejoin the Belarusian apostrophe that Whisper split off ("з 'являецца"):
    t = re.sub(r"\b([зЗ])\s+'([яёюеіЯЁЮЕІ])", r"\1'\2", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def render_text(words):
    """Cue/transcript text for output: join, apply phrase corrections, then
    reattach year-plural suffixes Whisper split off the number ("80 -ых" ->
    "80-ых", like the -s in "1990s"). Phrases run first so specific overrides
    (e.g. 2019 -аў -> 2019-ага) win before the general rule."""
    t = pc.apply_phrases(join_text(words), PHRASE_CORR)
    t = re.sub(r"(\d)\s+(-(?:ых|ым|ые|ыя|ных|ага|аў|га|я|м|х)\b)", r"\1\2", t)
    return t


def fit_lines(text):
    """Wrap into <=MAX_LINES lines each <=MAX_LINE chars. Return the line list,
    or None if it can't be done (caller then knows the cue is too long)."""
    if len(text) <= MAX_LINE:
        return [text]
    words = text.split(" ")
    best = None
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        if len(l1) <= MAX_LINE and len(l2) <= MAX_LINE:
            score = abs(len(l1) - len(l2))
            if l1.rstrip()[-1:] in ".!?":       # prefer breaking at sentence end
                score -= 20
            elif l1.rstrip()[-1:] in ",;:—":    # then at a clause boundary
                score -= 8
            if best is None or score < best[0]:
                best = (score, l1, l2)
    return [best[1], best[2]] if best else None


def wrap_two_lines(text):
    lines = fit_lines(text)
    if lines is not None:
        return lines
    words = text.split(" ")             # pathological: hard split at midpoint
    mid = max(1, len(words) // 2)
    return [" ".join(words[:mid]), " ".join(words[mid:])]


_SENT_END = ".!?…"
_CLAUSE = ",;:—–"

def segment_cues(words):
    cues = []
    cur = []
    for i, w in enumerate(words):
        prospective = join_text(cur + [w])
        big_pause = cur and (w["start"] - cur[-1]["end"] >= PAUSE_BREAK)
        too_long = fit_lines(prospective) is None
        too_slow = cur and (w["end"] - cur[0]["start"] > MAX_DUR)
        if cur and (big_pause or too_long or too_slow):
            cues.append(cur)
            cur = [w]
        else:
            cur.append(w)
            # opportunistic break at a sentence end once the cue is substantial
            txt = join_text(cur)
            if txt and txt[-1] in _SENT_END and len(txt) >= 40:
                cues.append(cur)
                cur = []
    if cur:
        cues.append(cur)
    return cues


def build_srt(cues):
    entries = []
    for c in cues:
        text = render_text(c)      # corrected display text (segmentation already fixed)
        lines = wrap_two_lines(text)
        entries.append({"start": c[0]["start"], "end": c[-1]["end"],
                        "chars": len(text), "lines": lines})
    # timing: enforce min duration + reading speed, clamp to avoid overlap
    for i, e in enumerate(entries):
        nxt = entries[i + 1]["start"] if i + 1 < len(entries) else None
        ceil = (nxt - GAP) if nxt is not None else e["end"] + MAX_DUR
        dur = e["end"] - e["start"]
        if dur < MIN_DUR:
            e["end"] = min(e["start"] + MIN_DUR, max(ceil, e["start"] + 0.4))
        # reading speed: if too fast, extend toward the next cue
        dur = max(e["end"] - e["start"], 0.01)
        if e["chars"] / dur > CPS_MAX:
            want = e["start"] + e["chars"] / CPS_TARGET
            e["end"] = min(want, ceil, e["start"] + MAX_DUR)
        if nxt is not None and e["end"] > nxt - GAP:
            e["end"] = nxt - GAP
        if e["end"] <= e["start"]:
            e["end"] = e["start"] + 0.4
    return entries


def ts(seconds):
    if seconds < 0:
        seconds = 0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def write_srt(entries, path):
    out = []
    for i, e in enumerate(entries, 1):
        out.append(str(i))
        out.append(f"{ts(e['start'])} --> {ts(e['end'])}")
        out.extend(e["lines"])
        out.append("")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def write_transcript(words, path):
    """Flowing plain-text transcript; paragraph break where the speaker paused."""
    paras, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["start"] - words[i - 1]["end"] >= 1.6):
            paras.append(cur)
            cur = []
        cur.append(w)
    if cur:
        paras.append(cur)
    Path(path).write_text("\n\n".join(render_text(p) for p in paras), encoding="utf-8")


# ---------------------------------------------------------------------------

def main():
    raw = json.loads(Path(RAW).read_text(encoding="utf-8"))
    wwords = [{"start": w["start"], "end": w["end"], "text": w["word"]}
              for s in raw["segments"] for w in s["words"]]
    print(f"Whisper words: {len(wwords)}")

    swords = tokenize(clean_script(Path(SCRIPT).read_text(encoding="utf-8")))
    print(f"Script words:  {len(swords)}")

    corrected = reconcile(wwords, swords)
    corrected = salvage(corrected, swords)

    n_fixed = pc.correct_words(corrected, WORD_CORR)
    print(f"Post-correction: {n_fixed} tokens changed "
          f"({len(WORD_CORR)} dict entries + alphabet normalisation)")
    n_script = sum(1 for w in corrected if w["source"] == "script")
    n_adlib = sum(1 for w in corrected if w["source"] == "whisper")
    print(f"Corrected words: {len(corrected)}  ({n_script} from script, {n_adlib} ad-lib)")

    # Segment on the corrected text so cues wrap cleanly. (The RU deliverable is
    # already final and independent, so BE cue count need not match it.)
    flags = hunspell_flags(corrected)
    cues = segment_cues(corrected)
    entries = build_srt(cues)

    # write QA file with cue context
    qa_lines = [f"Ad-lib words flagged by Hunspell (be_BY): {len(flags)} unique\n"
                f"(scripted words are already correct and are not checked)\n"]
    for i, e in enumerate(entries, 1):
        text = " ".join(e["lines"])
        hits = [(tok, flags[tok.strip(_PUNCT)]) for tok in re.findall(r"[А-Яа-яЁёЎўІі'’-]+", text)
                if tok.strip(_PUNCT) in flags]
        if hits:
            qa_lines.append(f"=== Cue {i}  [{ts(e['start'])}] ===")
            qa_lines.append(text)
            for tok, sugg in hits:
                qa_lines.append(f"  {tok}  ->  {', '.join(sugg) if sugg else '(no suggestion)'}")
            qa_lines.append("")
    Path(QA_OUT).write_text("\n".join(qa_lines), encoding="utf-8")

    write_srt(entries, SRT_OUT)
    write_transcript(corrected, TXT_OUT)
    Path(CUES_OUT).write_text(json.dumps(
        [{"i": i, "start": e["start"], "end": e["end"], "text": " ".join(e["lines"])}
         for i, e in enumerate(entries, 1)], ensure_ascii=False, indent=2), encoding="utf-8")

    # quick sanity stats
    over = sum(1 for e in entries if any(len(l) > MAX_LINE for l in e["lines"]))
    fast = sum(1 for e in entries if e["chars"] / max(e["end"] - e["start"], .01) > CPS_MAX + 1)
    print(f"Cues: {len(entries)}  | lines>{MAX_LINE}c: {over}  | >{CPS_MAX+1:.0f}CPS: {fast}")
    print(f"Wrote {SRT_OUT}, {TXT_OUT}, {QA_OUT}, {CUES_OUT}")


if __name__ == "__main__":
    main()
