#!/usr/bin/env python3
"""
Belarusian post-correction: alphabet normalisation + a persistent corrections
dictionary. Applied to the corrected word stream in build_be.py, AFTER script
reconciliation, so it mainly cleans the ad-lib (Whisper) spans.

Two layers:

1. ALPHABET NORMALISATION -- the Belarusian Cyrillic alphabet has NO и, щ, ъ, and
   no Ukrainian ї/є/ґ. Whisper leaks these in. We map the unambiguous ones
   directly (ъ->', щ->шч, ї->і, є->е, ґ->г) and disambiguate и -> і or ы per word
   using the be_BY Hunspell dictionary (Belarusian uses і vs ы by position; only
   the dictionary knows which), defaulting to і when neither is a known word.

2. CORRECTIONS DICTIONARY (be_corrections.json) -- word- and phrase-level
   replacements accumulated from the user's QA edits, applied globally (every
   occurrence, not just the cue where it was first flagged). Word-level fixes keep
   the token count (so cue segmentation / RU alignment is unchanged); multi-word
   LHS entries are applied as phrase replacements on the joined cue text instead.

be_corrections.json format:
    { "words":  { "інтернет": "інтэрнет", ... },
      "phrases":{ "дзіфраганах да тэхнік": "Die Frage nach der Technik", ... } }
"""
import json
import re
import subprocess
from itertools import product
from pathlib import Path

CORR_FILE = "be_corrections.json"
_PUNCT = "«»\"'“”„…,.!?;:—–-()[]%*/’ʼ "

# Belarusian Cyrillic alphabet (lowercase) -- the ground-truth letter set.
BE_ALPHABET = set("абвгдеёжзійклмнопрстуўфхцчшыьэюя")

DIRECT = {"ъ": "'", "Ъ": "'", "ї": "і", "Ї": "І",
          "є": "е", "Є": "Е", "ґ": "г", "Ґ": "Г"}


def load_corrections(path=CORR_FILE):
    if Path(path).exists():
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d.get("words", {}), d.get("phrases", {})
    return {}, {}


def load_allowlist(path=CORR_FILE):
    """Correct words that Hunspell wrongly flags (proper names, rare terms) --
    suppressed from the QA review file."""
    if Path(path).exists():
        return set(json.loads(Path(path).read_text(encoding="utf-8")).get("keep", []))
    return set()


def _split_punct(tok):
    m = re.match(r"^([«»\"“”„'’ʼ(\[\-]*)(.*?)([»\"“”„'’ʼ)\].,!?;:…—–%\-]*)$", tok)
    return m.group(1), m.group(2), m.group(3)


def _direct(word):
    w = "".join(DIRECT.get(c, c) for c in word)
    return w.replace("щ", "шч").replace("Щ", "Шч")


def _i_candidates(core):
    slots = []
    for c in core:
        if c == "и":
            slots.append(["і", "ы"])
        elif c == "И":
            slots.append(["І", "Ы"])
        else:
            slots.append([c])
    if sum(1 for c in core if c in "иИ") > 3:      # avoid combinatorial blow-up
        return [core.replace("и", "і").replace("И", "І")]
    return ["".join(p) for p in product(*slots)]


def _hunspell_known(words):
    """Return the subset of `words` that be_BY accepts as correctly spelled."""
    words = [w for w in words if w]
    if not words:
        return set()
    proc = subprocess.run(["hunspell", "-d", "be_BY", "-l"],
                          input="\n".join(words) + "\n", capture_output=True, text=True)
    bad = set(proc.stdout.split())
    return {w for w in words if w not in bad}


def _disambiguate_i(cores):
    """cores: unique bare words containing и/И. Returns {core: chosen_core}."""
    tok_cands = {c: _i_candidates(c) for c in cores}
    known = _hunspell_known({cand for cands in tok_cands.values() for cand in cands})
    out = {}
    for c, cands in tok_cands.items():
        out[c] = next((k for k in cands if k in known),
                      c.replace("и", "і").replace("И", "І"))
    return out


def _alpha_norm(core, i_fix):
    """Alphabet-normalise a bare word: direct replacements, then и->і/ы."""
    c = _direct(core)
    if "и" in c or "И" in c:
        c = i_fix.get(c, c.replace("и", "і").replace("И", "І"))
    return c


def correct_words(words, word_corr):
    """Mutates each token's 'text': alphabet normalisation FIRST (so и/щ/ъ/ї/є are
    resolved), then dictionary corrections matched on the normalised form (with
    dict keys normalised the same way). Order matters -- applying the dict before
    normalising и would miss any entry whose token spells і as Russian и. Token
    count is preserved. Returns the number of tokens changed."""
    # disambiguate и across BOTH token cores and dict keys, in one batch
    need = set()
    for w in words:
        c = _direct(_split_punct(w["text"])[1])
        if "и" in c or "И" in c:
            need.add(c)
    for k in word_corr:
        c = _direct(k)
        if "и" in c or "И" in c:
            need.add(c)
    i_fix = _disambiguate_i(need) if need else {}

    norm_corr = {}
    for k, v in word_corr.items():
        norm_corr.setdefault(_alpha_norm(k, i_fix), v)

    # resolve chains: a fix whose OUTPUT is itself a fixable key (e.g. a partial
    # user edit інтернет->інтэрнет followed by інтэрнет->інтэрнэт) collapses to the
    # final target, so one lookup per token suffices.
    for k in list(norm_corr):
        v, seen = norm_corr[k], {k}
        for _ in range(6):
            if " " in v:
                break
            nv = _alpha_norm(v, i_fix)
            if nv in norm_corr and nv not in seen and norm_corr[nv] != v:
                seen.add(nv)
                v = norm_corr[nv]
            else:
                break
        norm_corr[k] = v

    changed = 0
    for w in words:
        lead, core, trail = _split_punct(w["text"])
        ncore = _alpha_norm(core, i_fix)
        cand = lead + norm_corr.get(ncore, ncore) + trail
        if cand != w["text"]:
            w["text"] = cand
            changed += 1
    return changed


def apply_phrases(text, phrase_corr):
    for a, b in phrase_corr.items():
        if a in text:
            text = text.replace(a, b)
    return text
