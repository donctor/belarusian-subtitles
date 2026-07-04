#!/usr/bin/env python3
"""Replace the looped segments in whisper_raw227.json (start in [B_LO,B_HI))
with the clean re-transcribed window segments. Backs up the original first."""
import json
import shutil
from pathlib import Path

RAW = "whisper_raw227.json"
WIN = "whisper_window227.json"
B_LO, B_HI = 1145.3, 1432.0   # looped span to excise (real content resumes ~1432)

raw = json.loads(Path(RAW).read_text(encoding="utf-8"))
win = json.loads(Path(WIN).read_text(encoding="utf-8"))

before = len(raw["segments"])
kept = [s for s in raw["segments"] if not (B_LO <= s["start"] < B_HI)]
ins = [s for s in win["segments"] if B_LO <= s["start"] < B_HI]
dropped = before - len(kept)

merged = sorted(kept + ins, key=lambda s: s["start"])
shutil.copy(RAW, RAW + ".orig")
raw["segments"] = merged
Path(RAW).write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Dropped {dropped} looped segments, inserted {len(ins)} window segments. "
      f"{before} -> {len(merged)} total. Backup: {RAW}.orig")
