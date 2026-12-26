"""Check a reviewer's answer file:  review_answers.py <review folder> <answers.jsonl> <key> [<key> ...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import review3 as R  # noqa: E402

d, a, keys = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
recs = {r["key"]: r for r in map(json.loads, open(d / "items.jsonl"))}
got, bad = {}, []
for i, line in enumerate(open(a, encoding="utf-8"), 1):
    if line.strip():
        try:
            x = json.loads(line)
            got[x["image"]] = x
        except (json.JSONDecodeError, KeyError) as e:
            bad.append(f"line {i}: {e!r}")
for k in keys:
    bad += [f"{k}: {m}" for m in (R.problems(recs[k], got[k]) if k in got else ["no answer"])]
print("\n".join(bad) or f"OK: {len(keys)} images valid")
