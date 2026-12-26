"""Render review batches for every evaluation image that has proposals:  review_batches.py [batch size]
Batches are fixed by key order (data/v3/review_eval/bNN); existing batches are never touched. The 10 pilot images are already reviewed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, review3 as R  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
v = C.layout(C.load()).root / "v3"
rows = [json.loads(x) for x in open(v / "eval_selection.jsonl")]
pilot = {json.loads(x)["key"] for x in open(v / "review_pilot/items.jsonl")}
rows = [r for r in rows if r["key"] not in pilot]
prop = {r["id"]: r["objects"] for r in map(json.loads, open(v / "proposals_eval.jsonl"))}
for i in range(0, len(rows), n):
    part, d = rows[i:i + n], v / f"review_eval/b{i // n + 1:02d}"
    if (d / "items.jsonl").exists() or not all(r["id"] in prop for r in part):
        continue
    print(d.name, " ".join(r["key"] for r in part), R.build(part, prop, v.parent, d))
