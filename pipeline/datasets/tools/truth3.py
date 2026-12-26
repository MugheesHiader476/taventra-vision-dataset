"""Collect finished review batches into data/v3/truth/{val,test,cctv}.jsonl. A set is written only when every selected image is settled
(reviewed or found unusable); --partial prints progress and writes nothing."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, evalset3 as V, review3 as R  # noqa: E402

lay = C.layout(C.load())
v = lay.root / "v3"
rd = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]  # noqa: E731
sel = {r["key"]: r for r in rd(v / "eval_selection.jsonl")}
files = [(v / "review_pilot/items.jsonl", v / "answers/pilot/truth.jsonl")] + [(d / "items.jsonl", v / f"answers/eval/{d.name}_truth.jsonl") for d in sorted((v / "review_eval").glob("b*"))]
truth, settled = {}, set()
for items, t in files:
    if t.exists():
        settled |= {r["key"] for r in rd(items)}
        truth.update({r["key"]: dict(r, split=sel[r["key"]]["split"], group=sel[r["key"]]["group"], sha256=sel[r["key"]]["sha256"]) for r in rd(t)})
for s in ("val", "test", "cctv"):
    want = {k for k, r in sel.items() if r["split"] == s}
    rows = [truth[k] for k in sorted(want) if k in truth]
    n = Counter(o["class"] for r in rows for o in r["objects"])
    st = Counter(o["state"] for r in rows for o in r["objects"] if "state" in o)
    print(s, f"{len(want & settled)}/{len(want)} settled, {len(rows)} usable, {sum(n.values())} objects", dict(n.most_common()), dict(st))
    p = v / "truth" / f"{s}.jsonl"
    if want <= settled and "--partial" not in sys.argv:
        if s != "val" and (lay.path("manifests") / V.LOCK).exists():
            print("  locked, not rewritten")
            continue
        p.parent.mkdir(exist_ok=True)
        R.atomic_write(p, "".join(json.dumps(r) + "\n" for r in rows))
