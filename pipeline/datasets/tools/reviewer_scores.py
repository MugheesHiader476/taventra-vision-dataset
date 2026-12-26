"""How close was each reviewer to the settled labels? One line per reviewer code; needs bNN_truth.jsonl."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, eval3 as E, review3 as R  # noqa: E402

v = C.layout(C.load()).root / "v3"
rd = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]  # noqa: E731
for t in sorted((v / "answers/eval").glob("b*_truth.jsonl")):
    b = t.name[:3]
    rec, truth = {r["key"]: r for r in rd(v / f"review_eval/{b}/items.jsonl")}, rd(t)
    ident = {r["key"]: r["sample_id"] for r in truth}
    for side in "KM":
        lab = [{"sample_id": ident[a["image"]], "objects": list(R.final_objects(rec[a["image"]], a).values()), "incomplete": a.get("incomplete", [])}
               for a in rd(v / f"answers/eval/{b}{side}.jsonl") if a["image"] in ident and a["usable"]]
        r = E.label_agreement(lab, truth)
        print(b + side, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if not isinstance(x, (dict, list))}, {k: round(x, 3) for k, x in (r.get("all") or r.get("total") or {}).items() if isinstance(x, float)})
