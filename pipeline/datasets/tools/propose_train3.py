"""Proposals for training images, best sources first: MEVA training cameras, new dining photos, then old dining photos that need relabelling.
Evaluation images can never enter (pool3 isolates them; the lock guard is checked again here)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, evalset3 as V, meva3 as M, pool3 as P, propose3 as Q  # noqa: E402

lay = C.layout(C.load())
new, n1 = P.new_pool(lay)
old, n2 = P.old_real(lay)
rank = {"wide_dining": 0, "table_group": 1, "service": 1, "bar_counter": 2, "event": 2, "table_top": 3}
new.sort(key=lambda r: (rank[r["framing"]] - 2 * (r["angle"] == "high"), r["id"]))
rows = [{"sample_id": "meva:" + r["clip"][:-8], "path": r["path"], "sha256": r["sha256"], "width": r["width"], "height": r["height"], "group": "meva:" + r["camera"], "framing": "cctv", "part": "meva",
         "objects": [], "coverage": {}, "origin": "real"} for r in map(json.loads, open(lay.root / "raw/meva/metadata/stills.jsonl")) if r["result"] == "ok" and r["camera"] in M.TRAIN_CAMERAS]
rows += [{"sample_id": r["id"], "path": r["path"], "sha256": r["sha256"], "width": r["width"], "height": r["height"], "group": r["group"], "framing": r["framing"], "angle": r["angle"],
          "picked_for": r["picked_for"], "part": "commoncatalog", "objects": [], "coverage": {}, "origin": "real"} for r in new]
rows += sorted(old, key=lambda r: (rank.get(r["framing"], 9), r["sample_id"]))
V.guard(lay, rows)
(lay.root / "v3/train_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
(lay.root / "reports/v3_train_pool.json").write_text(json.dumps({"new": n1, "old_real": n2, "rows": len(rows)}, indent=1))
print(len(rows), n1, n2, flush=True)
todo = [r for r in rows if r["part"] in ("meva", "commoncatalog") or (r["framing"] in rank and r.get("decision") == "relabel")]
print("to propose", len(todo), flush=True)
print(Q.run([(r["sample_id"], lay.root / r["path"]) for r in todo], lay.root / "v3/proposals_train.jsonl", lay.root / "models/hf/hub"))
