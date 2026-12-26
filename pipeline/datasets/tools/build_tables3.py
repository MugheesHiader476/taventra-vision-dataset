"""Training tables for the comparison:  build_tables3.py <arm> [--parts meva,commoncatalog,real,openimages] [--min-found 0.85] [--synthetic N]
Thresholds come from the reviewed validation set. Balance is by sampling weight, never by copying. Writes data/v3/tables/<arm>.jsonl."""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, eval3 as E, evalset3 as V, ontology, pseudo3 as P, tables3 as T  # noqa: E402

FRAMING = {"wide_dining": 1.5, "table_group": 1.2, "service": 1.2, "cctv": 1.5, "bar_counter": 1.0, "event": 0.8, "table_top": 0.6}


def weights(rows, t=0.15, cap=3.0):
    """Repeat-factor weight for rare classes times a preference for room views like those of a fixed camera."""
    f = Counter(c for r in rows for c in {o["class"] for o in r["objects"]})
    rep = {c: min(cap, max(1.0, (t * len(rows) / f[c]) ** 0.5)) for c in f}
    for r in rows:
        w = max([rep[o["class"]] for o in r["objects"]], default=0.3)              # images without any label teach little
        r["weight"] = round(w * FRAMING.get(r.get("framing"), 0.8) * (1.5 if r.get("angle") == "high" else 1.0), 3)
    return {c: round(x, 2) for c, x in sorted(rep.items())}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("arm")
    a.add_argument("--parts", default="meva,commoncatalog,real,openimages")
    a.add_argument("--min-found", type=float, default=0.0)
    a.add_argument("--synthetic", type=int, default=0, help="number of images taken from the synthetic part of ssds-0.2.0")
    a = a.parse_args()
    lay = C.layout(C.load())
    v = lay.root / "v3"
    rd = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]  # noqa: E731
    pool = [r for r in rd(v / "train_pool.jsonl") if r["part"] in a.parts.split(",")]
    prop = {r["id"]: r["objects"] for r in rd(v / "proposals_train.jsonl")}
    thr = P.calibrate(E.load_truth(v / "truth/val.jsonl"), {r["id"]: r["objects"] for r in rd(v / "proposals_eval.jsonl")})
    (lay.root / "reports/v3_pseudo_thresholds.json").write_text(json.dumps(thr, indent=1))
    rows, waiting = [], 0
    for r in pool:
        if r["sample_id"] not in prop and r["part"] in ("meva", "commoncatalog"):
            waiting += 1
            continue
        rows.append(P.label(r, prop.get(r["sample_id"]), thr, a.min_found))
    if a.synthetic:
        syn = [r for r in rd(v / "tables/old_020.jsonl") if r["origin"] == "synthetic"]
        rows += random.Random("synthetic-v3").sample(syn, min(a.synthetic, len(syn)))
    rep = weights(rows)
    V.guard(lay, rows)
    s = T.write(rows, v / f"tables/{a.arm}.jsonl")
    cov = {c: dict(Counter(r["coverage"].get(c, "unknown") for r in rows)) for c in ontology.classes()}
    s.update(waiting_for_proposals=waiting, min_found=a.min_found, repeat_factor=rep, coverage=cov, args=vars(a))
    (lay.root / f"reports/v3_table_{a.arm}.json").write_text(json.dumps(s, indent=1))
    print({k: s[k] for k in ("images", "parts", "objects", "waiting_for_proposals")})


main()
