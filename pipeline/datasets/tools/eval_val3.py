"""Score training runs on the VALIDATION set:  eval_val3.py <run> [<run> ...]    then  eval_val3.py --compare <new arm> <old arm>
Predictions, matches and chosen score thresholds are cached per run. The locked test set is not reachable from here."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, eval3 as E  # noqa: E402

lay = C.layout(C.load())
v = lay.root / "v3"
truth = E.load_truth(v / "truth/val.jsonl")
key = str((v / "truth/val.jsonl").stat().st_mtime_ns)


def run(name):
    d = v / "runs" / name
    c = d / "val_eval.pkl"
    if c.exists():
        x = pickle.loads(c.read_bytes())                    # written by this script only
        if x["key"] == key:
            return x["ev"]
    p = d / "val_pred.json"
    if p.exists() and p.stat().st_mtime_ns > int(key):
        pred = json.loads(p.read_text())
    else:
        pred = E.predict(d / "model", truth, lay.root)
        p.write_text(json.dumps(pred))
    ev = E.evaluate(truth, pred)
    c.write_bytes(pickle.dumps({"key": key, "ev": ev}))
    s = E.summary(ev)
    (d / "val_summary.json").write_text(json.dumps(s, indent=1))
    return ev


a = sys.argv[1:]
if a[0] == "--compare":
    arm = lambda n: [run(d.name) for d in sorted((v / "runs").glob(f"{n}_s*")) if (d / "done.json").exists()]  # noqa: E731
    new, old = arm(a[1]), arm(a[2])
    n = truth and {c: int(m["npos"].sum()) for c, m in new[0]["match"].items()}
    cl = [c for c, k in n.items() if k >= 15]
    r = E.compare(new, old, cl, len(truth))
    for k, x in r.items():
        if np.isfinite(x["diff"]):
            print(f"{k:34s} n={n.get(k.split('/')[-1], ''):>5} {a[1]} {x['new']:.3f}  {a[2]} {x['old']:.3f}  diff {x['diff']:+.3f} [{x['diff_ci'][0]:+.3f}, {x['diff_ci'][1]:+.3f}]")
    out = lay.root / f"reports/v3_val_{a[1]}_vs_{a[2]}.json"
    out.write_text(json.dumps({"seeds": [len(new), len(old)], "macro_classes": cl, "results": r}, indent=1))
else:
    for name in a:
        s = E.summary(run(name))
        print(name, {k: round(x, 3) for k, x in s.items() if k.startswith("AP50/") and np.isfinite(x)}, {k: round(x, 3) for k, x in s.items() if "/" not in k})
