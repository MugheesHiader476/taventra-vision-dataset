"""Run comparison trainings: run_train3.py <arm> [seed ...]. Reads data/v3/tables/<arm>.jsonl, writes data/v3/runs/<arm>_s<seed>/ (resumable)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, train3 as T  # noqa: E402

cfg = C.load()
lay, t = C.layout(cfg), cfg["train3"]
arm, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]] or t["seeds"]
for s in seeds:
    r = T.train(lay.root / "v3" / "tables" / f"{arm}.jsonl", lay.root, lay.root / "v3" / "runs" / f"{arm}_s{s}", lay.root / "models/hf/hub", seed=s,
                **{k: t[k] for k in ("steps", "size", "batch", "accum", "lr", "lr_backbone")})
    print(json.dumps(r), flush=True)
