"""Honest label-quality check: a random subset of the test images is labelled again from the bare picture, without model proposals.
  blind_eval3.py build            pick the images (fixed seed) and render data/v3/review_blind/n01, n02
  blind_eval3.py score            compare the final labels with the settled blind labels (answers/blind/nNN_truth.jsonl)
Measures labels only; it never touches a trained model."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, eval3 as E, review3 as R  # noqa: E402

N, SEED, SIZE = 24, "blind-v3", 12
lay = C.layout(C.load())
v = lay.root / "v3"
rd = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]  # noqa: E731
if sys.argv[1:] == ["build"]:
    pilot = {r["key"] for r in rd(v / "review_pilot/items.jsonl")}      # the guide was written on these, so they would flatter the result
    rows = sorted((r for r in rd(v / "eval_selection.jsonl") if r["split"] == "test" and r["key"] not in pilot), key=lambda r: r["key"])
    pick = sorted(random.Random(SEED).sample(rows, N), key=lambda r: r["key"])
    (v / "answers/blind").mkdir(parents=True, exist_ok=True)
    for i in range(0, N, SIZE):
        d, part = v / f"review_blind/n{i // SIZE + 1:02d}", pick[i:i + SIZE]
        if not (d / "items.jsonl").exists():
            R.build(part, {r["id"]: [] for r in part}, lay.root, d, blind=True)
        print(d, " ".join(r["key"] for r in part))
elif sys.argv[1:] == ["score"]:
    ref = [r for p in sorted((v / "answers/blind").glob("n*_truth.jsonl")) for r in rd(p)]
    ids = {r["sample_id"] for r in ref}
    lab = [r for p in sorted((v / "answers/eval").glob("b*_truth.jsonl")) for r in rd(p) if r["sample_id"] in ids]
    res = E.label_agreement(lab, ref)
    (lay.root / "reports/v3_label_quality.json").write_text(json.dumps({"images": len(lab), "blind_images": len(ref), "seed": SEED, "result": res}, indent=1))
    print(len(lab), "of", len(ref), "blind images have final labels")
    print(json.dumps(res, indent=1))
else:
    sys.exit(__doc__)
