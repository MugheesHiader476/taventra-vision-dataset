"""Training labels from open-vocabulary proposals, with honest coverage.

Per class two score thresholds are calibrated on the reviewed VALIDATION set only (never on the locked test set):
  hi = lowest score at which at least `precision` of the proposals are right; boxes at or above it become labels (`ai_pseudo`);
  lo = score below which almost only wrong boxes remain. A box between lo and hi is uncertain: the class is then marked `unknown` in
       that image, so training uses its sure boxes but never punishes a detection of the class there.
Human boxes from the source always win; pseudo boxes only add what the source did not label."""
from __future__ import annotations

import numpy as np

from . import eval3, ontology
from .metrics import iou
from .review3 import initial

LO_FLOOR = 0.15


def dedup(objects: list[dict]) -> list[dict]:
    """Same duplicate suppression as shown to reviewers, but without its score thresholds."""
    return initial(objects, show={c: LO_FLOOR for c in ontology.classes()})


def calibrate(truth: list[dict], proposals: dict[str, list[dict]], precision: float = 0.9, miss: float = 0.05, floor: float = 0.25, cap: float = 0.7) -> dict[str, dict]:
    """Per class {hi, lo, n, precision_at_hi, recall_at_hi}. Classes with fewer than 15 reviewed objects get the cautious cap."""
    preds = {k: dedup(v) for k, v in proposals.items()}
    out = {}
    for c in ontology.classes():
        m = eval3.match(truth, preds, c)
        n = int(m["npos"].sum())
        use = m["t"][:, 0] >= 0 if len(m["s"]) else np.zeros(0, bool)
        s, t = m["s"][use], m["t"][use, 0]
        o = np.argsort(-s, kind="stable")
        s, t = s[o], t[o]
        hi, p_hi, r_hi = cap, None, None
        found = float(t.sum() / n) if n >= 15 else None              # share of the reviewed objects that have any proposal at all
        if n >= 15 and len(s):
            p = np.cumsum(t) / np.arange(1, len(t) + 1)
            last = np.append(s[1:] < s[:-1], True)                    # only the end of a run of equal scores is a real threshold
            ok = np.nonzero((p >= precision) & (s >= floor) & last)[0]
            hi = float(np.clip(s[ok[-1]], floor, cap)) if len(ok) else cap
            k = s >= hi
            p_hi, r_hi = (float(t[k].mean()) if k.any() else None), float(t[k].sum() / n)
            hits = np.sort(s[t == 1])
            lo = float(hits[int(len(hits) * miss)]) if len(hits) else LO_FLOOR       # 95 % of findable objects score above lo
        else:
            lo = LO_FLOOR
        out[c] = {"hi": round(hi, 3), "lo": round(min(max(lo, LO_FLOOR), hi), 3), "n": n, "precision_at_hi": p_hi, "recall_at_hi": r_hi, "found": found}
    return out


def label(row: dict, proposals: list[dict] | None, thr: dict[str, dict], min_found: float = 0.0) -> dict:
    """Training row = source row (human boxes and coverage, may be empty) completed with calibrated pseudo boxes.
    Without proposals (None) the row is returned as it is: classes the source did not label stay unknown.
    min_found: a class of which the proposals find a smaller share of the reviewed objects is never called complete in an image that
    shows it; it only counts as background where nothing at all was proposed."""
    if proposals is None:
        return dict(row, coverage={c: row.get("coverage", {}).get(c, "unknown") for c in ontology.classes()})
    human, cov = [o for o in row.get("objects", [])], dict(row.get("coverage", {}))
    objs, state = list(human), {}
    known = {c for c, v in cov.items() if v in ("exhaustive", "absent")}
    for o in dedup(proposals):
        c = o["class"]
        if c in known:
            continue
        same = [h for h in human if not h.get("iscrowd") and iou(h["bbox"], o["bbox"]) > 0.6]
        if same:                                                     # already boxed by a person, possibly under a neighbouring class
            continue
        if o["score"] >= thr[c]["hi"]:
            objs.append({"class": c, "bbox": o["bbox"], "provenance": "ai_pseudo", "score": o["score"]})
            if (thr[c].get("found") or 0.0) < min_found:
                state[c] = "unknown"
        elif o["score"] >= thr[c]["lo"]:
            state[c] = "unknown"
    out = {c: cov[c] if c in known else state.get(c, "exhaustive") for c in ontology.classes()}
    return dict(row, objects=objs, coverage=out)
