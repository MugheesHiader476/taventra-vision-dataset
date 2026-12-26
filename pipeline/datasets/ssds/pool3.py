"""Candidate training pool for ssds-0.3.0: everything that is isolated from the test, validation and CCTV evaluation images."""
from __future__ import annotations
import json
from collections import Counter

import numpy as np

from .config import Layout
from .evalset3 import groups, handle, near, new_records
from .manifest import read_jsonl

DINING = ("wide_dining", "table_group", "service", "bar_counter", "table_top", "event")


def evaluation_groups(lay: Layout) -> tuple[set[str], set[str]]:
    rows = list(read_jsonl(lay.root / "v3" / "eval_selection.jsonl"))
    return {r["id"] for r in rows}, {r["group"] for r in rows}


def new_pool(lay: Layout, cos: float = 0.92) -> tuple[list[dict], dict]:
    """New real images for training: not an evaluation image, photographer or look-alike; one image per near-duplicate cluster."""
    rec = new_records(lay)
    z = np.load(lay.root / "v3" / "siglip_new.npz")
    ids, E = z["ids"].tolist(), z["emb"]
    ev, evg = evaluation_groups(lay)
    grp = groups(list(rec.values()), ids, E, cos)
    # groups are recomputed with the later batches, so compare photographers as well as merged groups
    eva = {rec[i]["author"] for i in ev if i in rec} | {g.split(":", 1)[1] for g in evg if g.startswith("flickr:")}
    evm = {grp[i] for i in ev if i in grp}
    n, keep = Counter(), []
    for i, r in rec.items():
        why = "evaluation" if i in ev else "evaluation_photographer" if r["author"] in eva else "evaluation_group" if grp[i] in evm else "not_dining" if r["framing"] not in DINING else None
        n[why or "kept"] += 1
        if why is None:
            keep.append(dict(r, group=grp[i]))
    pos = {k: j for j, k in enumerate(ids)}
    order = sorted(keep, key=lambda r: (-r["caption_score"], r["id"]))
    M = E[[pos[r["id"]] for r in order]].astype(np.float32)
    dup = set()
    for a, b, _ in near([r["id"] for r in order], M, [r["id"] for r in order], M, 0.95):
        if a not in dup and b not in dup:
            dup.add(max(a, b))
    n["near_duplicate_of_kept"] = len(dup)
    n["kept"] -= len(dup)
    return [r for r in order if r["id"] not in dup], dict(n)


def old_real(lay: Layout, cos: float = 0.92) -> tuple[list[dict], dict]:
    """Real ssds-0.2.0 train images that the audit keeps or relabels and that are isolated from the evaluation images."""
    ev, evg = evaluation_groups(lay)
    y, z = np.load(lay.root / "v3" / "siglip.npz"), np.load(lay.root / "v3" / "siglip_new.npz")
    zi = z["ids"].tolist()
    sel = [j for j, k in enumerate(zi) if k in ev]
    look = {b for _, b, _ in near([zi[j] for j in sel], z["emb"][sel], y["ids"].tolist(), y["emb"], cos)}
    au = {s["sample_id"]: handle(s["attribution"].get("author_profile")) for s in read_jsonl(lay.path("processed") / "samples.jsonl")}
    audit = {r["sample_id"]: r for r in read_jsonl(lay.root / "v3" / "audit_existing.jsonl")}
    out, n = [], Counter()
    for r in map(json.loads, open(lay.root / "v3" / "tables" / "old_020.jsonl", encoding="utf-8")):
        a = audit.get(r["sample_id"], {})
        why = "synthetic" if r["origin"] == "synthetic" else "evaluation_photographer" if f"flickr:{au.get(r['sample_id'])}" in evg else "evaluation_lookalike" if r["sample_id"] in look \
            else "audit_drop" if a.get("decision") == "drop" else None
        n[why or "kept"] += 1
        if why is None:
            h = au.get(r["sample_id"])
            out.append(dict(r, group=f"flickr:{h}" if h else r["sample_id"], framing=a.get("framing"), decision=a.get("decision")))
    return out, dict(n)
