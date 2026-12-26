"""Locked test set and validation set for ssds-0.3.0.

Isolation rules: the source group of an image is its Flickr photographer (venue, camera and event proxy) merged with visual near-
duplicates. A group lives in exactly one split. No photographer or near-duplicate of a test/validation image may occur in the
training data of ssds-0.2.0 or of ssds-0.3.0. The lock covers image bytes and labels, and training code refuses locked images."""
from __future__ import annotations
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import Layout
from .manifest import now, read_jsonl, write_json

LOCK = "test_lock_v3.json"


def handle(url: str | None) -> str | None:
    """Photographer key from any Flickr profile/photo URL."""
    m = re.search(r"flickr\.com/(?:people|photos)/([^/]+)", url or "")
    return m.group(1).lower() if m else None


def near(a_ids, A, b_ids, B, thr: float) -> list[tuple[str, str, float]]:
    """Pairs with SigLIP cosine >= thr (chunked, CPU)."""
    out, B = [], B.astype(np.float32)
    for s in range(0, len(A), 512):
        M = A[s:s + 512].astype(np.float32) @ B.T
        for i, j in zip(*np.nonzero(M >= thr)):
            if a_ids[s + i] != b_ids[j]:
                out.append((a_ids[s + i], b_ids[j], float(M[i, j])))
    return out


def new_records(lay: Layout) -> dict[str, dict]:
    """Every licence-verified CommonCatalog image with its search situation, framing tags and photographer."""
    md = lay.path("raw") / "commoncatalog_cc_by" / "metadata"
    sel = {}
    for p in sorted(md.glob("selection_*.jsonl")):
        sel.update({r["photo_id"]: r for r in read_jsonl(p)})
    fr = {r["id"]: r for r in read_jsonl(lay.root / "v3" / "framing_new.jsonl")}
    out = {}
    for r in read_jsonl(md / "licence_checks.jsonl"):
        sid = f"commoncatalog_cc_by:{r['photo_id']}"
        if r["result"] == "ok" and sid in fr:
            s = sel[r["photo_id"]]
            out[sid] = {"id": sid, "path": r["path"], "sha256": r["sha256"], "author": handle(r["author_url"]) or r["author"], "picked_for": s["picked_for"],
                        "situations": s["situations"], "framing": fr[sid]["framing"], "angle": fr[sid]["angle"], "angle_p": fr[sid]["angle_p"],
                        "caption_score": s["caption_score"], "width": r["width"], "height": r["height"], "difficulty": r.get("difficulty", [])}
    return out


def old_train(lay: Layout) -> tuple[set[str], set[str]]:
    """(sample ids, photographer handles) of the ssds-0.2.0 training split."""
    man = [json.loads(l) for l in (lay.path("releases") / "ssds-0.2.0" / "split_manifest.jsonl").read_text().splitlines()]
    ids = {m["sample_id"] for m in man if m["split"] == "train"}
    au = {handle(s["attribution"].get("author_profile")) for s in read_jsonl(lay.path("processed") / "samples.jsonl")
          if s["sample_id"] in ids and s["source"] == "openimages_v7"}
    return ids, au - {None}


def candidates(lay: Layout, per_author: int = 2, cos: float = 0.92) -> list[dict]:
    """New images eligible for test/validation: unseen photographer, no near-duplicate in the old pool, dining framing."""
    rec = new_records(lay)
    _, au = old_train(lay)
    z, y = np.load(lay.root / "v3" / "siglip_new.npz"), np.load(lay.root / "v3" / "siglip.npz")
    ids = z["ids"].tolist()
    bad = {a for a, _, _ in near(ids, z["emb"], y["ids"].tolist(), y["emb"], cos)}
    good = [r for r in rec.values() if r["author"] not in au and r["id"] not in bad
            and r["framing"] in ("wide_dining", "table_group", "service", "bar_counter", "table_top", "event")]
    rank = {"high_angle": 0, "cleaning": 0, "dirty_table": 1, "booth": 1, "hall": 1, "empty_room": 2, "crowded": 2, "low_light": 2, "staff_near_tables": 2, "counter": 3, "terrace": 3, "general": 3}
    good.sort(key=lambda r: (-(r["angle"] == "high") - (r["framing"] == "wide_dining"), rank[r["picked_for"]], hashlib.sha256(r["id"].encode()).hexdigest()))
    n, out = defaultdict(int), []
    for r in good:
        if n[r["author"]] < per_author:
            n[r["author"]] += 1
            out.append(r)
    return out


def groups(records: list[dict], emb_ids: list[str], emb, cos: float = 0.92) -> dict[str, str]:
    """Source group of every image: photographer, merged when two photographers have visually near-identical images."""
    root: dict[str, str] = {}

    def f(a):
        while root.setdefault(a, a) != a:
            a = root[a]
        return a
    au = {r["id"]: "flickr:" + r["author"] for r in records}
    keep = [i for i, k in enumerate(emb_ids) if k in au]
    ids, E = [emb_ids[i] for i in keep], emb[keep]
    for a, b, _ in near(ids, E, ids, E, cos):
        x, y = f(au[a]), f(au[b])
        if x != y:
            root[max(x, y)] = min(x, y)
    return {k: f(v) for k, v in au.items()}


def choose(cands: list[dict], grp: dict[str, str], n_test: int, n_val: int, wide_share: float = 2 / 3, seed: str = "ssds-0.3.0") -> dict[str, str]:
    """Deterministic group-wise assignment. Two strata (room views, people/table views) keep the same mix in test and validation."""
    def h(x):
        return hashlib.sha256(f"{seed}:{x}".encode()).hexdigest()
    room = {r["id"]: r["framing"] == "wide_dining" or r["angle"] in ("high", "top_down") for r in cands}
    want = {("test", True): round(n_test * wide_share), ("test", False): n_test - round(n_test * wide_share), ("val", True): round(n_val * wide_share), ("val", False): n_val - round(n_val * wide_share)}
    by, out = defaultdict(list), {}
    for r in cands:
        by[grp[r["id"]]].append(r["id"])
    for g in sorted(by, key=h):
        need = [(want[(s, room[i])] / (n_test if s == "test" else n_val), s, i) for i in by[g] for s in ("test", "val") if want[(s, room[i])] > 0]
        if not need:
            continue
        s = max(need)[1]
        for i in by[g]:
            if want[(s, room[i])] > 0:
                want[(s, room[i])] -= 1
                out[i] = s
    return out


# ------------------------------------------------------------------------------------------------ lock
def _digest(images: dict[str, str], labels_sha: str) -> str:
    return hashlib.sha256(("\n".join(f"{k} {v}" for k, v in sorted(images.items())) + "\n" + labels_sha).encode()).hexdigest()


def lock(lay: Layout, truth: Path) -> dict:
    """Freeze the test set: image bytes, label file and ids. Refuses to overwrite an existing lock."""
    from .manifest import sha256_file
    p = lay.path("manifests") / LOCK
    if p.exists():
        raise FileExistsError("the test set is already locked")
    rows = list(read_jsonl(truth))
    images = {r["sample_id"]: sha256_file(lay.root / r["path"]) for r in rows}
    lab = sha256_file(truth)
    doc = {"name": "taventra_test_v3", "locked_at": now(), "n": len(rows), "labels": str(truth.relative_to(lay.root)), "labels_sha256": lab, "images": images,
           "groups": sorted({r["group"] for r in rows}), "lock_sha256": _digest(images, lab),
           "rules": ["never used for training, tuning, threshold choice, data selection or pseudo-labelling", "opened once, for the final old/new comparison"]}
    write_json(p, doc)
    return {k: doc[k] for k in ("n", "lock_sha256", "labels_sha256")}


def verify(lay: Layout, files: bool = True) -> dict:
    from .manifest import sha256_file
    d = json.loads((lay.path("manifests") / LOCK).read_text())
    if d["lock_sha256"] != _digest(d["images"], d["labels_sha256"]):
        raise RuntimeError("test lock manifest was modified")
    if files:
        if sha256_file(lay.root / d["labels"]) != d["labels_sha256"]:
            raise RuntimeError("locked test labels were modified")
        for r in read_jsonl(lay.root / d["labels"]):
            if sha256_file(lay.root / r["path"]) != d["images"][r["sample_id"]]:
                raise RuntimeError(f"locked test image changed: {r['sample_id']}")
    return d


def guard(lay: Layout, rows: list[dict]) -> None:
    """Refuse any training/tuning/pseudo-label table that contains a locked image, its photographer group or its bytes."""
    p = lay.path("manifests") / LOCK
    if not p.exists():
        return
    d = verify(lay, files=False)
    ids, sha, grp = set(d["images"]), set(d["images"].values()), set(d["groups"])
    hit = [r["sample_id"] for r in rows if r["sample_id"] in ids or r.get("sha256") in sha or r.get("group") in grp]
    if hit:
        raise PermissionError(f"{len(hit)} rows belong to the locked test set, e.g. {hit[:3]}")
