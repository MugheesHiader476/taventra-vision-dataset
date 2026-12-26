"""Audit of the data held before ssds-0.3.0. Measures content, labels, duplicates and detector disagreement for every image and
marks it keep / relabel / drop. Framing and angle are zero-shot tags (frame3), so scene figures are estimates; the decision and
its reasons are stored per image."""
from __future__ import annotations
import json
from collections import Counter, defaultdict

from .config import Layout
from .manifest import now, read_jsonl, write_json
from .metrics import iou

SCENE = {"wide_dining", "table_group", "bar_counter", "service", "table_top"}
OFF_TOPIC = {"exterior", "other", "portrait"}
FURNITURE = ("dining_table", "chair", "booth", "bench", "sofa", "counter")


def _size(b) -> str:
    a = b[2] * b[3]
    return "small" if a < 32 ** 2 else "medium" if a < 96 ** 2 else "large"


def audit_existing(lay: Layout, hi: float = 0.6) -> dict:
    refs = {}
    for f in sorted(lay.path("normalized").glob("*.jsonl")):
        if not f.name.startswith("overlay_"):
            refs.update({r["sample_id"]: r for r in read_jsonl(f)})
    det = {}
    for f in ("rtdetr.jsonl", "rtdetr_openimages.jsonl"):
        det.update({r["sample_id"]: r["objects"] for r in read_jsonl(lay.path("candidates") / f)})
    fr = {r["id"]: r for r in read_jsonl(lay.root / "v3" / "framing.jsonl")}
    dup = json.loads((lay.path("manifests") / "duplicate_groups.json").read_text())
    near = {p["b"] for p in dup["near_pairs"]}
    split = json.loads((lay.path("manifests") / "split.json").read_text())["split_of"]
    C = defaultdict(Counter)
    rows = []
    for s in read_jsonl(lay.path("processed") / "samples.jsonl"):
        sid, src = s["sample_id"], "coco" if s["source"].startswith("coco") else "openimages"
        r = refs.get(sid)
        if s["status"] != "ok" or r is None:
            C[src]["corrupt_or_unlabelled"] += 1
            rows.append({"sample_id": sid, "source": src, "decision": "drop", "reasons": ["corrupt_or_no_label_record"]})
            continue
        objs = [o for o in r["objects"] if not o.get("iscrowd")]
        d = [o for o in det.get(sid, []) if o["score"] >= 0.15]
        cls = Counter(o["class"] for o in objs)
        n_person = cls["person"]
        occl = sum(1 for i, a in enumerate(objs) if a["class"] == "person" for b in objs[i + 1:] if b["class"] == "person" and iou(a["bbox"], b["bbox"]) > 0.3)
        unsupported = [o for o in objs if o["bbox"][2] * o["bbox"][3] >= 48 ** 2 and o["class"] in ("person", "chair", "dining_table")
                       and not any(iou(o["bbox"], q["bbox"]) >= 0.3 for q in d)]
        missing = [q for q in d if q["score"] >= hi and q["class"] in ("person", "chair", "dining_table", "sofa", "bench", "cup", "glass", "bottle", "bowl")
                   and not any(o["class"] == q["class"] and iou(o["bbox"], q["bbox"]) >= 0.4 for o in r["objects"])]
        f = fr.get(sid, {"framing": "other", "angle": "eye"})
        unknown = [c for c in ("person", *FURNITURE) if r["coverage"].get(c, "unknown") == "unknown"]
        has_seating = bool(cls["dining_table"] or any(q["class"] == "dining_table" and q["score"] > 0.4 for q in d))
        if f["framing"] in OFF_TOPIC and not has_seating:
            dec, why = "drop", [f"off_topic:{f['framing']}"]
        elif not has_seating and not (n_person and cls["chair"]):
            dec, why = "drop", ["no_table_or_seated_context"]
        elif f["framing"] in SCENE | {"event", "domestic"}:
            dec, why = "relabel", ["dining_scene_with_unlabelled_classes:" + ",".join(unknown)] if unknown else ["dining_scene"]
            if not unknown and not missing and not unsupported:
                dec = "keep"
        elif f["framing"] == "food_closeup":
            dec, why = ("keep", ["tableware_or_food_closeup"]) if src == "coco" or len(objs) >= 3 else ("drop", ["closeup_with_few_labels"])
        else:
            dec, why = "relabel", [f"context:{f['framing']}"]
        if sid in near:
            dec, why = "drop", why + ["near_duplicate"]
        if len(missing) >= 3:
            why.append(f"likely_missing_boxes:{len(missing)}")
        if unsupported:
            why.append(f"box_without_detector_support:{len(unsupported)}")
        c = C[src]
        c["images"] += 1
        for k, v in (("decision", dec), ("framing", f["framing"]), ("angle", f["angle"]), ("split", split.get(sid, "excluded"))):
            c[f"{k}={v}"] += 1
        for t in s.get("difficulty") or ["none"]:
            c[f"lighting_quality={t}"] += 1
        c["crowded(>=10 persons)"] += n_person >= 10
        c["images_with_overlapping_persons"] += occl > 0
        c["images_with_restaurant_scene_label"] += bool(s.get("scene_source_labels"))
        c["images_likely_missing_boxes"] += bool(missing)
        c["missing_box_candidates"] += len(missing)
        c["images_with_unsupported_boxes"] += bool(unsupported)
        for o in objs:
            C[f"{src}_class"][o["class"]] += 1
            C[f"{src}_size"][_size(o["bbox"])] += 1
        for k in unknown:
            C[f"{src}_unknown_coverage"][k] += 1
        for q in missing:
            C[f"{src}_missing_by_class"][q["class"]] += 1
        rows.append({"sample_id": sid, "source": src, "decision": dec, "reasons": why, "framing": f["framing"], "angle": f["angle"],
                     "persons": n_person, "missing_candidates": len(missing), "unsupported_boxes": len(unsupported), "old_split": split.get(sid)})
    for v in ("images", "images_v3"):
        for s in read_jsonl(lay.path("synthetic") / v / "samples.jsonl"):
            C["synthetic"][v] += 1
            rows.append({"sample_id": s["sample_id"], "source": f"synthetic/{v}", "decision": "drop" if v == "images_v3" else "undecided_until_ablation",
                         "reasons": ["procedural blocks, no texture, unrealistic people"]})
    from .manifest import atomic_write
    atomic_write(lay.root / "v3" / "audit_existing.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    out = {"at": now(), "summary": {k: dict(v.most_common()) for k, v in C.items()}, "exact_duplicates": len(dup["exact_duplicates"]), "near_duplicate_pairs": len(dup["near_pairs"]),
           "decision_totals": dict(Counter(r["decision"] for r in rows)),
           "caveats": ["framing/angle are SigLIP zero-shot estimates", "missing/unsupported counts compare source labels with RT-DETR r50 (0.6 / 0.15 score); they are suspicions, not verified errors"]}
    write_json(lay.path("reports") / "v3_audit_existing.json", out)
    return out
