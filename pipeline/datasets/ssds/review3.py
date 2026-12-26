"""Independent agent review (provenance `agent_reviewed`, never human_verified).

1. build(): proposals -> numbered boxes, rendered overlays (furniture/people view, tableware view, clean view) per image.
2. Two agents answer each image separately (own output file, no knowledge of each other). check() validates an answer file.
3. merge(): decisions on which both agree are final; every disagreement goes to a third agent (disputes()), resolve() applies it.
Coordinates in all renders and answers are RENDER pixels (long side 1280); they are converted back to image pixels here."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ontology
from .manifest import atomic_write, read_jsonl
from .metrics import iou

LONG = 1280
MAIN = ("person", "dining_table", "chair", "booth", "bench", "sofa", "counter")
SMALL = tuple(c for c in ontology.classes() if c not in MAIN)
SHOW = {"person": 0.30, "dining_table": 0.28, "chair": 0.30, "booth": 0.28, "bench": 0.30, "sofa": 0.30, "counter": 0.30}      # shown to reviewers
SHOW_SMALL = 0.32
MIN_SIDE = 10                       # image pixels: smaller objects are outside the labelling scope (documented as ignore size)
SEATS = ("chair", "booth", "bench", "sofa")
COL = {"person": (60, 60, 255), "dining_table": (255, 160, 30), "chair": (70, 230, 70), "booth": (255, 80, 255), "bench": (30, 220, 255), "sofa": (200, 120, 255), "counter": (255, 255, 90)}
PAL = [(80, 80, 255), (90, 255, 90), (255, 170, 60), (60, 230, 255), (255, 90, 255), (255, 255, 90), (150, 200, 255), (200, 255, 180), (190, 160, 255), (255, 255, 255), (120, 180, 90)]
for _i, _c in enumerate(SMALL):
    COL[_c] = PAL[_i % len(PAL)]
STATES, POSTURES = ("occupied", "empty", "unknown"), ("seated", "standing", "walking", "other", "unknown")
VIEW = {"height": ("high", "eye", "low", "top_down"), "light": ("normal", "low", "backlit", "mixed"), "crowding": ("low", "medium", "high"),
        "occlusion": ("low", "medium", "high"), "venue": ("restaurant", "cafe", "bar", "cafeteria", "food_court", "banquet", "outdoor", "other")}


def initial(objects: list[dict], long_side: int | None = None, show=None) -> list[dict]:
    """Threshold, drop tiny boxes, and suppress duplicates across confusable classes (one physical object = one box)."""
    show = show or {}
    keep: list[dict] = []
    groups = [set(SEATS), {"cup", "glass", "bowl", "bottle"}, {"plate", "tray", "bowl", "food_container"}, {"dining_table", "counter"}, {"person"}]
    for o in sorted(objects, key=lambda d: -d["score"]):
        thr = show.get(o["class"], SHOW.get(o["class"], SHOW_SMALL))
        if o["score"] < thr or min(o["bbox"][2:]) < MIN_SIDE:
            continue
        g = next((x for x in groups if o["class"] in x), {o["class"]})
        if any((k["class"] == o["class"] or (k["class"] in g)) and iou(k["bbox"], o["bbox"]) > (0.7 if o["class"] in ("person", "chair") and k["class"] == o["class"] else 0.6) for k in keep):
            continue
        keep.append(o)
    keep.sort(key=lambda o: (MAIN + SMALL).index(o["class"]))
    return [{"n": i + 1, "class": o["class"], "bbox": o["bbox"], "score": o["score"]} for i, o in enumerate(keep)]


def _ruler(im, x0, y0, z):
    """Coordinate ticks (render pixels of the full image) along the top and left border."""
    h, w = im.shape[:2]
    for v in range((x0 // 100 + 1) * 100, x0 + int(w / z) + 1, 100):
        x = int((v - x0) * z)
        cv2.line(im, (x, 0), (x, 10), (0, 255, 255), 2)
        cv2.putText(im, str(v), (x + 2, 12), 0, 0.38, (0, 0, 0), 3); cv2.putText(im, str(v), (x + 2, 12), 0, 0.38, (0, 255, 255), 1)
    for v in range((y0 // 100 + 1) * 100, y0 + int(h / z) + 1, 100):
        y = int((v - y0) * z)
        cv2.line(im, (0, y), (10, y), (0, 255, 255), 2)
        cv2.putText(im, str(v), (0, y - 3), 0, 0.38, (0, 0, 0), 3); cv2.putText(im, str(v), (0, y - 3), 0, 0.38, (0, 255, 255), 1)
    return im


def _draw(base, objs, s, x0, y0, z):
    im = base.copy()
    used = []
    for o in sorted(objs, key=lambda o: -o["bbox"][2] * o["bbox"][3]):
        x, y, w, h = [v * s for v in o["bbox"]]
        p, q = (int((x - x0) * z), int((y - y0) * z)), (int((x + w - x0) * z), int((y + h - y0) * z))
        if q[0] < 3 or q[1] < 3 or p[0] > im.shape[1] - 3 or p[1] > im.shape[0] - 3:
            continue
        cv2.rectangle(im, p, q, COL[o["class"]], 2 if o["class"] in MAIN else 1)
        t = str(o["n"])
        (tw, th), _ = cv2.getTextSize(t, 0, 0.45, 1)
        spots = [(p[0], p[1]), (q[0] - tw - 4, p[1]), (p[0], q[1] - th - 6), (q[0] - tw - 4, q[1] - th - 6), ((p[0] + q[0] - tw) // 2, (p[1] + q[1] - th) // 2)]
        spots = [(min(max(0, a), im.shape[1] - tw - 4), min(max(0, b), im.shape[0] - th - 6)) for a, b in spots]
        a, b = min(spots, key=lambda c: sum(max(0, 26 - abs(c[0] - u)) * max(0, 14 - abs(c[1] - v)) for u, v in used))
        used.append((a, b))
        cv2.rectangle(im, (a, b), (a + tw + 4, b + th + 6), COL[o["class"]], -1)
        cv2.putText(im, t, (a + 2, b + th + 2), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return im


def _tiles(objs, s, W, H, limit, small=False):
    """One full view, or zoomed tiles when there are too many boxes to read."""
    n = len(objs)
    if n <= limit and not small:
        return [(0, 0, W, H, 1.0)]
    if small:                                                # crop to where the small objects are
        xs = [o["bbox"][0] * s for o in objs] + [(o["bbox"][0] + o["bbox"][2]) * s for o in objs]
        ys = [o["bbox"][1] * s for o in objs] + [(o["bbox"][1] + o["bbox"][3]) * s for o in objs]
        x0, x1, y0, y1 = max(0, int(min(xs)) - 25), min(W, int(max(xs)) + 25), max(0, int(min(ys)) - 25), min(H, int(max(ys)) + 25)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    k = 1 if n <= limit else 2
    out = []
    wide = (x1 - x0) >= (y1 - y0)
    for i in range(k):
        if wide:
            w = (x1 - x0) / k
            r = (max(0, int(x0 + i * w) - (30 if i else 0)), y0, min(W, int(x0 + (i + 1) * w) + (30 if i < k - 1 else 0)), y1)
        else:
            h = (y1 - y0) / k
            r = (x0, max(0, int(y0 + i * h) - (30 if i else 0)), x1, min(H, int(y0 + (i + 1) * h) + (30 if i < k - 1 else 0)))
        out.append((*r, min(3.0, LONG / max(r[2] - r[0], r[3] - r[1]))))
    return out


def build(items: list[dict], proposals: dict[str, list[dict]], root: Path, out: Path, blind: bool = False) -> dict:
    """items: [{"id","path","key"}]. Writes out/<key>/{clean,main*,small*}.jpg and out/items.jsonl."""
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for it in items:
        img = cv2.imread(str(root / it["path"]))
        h, w = img.shape[:2]
        s = LONG / max(h, w)
        W, H = round(w * s), round(h * s)
        base = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        d = out / it["key"]
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "clean.jpg"), _ruler(base.copy(), 0, 0, 1.0), [1, 88])
        files = ["clean.jpg"]
        boxes = [] if blind else initial(proposals[it["id"]])
        for name, cl, lim in (("main", MAIN, 45), ("small", SMALL, 45)):
            objs = [o for o in boxes if o["class"] in cl]
            if not objs:
                continue
            for i, (x0, y0, x1, y1, z) in enumerate(_tiles(objs, s, W, H, lim, small=name == "small")):
                crop = cv2.resize(base[y0:y1, x0:x1], None, fx=z, fy=z, interpolation=cv2.INTER_LINEAR) if z != 1 else base[y0:y1, x0:x1].copy()
                f = f"{name}{i + 1}.jpg"
                cv2.imwrite(str(d / f), _ruler(_draw(crop, objs, s, x0, y0, z), x0, y0, z), [1, 88])
                files.append(f)
        recs.append({"key": it["key"], "id": it["id"], "path": it["path"], "width": w, "height": h, "scale": s, "render": [W, H], "files": files, "boxes": boxes})
        lines = [f"{o['n']} {o['class']} {[round(v * s) for v in (o['bbox'][0], o['bbox'][1], o['bbox'][0] + o['bbox'][2], o['bbox'][1] + o['bbox'][3])]}" for o in boxes]
        (d / "boxes.txt").write_text(f"render size {W}x{H}\n" + "\n".join(lines) + "\n")
    atomic_write(out / "items.jsonl", "".join(json.dumps(r) + "\n" for r in recs))
    return {"images": len(recs), "boxes": sum(len(r["boxes"]) for r in recs)}


# ------------------------------------------------------------------------------------------------ answers
def problems(rec: dict, a: dict) -> list[str]:
    """Validation of one answer against its image record; returned messages are shown to the reviewer to fix."""
    e, W, H = [], *rec["render"]
    if a.get("usable") is False:
        return e
    if a.get("usable") is not True:
        e.append("usable must be true or false")
    ns = {o["n"]: o["class"] for o in rec["boxes"]}
    cls = ontology.classes()
    rej = set(a.get("reject", []))
    if not rej <= set(ns):
        e.append(f"reject has unknown numbers {sorted(rej - set(ns))}")
    final = {str(n): c for n, c in ns.items() if n not in rej}
    for k, c in a.get("relabel", {}).items():
        if str(k) not in final or c not in cls:
            e.append(f"bad relabel {k}:{c}")
        else:
            final[str(k)] = c

    def box_ok(b):
        return isinstance(b, list) and len(b) == 4 and -2 <= b[0] < b[2] <= W + 2 and -2 <= b[1] < b[3] <= H + 2
    for k, b in a.get("fix", {}).items():
        if str(k) not in final or not box_ok(b):
            e.append(f"bad fix {k}:{b} (need [x0,y0,x1,y1] in render pixels, x1<={W}, y1<={H})")
    for i, o in enumerate(a.get("add", [])):
        if o.get("class") not in cls or not box_ok(o.get("box")):
            e.append(f"bad add #{i + 1}: {o}")
        else:
            final[f"a{i + 1}"] = o["class"]
    people = {k for k, c in final.items() if c == "person"}
    tables = {k for k, c in final.items() if c == "dining_table"}
    seen: dict[str, str] = {}
    for p, ids in a.get("posture", {}).items():
        if p not in POSTURES:
            e.append(f"unknown posture {p}")
        for k in map(str, ids):
            if k not in people:
                e.append(f"posture {p}: {k} is not a kept person")
            elif k in seen:
                e.append(f"person {k} has two postures")
            seen[k] = p
    if people - set(seen):
        e.append(f"posture missing for persons {sorted(people - set(seen))}")
    got = {str(k) for k in a.get("tables", {})}
    if got != tables:
        e.append(f"tables must list every kept dining_table: missing {sorted(tables - got)}, extra {sorted(got - tables)}")
    owner: dict[str, str] = {}
    for k, t in a.get("tables", {}).items():
        ps = [str(p) for p in t.get("people", [])]
        if t.get("state") not in STATES:
            e.append(f"table {k}: state must be one of {STATES}")
        if (t.get("state") == "occupied") != bool(ps):
            e.append(f"table {k}: occupied needs seated people listed; empty/unknown must list none")
        for p in ps:
            if seen.get(p) != "seated":
                e.append(f"table {k}: person {p} is not seated")
            if p in owner:
                e.append(f"person {p} is assigned to two tables")
            owner[p] = k
    for k, vals in VIEW.items():
        if a.get("view", {}).get(k) not in vals:
            e.append(f"view.{k} must be one of {vals}")
    inc = a.get("incomplete", [])
    if not set(inc) <= set(cls):
        e.append(f"incomplete has unknown classes {inc}")
    return e


def check(batch_items: Path, answers: Path) -> list[str]:
    recs = {r["key"]: r for r in read_jsonl(batch_items)}
    got = {a["image"]: a for a in read_jsonl(answers)}
    out = [f"{k}: no answer" for k in recs if k not in got]
    for k, a in got.items():
        out += [f"{k}: {m}" for m in (problems(recs[k], a) if k in recs else ["image not in this batch"])]
    return out


def final_objects(rec: dict, a: dict) -> dict[str, dict]:
    """Objects after an answer: key -> {class, bbox (image pixels), src}."""
    s = rec["scale"]
    rej, rel, fix = set(a.get("reject", [])), {str(k): v for k, v in a.get("relabel", {}).items()}, {str(k): v for k, v in a.get("fix", {}).items()}
    out = {}

    def px(b):
        x0, y0, x1, y1 = [v / s for v in b]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(rec["width"], x1), min(rec["height"], y1)
        return [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]
    for o in rec["boxes"]:
        k = str(o["n"])
        if o["n"] not in rej:
            out[k] = {"class": rel.get(k, o["class"]), "bbox": px(fix[k]) if k in fix else o["bbox"], "src": "fixed" if k in fix else "proposal"}
    for i, o in enumerate(a.get("add", [])):
        out[f"a{i + 1}"] = {"class": o["class"], "bbox": px(o["box"]), "src": "added"}
    pos = {str(k): p for p, ids in a.get("posture", {}).items() for k in ids}
    for k, o in out.items():
        if o["class"] == "person":
            o["posture"] = pos.get(k, "unknown")
    for t, d in a.get("tables", {}).items():
        if str(t) in out:
            out[str(t)].update(state=d["state"], people=[str(p) for p in d.get("people", [])])
    return out


# ------------------------------------------------------------------------------------------------ merge of two independent answers
def _avg(a, b):
    return [round((x + y) / 2, 1) for x, y in zip(a, b)]


def merge(rec: dict, A: dict, B: dict) -> tuple[dict | None, list[dict]]:
    """Return (merged objects, disputes). Objects: key -> {class,bbox,posture?,state?,people?,src}. A dispute has options (values) and a target.
    None objects + a 'usable' dispute when the reviewers disagree on usability; (None, []) when both reject the image."""
    if not A["usable"] and not B["usable"]:
        return None, []
    if A["usable"] != B["usable"]:
        return None, [{"type": "usable", "options": [True, False]}]
    fa, fb = final_objects(rec, A), final_objects(rec, B)
    out, D, ma, mb = {}, [], {}, {}                          # ma/mb: reviewer key -> merged key
    for o in rec["boxes"]:
        k = str(o["n"])
        a, b = fa.get(k), fb.get(k)
        if a is None and b is None:
            continue
        ma[k] = mb[k] = k
        if a is None or b is None:
            g = a or b
            out[k] = dict(g, src=g["src"])
            D.append({"type": "exists", "key": k, "class": g["class"], "options": [f"keep as {g['class']}", "reject"]})
            continue
        out[k] = dict(a)
        if a["class"] != b["class"]:
            D.append({"type": "class", "key": k, "options": [a["class"], b["class"]]})
        if a["bbox"] != b["bbox"]:
            v = iou(a["bbox"], b["bbox"])
            if a["src"] == b["src"] == "fixed" and v >= 0.75:
                out[k]["bbox"] = _avg(a["bbox"], b["bbox"])
            elif v >= 0.8:                                   # immaterial edit of a proposal by one reviewer
                out[k]["bbox"] = o["bbox"]
            else:
                D.append({"type": "box", "key": k, "options": [a["bbox"], b["bbox"]]})
    addA, addB = [k for k in fa if k.startswith("a")], [k for k in fb if k.startswith("a")]
    pairs = sorted(((iou(fa[x]["bbox"], fb[y]["bbox"]), x, y) for x in addA for y in addB if fa[x]["class"] == fb[y]["class"]), reverse=True)
    n = 0
    for v, x, y in pairs:
        if v >= 0.5 and x not in ma and y not in mb:
            n += 1
            k = f"m{n}"
            ma[x] = mb[y] = k
            out[k] = dict(fa[x], bbox=_avg(fa[x]["bbox"], fb[y]["bbox"]), src="added_by_both", pair_iou=round(v, 2))
    for side, f, adds, mp in (("x", fa, addA, ma), ("y", fb, addB, mb)):
        for k0 in adds:
            if k0 not in mp:
                k = f"{side}{k0[1:]}"
                mp[k0] = k
                out[k] = dict(f[k0], src="added_by_one")
                D.append({"type": "exists", "key": k, "class": f[k0]["class"], "options": [f"keep as {f[k0]['class']}", "reject"]})
    inv_a, inv_b = {v: k for k, v in ma.items()}, {v: k for k, v in mb.items()}
    for k, o in out.items():
        a, b = fa.get(inv_a.get(k, "")), fb.get(inv_b.get(k, ""))
        if o["class"] == "person":
            pa, pb = (a or {}).get("posture"), (b or {}).get("posture")
            o["posture"] = pa or pb
            if pa and pb and pa != pb:
                D.append({"type": "posture", "key": k, "options": [pa, pb]})
        if o["class"] == "dining_table":
            sa = (a["state"], sorted(ma.get(p, p) for p in a["people"])) if a and "state" in a else None
            sb = (b["state"], sorted(mb.get(p, p) for p in b["people"])) if b and "state" in b else None
            st = sa or sb or ("unknown", [])
            o["state"], o["people"] = st[0], list(st[1])
            if sa and sb and sa != sb:
                D.append({"type": "table", "key": k, "options": [{"state": sa[0], "people": sa[1]}, {"state": sb[0], "people": sb[1]}]})
        else:
            o.pop("state", None), o.pop("people", None)
    view = {}
    for q in VIEW:
        va, vb = A["view"][q], B["view"][q]
        view[q] = va
        if va != vb:
            D.append({"type": "view", "key": q, "options": [va, vb]})
    inc = sorted(set(A.get("incomplete", [])) | set(B.get("incomplete", [])))
    return {"objects": out, "view": view, "incomplete": inc}, D


def disputes(rec: dict, merged: dict | None, D: list[dict], seed: str) -> list[dict]:
    """Number the disputes and shuffle the option order, so the third agent cannot tell which reviewer said what."""
    import random
    r = random.Random(seed)
    s, out = rec["scale"], []
    for i, d in enumerate(D):
        opts = list(d["options"])
        r.shuffle(opts)
        q = dict(d, d=i + 1, options=opts)
        if merged and d.get("key") in merged["objects"]:
            b = merged["objects"][d["key"]]["bbox"]
            q["at"] = [round(v * s) for v in (b[0], b[1], b[0] + b[2], b[1] + b[3])]
        if d["type"] == "box":
            q["options"] = [[round(v * s) for v in (b[0], b[1], b[0] + b[2], b[1] + b[3])] for b in opts]
            q["raw"] = opts
        out.append(q)
    return out


def resolve(rec: dict, merged: dict | None, qs: list[dict], ruling: dict) -> dict | None:
    """Apply the third agent's choices ({"d number": option index from 1}) and restore consistency."""
    ch = {int(k): int(v) for k, v in ruling.get("choices", {}).items()}
    miss = [q["d"] for q in qs if ch.get(q["d"], 0) not in range(1, len(q["options"]) + 1)]
    if miss:
        raise ValueError(f"{rec['key']}: no valid choice for disputes {miss}")
    if merged is None:
        return None
    ob = merged["objects"]
    for q in qs:
        v = (q.get("raw") or q["options"])[ch[q["d"]] - 1]
        k = q.get("key")
        if q["type"] == "view":
            merged["view"][k] = v
        elif q["type"] == "exists":
            if v == "reject":
                ob.pop(k, None)
        elif k in ob:
            if q["type"] == "table":
                ob[k].update(state=v["state"], people=list(v["people"]))
            else:
                ob[k][{"class": "class", "box": "bbox", "posture": "posture"}[q["type"]]] = v
    merged["incomplete"] = sorted(set(merged["incomplete"]) | {c for c in ruling.get("incomplete", []) if c in ontology.classes()})
    return consistent(merged)


def consistent(m: dict) -> dict:
    """People lists may only name kept seated people, once; an occupied table that loses all of them becomes unknown."""
    ob, used = m["objects"], set()
    for k, o in ob.items():
        if o["class"] == "person":
            o.setdefault("posture", "unknown")
            continue
        o.pop("posture", None)
        if o["class"] != "dining_table":
            o.pop("state", None), o.pop("people", None)
            continue
        o.setdefault("state", "unknown")
        ps = [p for p in o.get("people", []) if p in ob and ob[p]["class"] == "person" and ob[p].get("posture") == "seated" and p not in used]
        used.update(ps)
        if o["state"] == "occupied" and not ps:
            o["state"] = "unknown"
        o["people"] = ps if o["state"] == "occupied" else []
    return m
