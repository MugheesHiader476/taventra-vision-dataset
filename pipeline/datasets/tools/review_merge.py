"""Merge two independent answers and prepare / apply the third agent's rulings.
  review_merge.py disputes <review folder> <out folder> <A.jsonl> <B.jsonl> <keys...>   -> <out>/<key>/{questions.txt,dispute*.jpg}, state.jsonl
  review_merge.py check    <out folder> <rulings.jsonl> <keys...>
  review_merge.py apply    <review folder> <out folder> <rulings.jsonl> <truth.jsonl>    -> reviewed labels (agent_reviewed)
The third agent sees numbered questions with shuffled options and never learns which reviewer gave which answer."""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, review3 as R  # noqa: E402


def rd(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def text(q, ob):
    t, k = q["type"], q.get("key")
    o = " | ".join(f"({i + 1}) {json.dumps(v) if not isinstance(v, str) else v}" for i, v in enumerate(q["options"]))
    at = f" at {q['at']}" if "at" in q else ""
    head = {"usable": "Is this image a usable dining-place view?", "exists": f"Is there a separate, correctly boxed {q.get('class')}{at}?", "class": f"Class of the object{at}?",
            "box": "Which box fits the visible object better?", "posture": f"Posture of the person{at}?", "view": f"View field '{k}'?", "table": f"State and seated people of the table{at}? (people are P-numbers)"}[t]
    return f"{q['d']}. {head}  {o}"


def disputes(folder, out, a, b, keys):
    recs, A, B = {r["key"]: r for r in rd(folder / "items.jsonl")}, {x["image"]: x for x in rd(a)}, {x["image"]: x for x in rd(b)}
    out.mkdir(parents=True, exist_ok=True)
    old = {s["key"]: s for s in rd(out / "state.jsonl")} if (out / "state.jsonl").exists() else {}
    n = 0
    for k in keys:
        r = recs[k]
        m, D = R.merge(r, A[k], B[k])
        qs = R.disputes(r, m, D, k)
        pn = {o: f"P{i + 1}" for i, o in enumerate(x for x, y in m["objects"].items() if y["class"] == "person")} if m else {}
        old[k] = {"key": k, "merged": m, "questions": qs}
        n += len(qs)
        d = out / k
        d.mkdir(exist_ok=True)
        shown = [dict(q, options=[{"state": v["state"], "people": [pn.get(p, p) for p in v["people"]]} for v in q["options"]]) if q["type"] == "table" else q for q in qs]
        (d / "questions.txt").write_text("\n".join(text(q, m) for q in shown) + "\n")
        img = cv2.imread(str(folder / k / "clean.jpg"))
        z = 1.5 if max(img.shape[:2]) <= 1280 else 1.0
        im = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        if any(q["type"] == "table" for q in qs):                  # faint person numbers so that table answers can be checked
            for o, p in pn.items():
                x, y, w, h = [v * r["scale"] * z for v in m["objects"][o]["bbox"]]
                cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), (180, 180, 180), 1)
                cv2.putText(im, p, (int(x + w / 2) - 10, int(y + h / 2)), 0, 0.5, (0, 0, 0), 3)
                cv2.putText(im, p, (int(x + w / 2) - 10, int(y + h / 2)), 0, 0.5, (255, 255, 255), 1)
        for q in qs:
            bs = [(v, i) for i, v in enumerate(q["options"])] if q["type"] == "box" else [(q["at"], None)] if "at" in q else []
            for v, i in bs:
                c = (0, 140, 255) if i is None else [(0, 255, 0), (255, 60, 255)][i]
                p, e = tuple(int(t * z) for t in v[:2]), tuple(int(t * z) for t in v[2:])
                cv2.rectangle(im, p, e, c, 2)
                t = str(q["d"]) + ("" if i is None else f"({i + 1})")
                y = max(12, p[1] - 3 if i != 1 else e[1] + 12)
                cv2.putText(im, t, (p[0], y), 0, 0.5, (0, 0, 0), 4)
                cv2.putText(im, t, (p[0], y), 0, 0.5, c, 1)
        for f in d.glob("dispute*.jpg"):
            f.unlink()
        if len(qs) > 25:                                           # crowded: two halves
            w = im.shape[1]
            cv2.imwrite(str(d / "dispute1.jpg"), im[:, :w // 2 + 40], [1, 88])
            cv2.imwrite(str(d / "dispute2.jpg"), im[:, w // 2 - 40:], [1, 88])
        else:
            cv2.imwrite(str(d / "dispute1.jpg"), im, [1, 88])
    (out / "state.jsonl").write_text("".join(json.dumps(s) + "\n" for s in old.values()))
    print({"images": len(keys), "questions": n})


def check(out, rul, keys):
    st, got, bad = {s["key"]: s for s in rd(out / "state.jsonl")}, {r["image"]: r for r in rd(rul)}, []
    for k in keys:
        ch = {int(a): b for a, b in got.get(k, {}).get("choices", {}).items()}
        bad += [f"{k}: question {q['d']} needs a choice from 1 to {len(q['options'])}" for q in st[k]["questions"] if ch.get(q["d"]) not in range(1, len(q["options"]) + 1)]
    bad += [f"{k}: has {len(got[k]['choices'])} choices for {len(st[k]['questions'])} questions" for k in keys if k in got and len(got[k].get("choices", {})) != len(st[k]["questions"])]
    if (out / "state.jsonl").stat().st_mtime > rul.stat().st_mtime:
        bad.append("the questions were rebuilt after this ruling was written: compare them again and save the ruling file")
    print("\n".join(bad) or f"OK: {len(keys)} images")


def apply(folder, out, rul, truth):
    recs, st, got = {r["key"]: r for r in rd(folder / "items.jsonl")}, rd(out / "state.jsonl"), {r["image"]: r for r in rd(rul)}
    sel = {r["key"]: r for r in rd(C.layout(C.load()).root / "v3/eval_selection.jsonl")}
    rows, drop = [], []
    for s in st:
        k, r = s["key"], recs[s["key"]]
        m = R.resolve(r, s["merged"], s["questions"], got.get(k, {})) if s["questions"] else (R.consistent(s["merged"]) if s["merged"] else None)
        if m is None:
            drop.append(k)
            continue
        ids = {o: str(i + 1) for i, o in enumerate(m["objects"])}
        obj = [{"id": ids[o], "class": v["class"], "bbox": v["bbox"], "src": v["src"], **{q: v[q] for q in ("posture", "state") if q in v}, **({"people": [ids[p] for p in v["people"]]} if "people" in v else {})}
               for o, v in m["objects"].items()]
        e = sel.get(k, {})
        rows.append({"sample_id": r["id"], "key": k, "path": r["path"], "width": r["width"], "height": r["height"], "group": e.get("group"), "split": e.get("split"), "provenance": "agent_reviewed",
                     "objects": obj, "view": m["view"], "incomplete": m["incomplete"]})
    truth.write_text("".join(json.dumps(x) + "\n" for x in rows))
    print({"images": len(rows), "objects": sum(len(x["objects"]) for x in rows), "unusable": drop})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "disputes":
        disputes(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), a[5:])
    elif a[0] == "check":
        check(Path(a[1]), Path(a[2]), a[3:])
    else:
        apply(*map(Path, a[1:5]))
