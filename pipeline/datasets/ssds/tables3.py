"""Training tables for the ADR-046 comparison. A released version is read back from its own files, so the old version is
trained exactly as shipped (with coverage masking, which its federated format documents)."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import ontology


def from_release(rel: Path, root: Path, split: str = "train") -> list[dict]:
    """Rows from a 0.2.0-layout release: real (COCO, exhaustive listed classes) + LVIS overlay + Open Images (federated) + synthetic."""
    det, rows = rel / "detection", {}

    def load(sub):
        d = json.loads((det / sub / f"coco_{split}.json").read_text())
        cat = {c["id"]: c["name"] for c in d["categories"]}
        by = defaultdict(list)
        for a in d["annotations"]:
            o = {"class": cat[a["category_id"]], "bbox": a["bbox"], "provenance": a["provenance"]}
            if a.get("iscrowd"):
                o["iscrowd"] = 1
            by[a["image_id"]].append(o)
        return d["images"], cat, by

    for sub in ("real", "openimages", "synthetic"):
        if not (det / sub / f"coco_{split}.json").exists():
            continue
        images, cat, by = load(sub)
        for im in images:
            cov = im.get("coverage") or {c: "exhaustive" for c in (ontology.classes() if sub == "synthetic" else cat.values())}
            rows[im["sample_id"]] = {"sample_id": im["sample_id"], "path": str((rel / im["file_name"]).relative_to(root)), "width": im["width"], "height": im["height"],
                                     "objects": by[im["id"]], "coverage": dict(cov), "origin": "synthetic" if sub == "synthetic" else "real", "part": sub}
    if (det / "lvis_overlay" / f"coco_{split}.json").exists():
        images, _, by = load("lvis_overlay")
        for im in images:
            if (r := rows.get(im["sample_id"])) is not None:
                r["objects"] += by[im["id"]]
                r["coverage"].update(im["coverage"])
    return [rows[k] for k in sorted(rows)]


def write(rows: list[dict], path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)
    c = Counter(o["class"] for r in rows for o in r["objects"])
    return {"images": len(rows), "parts": dict(Counter(r.get("part", "?") for r in rows)), "objects": dict(c.most_common())}
