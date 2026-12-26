"""MEVA (Kitware / IARPA, CC BY 4.0): real surveillance video of consenting actors, public S3 bucket.

Only indoor cameras with seating are used. school.G421 looks down on a lobby cafe (round tables, chairs, sofas, service counter): it is
reserved for evaluation as one source group. bus.G331 (waiting room) and school.G299/G330 (gym with rows of seats and tables) may be
used for training. The MEVID person re-identification data is never used: identity tracking is out of scope."""
from __future__ import annotations
import hashlib
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import Layout
from .manifest import append_jsonl, now, read_jsonl

BUCKET = "https://mevadata-public-01.s3.amazonaws.com/"
EVAL_CAMERAS = ("school.G421",)
TRAIN_CAMERAS = ("bus.G331", "school.G299", "school.G330")
NAME = re.compile(r"(\d{4}-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.([a-z]+\.G\d+)\.r13\.avi$")
ATTRIBUTION = {"author": "Kitware Inc. and IARPA", "title": "Multiview Extended Video with Activities (MEVA)", "url": "https://mevadata.org/", "licence": "CC BY 4.0"}


def clips(lay: Layout, camera: str) -> list[str]:
    out = {}
    for line in open(lay.path("raw") / "meva" / "metadata" / "s3_listing.tsv", encoding="utf-8"):
        size, key = line.rstrip("\n").split("\t")
        m = NAME.search(key)
        if m and m[4] == camera and int(size) > 2_000_000:
            out[key.rsplit("/", 1)[-1]] = key
    return [out[k] for k in sorted(out)]


def _get(key: str, limit: int | None = None) -> bytes:
    q = urllib.request.Request(BUCKET + key, headers={"Range": f"bytes=0-{limit}"} if limit else {})
    return urllib.request.urlopen(q, timeout=180).read()


def stills(lay: Layout, camera: str, step: int = 1, head: int = 3_000_000) -> dict:
    """One frame from the first seconds of every step-th clip (byte-range request, no full download)."""
    import cv2
    base = lay.path("raw") / "meva"
    log, tmp = base / "metadata" / "stills.jsonl", lay.root / "tmp" / "v3" / "meva"
    done = {r["clip"] for r in read_jsonl(log)} if log.exists() else set()
    (base / "images").mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    def one(key):
        name = key.rsplit("/", 1)[-1]
        p = tmp / name
        p.write_bytes(_get(key, head))
        v, im = cv2.VideoCapture(str(p)), None
        for _ in range(30):
            ok, x = v.read()
            if not ok:
                break
            im = x
        v.release()
        p.unlink()
        if im is None:
            return {"clip": name, "key": key, "camera": camera, "result": "no_frame", "at": now()}
        h, w = im.shape[:2]
        if w > 1280:
            im = cv2.resize(im, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA)
        q = base / "images" / (name[:-8] + ".jpg")
        cv2.imwrite(str(q), im, [1, 92])
        return {"clip": name, "key": key, "camera": camera, "result": "ok", "path": str(q.relative_to(lay.root)), "sha256": hashlib.sha256(q.read_bytes()).hexdigest(),
                "width": im.shape[1], "height": im.shape[0], "at": now()}
    todo = [k for k in clips(lay, camera)[::step] if k.rsplit("/", 1)[-1] not in done]
    n = {"ok": 0, "no_frame": 0, "error": 0}

    def safe(key):
        try:
            return one(key)
        except OSError:
            return None
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(safe, todo):
            if r is None:
                n["error"] += 1
                continue
            append_jsonl(log, [r])
            n[r["result"]] += 1
    return {"camera": camera, **n}


def fetch_clips(lay: Layout, keys: list[str]) -> dict:
    """Full five-minute clips for the video evaluation."""
    base = lay.path("raw") / "meva"
    (base / "video").mkdir(parents=True, exist_ok=True)
    n = 0
    for key in keys:
        p = base / "video" / key.rsplit("/", 1)[-1]
        if p.exists():
            continue
        h, t = hashlib.sha256(), p.with_suffix(".part")
        with urllib.request.urlopen(BUCKET + key, timeout=180) as r, open(t, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
                h.update(b)
        t.rename(p)
        append_jsonl(base / "metadata" / "clips.jsonl", [{"clip": p.name, "key": key, "bytes": p.stat().st_size, "sha256": h.hexdigest(), "at": now()}])
        n += 1
    return {"downloaded": n}
