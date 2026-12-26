"""Anonymous person tracking and sit/stand events on the MEVA café camera (CC BY 4.0, evaluation only).

Track ids are counters that start again in every clip; nothing about a person's appearance is stored or compared, so nobody can be
recognised in another clip. MEVA boxes only the people who take part in an annotated activity, so false person detections cannot be
measured here: tracking is scored on annotated people only. Sit/stand events are annotated throughout and are scored both ways."""
from __future__ import annotations
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FPS, STRIDE = 30, 6                                                  # five frames a second
EVENTS = {"person_sits_down": "sit", "person_stands_up": "stand"}
RULE = {"window": 2.0, "drop": 0.22, "move": 0.6, "gap": 3.0}        # tuned on DEV clips only
DEV = ("2018-03-07.11-10-01.11-15-01", "2018-03-07.17-05-00.17-10-00", "2018-03-07.17-30-00.17-35-00", "2018-03-07.17-00-00.17-05-00")


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), 1)  # noqa: E731
    return i / np.maximum(area(a)[:, None] + area(b)[None] - i, 1e-6)


def read_kpf(folder: Path, clip: str) -> tuple[dict[int, dict[int, list[float]]], list[dict]]:
    """({person id: {frame: xyxy}}, [{kind, start, end, actor}]) from the clip's KPF files."""
    f = {k: next(iter(sorted(folder.glob(f"kw*.{clip}.school.G421.{k}.yml")))) for k in ("types", "geom", "activities")}
    lines = lambda k: (x.replace("'", "") for x in f[k].read_text().splitlines() if "meta:" not in x)  # noqa: E731  (two writers, two quoting styles)
    num = lambda k, x: (m := re.search(rf"\b{k}: (-?\d+)", x)) and int(m[1])  # noqa: E731
    person = {num("id1", x) for x in lines("types") if "person:" in x}
    tr: dict[int, dict[int, list[float]]] = defaultdict(dict)
    for x in lines("geom"):
        g, i = re.search(r"g0: (-?\d+) (-?\d+) (-?\d+) (-?\d+)", x), num("id1", x)
        if g and i in person:
            tr[i][num("ts0", x)] = [float(v) for v in g.groups()]
    ev = []
    for x in lines("activities"):
        k = next((v for n, v in EVENTS.items() if n in x), None)
        t = re.search(r"actors: \[\s*\{.*?tsr0: \[\s*(\d+)\s*,\s*(\d+)", x)
        a = re.search(r"actors: \[\s*\{\s*id1: (\d+)", x)
        if k and t and a:
            ev.append({"kind": k, "actor": int(a[1]), "start": int(t[1]), "end": int(t[2])})
    return dict(tr), ev


def track(frames: dict[int, list[tuple[list[float], float]]], hi: float = 0.5, lo: float = 0.2, iou: float = 0.3, keep: int = 60) -> dict[int, dict[int, list[float]]]:
    """Two-stage box association (sure boxes first, then weak ones for existing tracks) with constant-velocity prediction."""
    from scipy.optimize import linear_sum_assignment
    live: dict[int, dict] = {}
    out: dict[int, dict[int, list[float]]] = {}
    n = 0

    def assign(ids, dets):
        if not ids or not dets:
            return [], list(range(len(dets)))
        M = _iou(np.array([live[i]["pred"] for i in ids]), np.array([d[0] for d in dets], float))
        r, c = linear_sum_assignment(-M)
        ok = [(ids[a], b) for a, b in zip(r, c) if M[a, b] >= iou]
        used = {b for _, b in ok}
        return ok, [b for b in range(len(dets)) if b not in used]

    for f in sorted(frames):
        for i in [i for i, t in live.items() if f - t["last"] > keep]:
            del live[i]
        for t in live.values():
            t["pred"] = t["box"] + t["v"] * min(f - t["last"], 15)
        sure, weak = [d for d in frames[f] if d[1] >= hi], [d for d in frames[f] if lo <= d[1] < hi]
        ok, rest = assign(list(live), sure)
        hit = {i: sure[b][0] for i, b in ok}
        ok2, _ = assign([i for i in live if i not in hit], weak)
        hit.update({i: weak[b][0] for i, b in ok2})
        for i, box in hit.items():
            t, b = live[i], np.array(box, float)
            t["v"] = 0.7 * t["v"] + 0.3 * (b - t["box"]) / max(1, f - t["last"])
            t["box"], t["last"] = b, f
            out[i][f] = b.tolist()
        for b in rest:
            n += 1
            x = np.array(sure[b][0], float)
            live[n], out[n] = {"box": x, "v": np.zeros(4), "last": f, "pred": x}, {f: x.tolist()}
    return {i: t for i, t in out.items() if len(t) >= 3}


def events(tracks: dict[int, dict[int, list[float]]], rule: dict = RULE) -> list[dict]:
    """Sit = the box gets clearly lower in height while the person stays in place; stand = the opposite. No appearance is used."""
    out, w = [], int(rule["window"] * FPS)
    for i, t in tracks.items():
        fs = np.array(sorted(t))
        B = np.array([t[f] for f in fs])
        h = B[:, 3] - B[:, 1]
        hs = np.array([np.median(h[max(0, k - 2):k + 3]) for k in range(len(h))])
        cand = []
        for a in range(len(fs)):
            b = int(np.searchsorted(fs, fs[a] + w, "right")) - 1
            if b <= a or fs[b] - fs[a] < w * 0.6:
                continue
            r = hs[b] / max(hs[a], 1)
            d = np.hypot(*((B[b, [0, 2]].mean() - B[a, [0, 2]].mean()), B[b, 3] - B[a, 3])) / max(hs[a], hs[b], 1)
            if d <= rule["move"] and (r <= 1 - rule["drop"] or r >= 1 / (1 - rule["drop"])):
                cand.append((abs(np.log(r)), "sit" if r < 1 else "stand", int(fs[a]), int(fs[b])))
        taken: list[tuple[int, str]] = []
        for s, k, a, b in sorted(cand, reverse=True):
            m = (a + b) // 2
            if all(abs(m - x) > rule["gap"] * FPS for x, _ in taken):
                taken.append((m, k))
                out.append({"kind": k, "track": i, "start": a, "end": b, "strength": float(s)})
    return out


def score_tracks(tracks, truth, stride: int = STRIDE) -> dict:
    """Over annotated people: share of their sampled frames that are covered, share covered by one single id, and id changes."""
    at = defaultdict(list)
    for i, t in tracks.items():
        for f, b in t.items():
            at[f].append((i, b))
    n = hit = main = switch = people = lost = 0
    for t in truth.values():
        seq = []
        for f in sorted(t):
            if f % stride:
                continue
            n += 1
            c = at.get(f, [])
            if c:
                v = _iou(np.array([t[f]]), np.array([b for _, b in c]))[0]
                if v.max() >= 0.5:
                    seq.append(c[int(v.argmax())][0])
        people += 1
        hit += len(seq)
        lost += not seq
        if seq:
            main += Counter(seq).most_common(1)[0][1]
            switch += sum(a != b for a, b in zip(seq, seq[1:]))
    return {"people": people, "never_found": lost, "frames": n, "covered_frames": hit, "single_id_frames": main, "id_changes": switch}


def score_events(pred: list[dict], truth: list[dict], tracks, boxes, slack: float = 1.5) -> dict:
    """One-to-one match: same kind, overlapping in time (with slack seconds) and the same place (IoU >= 0.3 at a shared frame)."""
    res, used = {k: {"truth": 0, "found": 0, "predicted": 0} for k in ("sit", "stand")}, set()
    for p in pred:
        res[p["kind"]]["predicted"] += 1
    for e in truth:
        res[e["kind"]]["truth"] += 1
        t = boxes.get(e["actor"], {})
        for j, p in sorted(enumerate(pred), key=lambda x: -x[1]["strength"]):
            if j in used or p["kind"] != e["kind"] or p["start"] > e["end"] + slack * FPS or p["end"] < e["start"] - slack * FPS:
                continue
            q = tracks[p["track"]]
            c = [f for f in q if f in t]
            if any(_iou(np.array([q[f]]), np.array([t[f]]))[0, 0] >= 0.3 for f in c):
                used.add(j)
                res[e["kind"]]["found"] += 1
                break
    return res
