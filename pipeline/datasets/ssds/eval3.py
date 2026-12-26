"""Evaluation for ssds-0.3.0: detection AP with ignore rules, table state / guest count / seated-vs-standing with ONE fixed
procedure for every version, and paired image-level bootstrap intervals.

Reference rows ("truth"): {"sample_id","path","width","height","objects":[{"class","bbox","posture"?,"state"?,"people"?}],
"incomplete":[classes], "view":{...}}. Objects with a side under MIN_SIDE px are ignored (neither hit nor miss), and in an image
where a class is marked incomplete its unmatched detections are ignored."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import ontology

MIN_SIDE = 10
THRS = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))


# ------------------------------------------------------------------------------------------------ inference
def predict(model_dir: Path, rows: list[dict], root: Path, size: int = 640, batch: int = 8, floor: float = 0.01) -> dict[str, list[dict]]:
    import cv2
    import torch
    from transformers import RTDetrForObjectDetection
    m = RTDetrForObjectDetection.from_pretrained(model_dir, torch_dtype=torch.float16).cuda().eval()
    names, out = ontology.classes(), {}
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            part = rows[s:s + batch]
            ims = []
            for r in part:
                im = cv2.cvtColor(cv2.imread(str(root / r["path"])), cv2.COLOR_BGR2RGB)
                ims.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA if im.shape[1] > size else cv2.INTER_LINEAR))
            x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).cuda().half() / 255
            o = m(pixel_values=x)
            p, b = o.logits.float().sigmoid(), o.pred_boxes.float()
            for j, r in enumerate(part):
                v, k = p[j].flatten().topk(400)
                det = []
                for sc, i in zip(v.tolist(), k.tolist()):
                    if sc < floor:
                        break
                    cx, cy, w, h = b[j, i // len(names)].tolist()
                    W, H = r["width"], r["height"]
                    det.append({"class": names[i % len(names)], "score": round(sc, 4), "bbox": [round((cx - w / 2) * W, 1), round((cy - h / 2) * H, 1), round(w * W, 1), round(h * H, 1)]})
                out[r["sample_id"]] = det
    return out


# ------------------------------------------------------------------------------------------------ detection AP
def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ax, ay, bx, by = a[:, None, 0] + a[:, None, 2], a[:, None, 1] + a[:, None, 3], b[None, :, 0] + b[None, :, 2], b[None, :, 1] + b[None, :, 3]
    iw = np.minimum(ax, bx) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(ay, by) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = iw.clip(0) * ih.clip(0)
    return inter / (a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - inter + 1e-9)


def match(truth: list[dict], preds: dict[str, list[dict]], cls: str, max_det: int = 200) -> dict:
    """Per image greedy matching at every IoU threshold. Returns flat arrays usable with image weights (bootstrap)."""
    S, T, I = [], [], []
    npos = np.zeros(len(truth))
    for i, r in enumerate(truth):
        g = [o for o in r["objects"] if o["class"] == cls]
        ign = np.array([min(o["bbox"][2:]) < MIN_SIDE for o in g], bool)
        G = np.array([o["bbox"] for o in g], float).reshape(-1, 4)
        npos[i] = (~ign).sum()
        d = sorted((o for o in preds.get(r["sample_id"], []) if o["class"] == cls), key=lambda o: -o["score"])[:max_det]
        if not d:
            continue
        P = np.array([o["bbox"] for o in d], float).reshape(-1, 4)
        M = _iou_matrix(P, G)
        soft = cls in r.get("incomplete", [])
        for t, thr in enumerate(THRS):
            used = np.zeros(len(g), bool)
            res = np.zeros(len(d), int)                       # 1 hit, 0 false, -1 ignored
            for k in range(len(d)):
                best, bi = thr, -1
                for q in np.nonzero(M[k] >= thr)[0] if len(g) else []:
                    if used[q] and not ign[q]:
                        continue
                    if bi >= 0 and not ign[bi] and ign[q]:
                        continue
                    if M[k, q] >= best or (bi >= 0 and ign[bi] and not ign[q]):
                        best, bi = M[k, q], q
                if bi >= 0:
                    used[bi] = True
                    res[k] = -1 if ign[bi] else 1
                elif min(P[k, 2:]) < MIN_SIDE or soft:
                    res[k] = -1
            if t == 0:
                S += [o["score"] for o in d]
                I += [i] * len(d)
                T.append(np.zeros((len(d), len(THRS)), int))
            T[-1][:, t] = res
    return {"s": np.array(S), "i": np.array(I, int), "t": np.concatenate(T) if T else np.zeros((0, len(THRS)), int), "npos": npos}


def ap(m: dict, w: np.ndarray | None = None, thr: int | None = 0) -> float:
    """Interpolated (101-point) AP at one IoU threshold index, or the mean over all thresholds (thr=None). w = image weights."""
    w = np.ones(len(m["npos"])) if w is None else w
    n = float((m["npos"] * w).sum())
    if n == 0:
        return float("nan")
    order = np.argsort(-m["s"], kind="stable")
    ww = w[m["i"][order]] if len(order) else np.zeros(0)
    vals = []
    for t in range(len(THRS)) if thr is None else [thr]:
        r = m["t"][order, t]
        tp, fp = np.cumsum((r == 1) * ww), np.cumsum((r == 0) * ww)
        rec, pre = tp / n, tp / np.maximum(tp + fp, 1e-9)
        pre = np.maximum.accumulate(pre[::-1])[::-1] if len(pre) else pre
        idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
        vals.append(float(np.mean([pre[k] if k < len(pre) else 0.0 for k in idx])))
    return float(np.mean(vals))


def best_threshold(m: dict) -> tuple[float, float]:
    """Score threshold with the best F1 at IoU 0.5 (chosen on validation only)."""
    o = np.argsort(-m["s"], kind="stable")
    r = m["t"][o, 0]
    tp, fp = np.cumsum(r == 1), np.cumsum(r == 0)
    f = 2 * tp / np.maximum(tp + fp + m["npos"].sum(), 1)
    if not len(f):
        return 0.5, 0.0
    k = int(np.argmax(f))
    return float(m["s"][o][k]), float(f[k])


# ------------------------------------------------------------------------------------------------ fixed table-state procedure
def _lower_contact(p, t) -> float:
    """Share of the person's lower 60 % (in width-shrunk form) that touches the table box grown by 20 %."""
    x, y, w, h = p
    lo = [x + 0.1 * w, y + 0.4 * h, 0.8 * w, 0.6 * h]
    tx, ty, tw, th = t[0] - 0.2 * t[2], t[1] - 0.2 * t[3], 1.4 * t[2], 1.4 * t[3]
    iw, ih = min(lo[0] + lo[2], tx + tw) - max(lo[0], tx), min(lo[1] + lo[3], ty + th) - max(lo[1], ty)
    return max(0, iw) * max(0, ih) / max(lo[2] * lo[3], 1e-9)


def seated_score(p, all_persons, seats) -> float:
    """Geometric seated cue without a posture model: squat box shape or overlap with a seat. Same rule for all versions."""
    ar = p[3] / max(p[2], 1e-9)
    s = 1.0 if ar < 1.7 else 0.5 if ar < 2.3 else 0.0
    for q in seats:
        iw, ih = min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0]), min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1])
        if max(0, iw) * max(0, ih) > 0.25 * min(p[2] * p[3], q[2] * q[3]):
            return max(s, 0.6) + 0.4
    return s


def table_states(persons: list[list[float]], tables: list[list[float]], seats: list[list[float]]) -> tuple[list[list[int]], list[bool]]:
    """Assign each seated-looking person to the table with the strongest contact; returns people per table and the seated flags."""
    out: list[list[int]] = [[] for _ in tables]
    seated = [seated_score(p, persons, seats) >= 0.6 for p in persons]
    for i, p in enumerate(persons):
        c = [_lower_contact(p, t) for t in tables]
        if seated[i] and c and max(c) >= 0.12:
            out[int(np.argmax(c))].append(i)
    return out, seated


SEATS = ("chair", "booth", "bench", "sofa")


def scene_scores(truth: list[dict], preds: dict[str, list[dict]], thr: dict[str, float]) -> dict:
    """Per image counts for occupancy, guest count and seated/standing, all end to end (predicted boxes, no truth boxes used)."""
    rows = []
    for r in truth:
        d = [o for o in preds.get(r["sample_id"], []) if o["score"] >= thr.get(o["class"], 0.5) and min(o["bbox"][2:]) >= MIN_SIDE]
        P, T = [o["bbox"] for o in d if o["class"] == "person"], [o["bbox"] for o in d if o["class"] == "dining_table"]
        ppl, seated = table_states(P, T, [o["bbox"] for o in d if o["class"] in SEATS])
        gt = [o for o in r["objects"] if o["class"] == "dining_table" and min(o["bbox"][2:]) >= MIN_SIDE]
        gp = [o for o in r["objects"] if o["class"] == "person" and min(o["bbox"][2:]) >= MIN_SIDE]
        a = dict.fromkeys(("tables", "tables_found", "state_ok", "occ_tp", "occ_fp", "occ_fn", "empty_ok", "empty_n", "count_n", "count_abs", "count_exact", "sit_n", "sit_ok", "stand_n", "stand_ok"), 0)

        def pairs(A, B):
            M, out = _iou_matrix(np.array(A, float).reshape(-1, 4), np.array(B, float).reshape(-1, 4)), {}
            while M.size and M.max() >= 0.5:
                i, j = np.unravel_index(M.argmax(), M.shape)
                out[int(i)] = int(j)
                M[i], M[:, j] = 0, 0
            return out
        mt, mp = pairs([o["bbox"] for o in gt], T), pairs([o["bbox"] for o in gp], P)
        for i, o in enumerate(gt):
            if o.get("state") not in ("occupied", "empty"):
                continue
            a["tables"] += 1
            n = len(ppl[mt[i]]) if i in mt else None
            occ = o["state"] == "occupied"
            a["empty_n"] += not occ
            if n is not None:
                a["tables_found"] += 1
                a["state_ok"] += (n > 0) == occ
                a["empty_ok"] += (not occ) and n == 0
                a["occ_tp"] += occ and n > 0
                a["occ_fp"] += (not occ) and n > 0
            a["occ_fn"] += occ and not n
            if occ:
                a["count_n"] += 1
                a["count_abs"] += abs((n or 0) - len(o["people"]))
                a["count_exact"] += n == len(o["people"])
        for i, o in enumerate(gp):
            if o.get("posture") == "seated":
                a["sit_n"] += 1
                a["sit_ok"] += i in mp and seated[mp[i]]
            elif o.get("posture") in ("standing", "walking"):
                a["stand_n"] += 1
                a["stand_ok"] += i in mp and not seated[mp[i]]
        rows.append(a)
    return {k: np.array([x[k] for x in rows], float) for k in rows[0]} if rows else {}


def scene_metrics(a: dict, w: np.ndarray | None = None) -> dict:
    s = {k: float((v * (1 if w is None else w)).sum()) for k, v in a.items()}

    def q(x, y):
        return x / y if y else float("nan")
    return {"table_state_accuracy": q(s["state_ok"], s["tables"]), "table_state_accuracy_when_found": q(s["state_ok"], s["tables_found"]),
            "occupied_f1": q(2 * s["occ_tp"], 2 * s["occ_tp"] + s["occ_fp"] + s["occ_fn"]), "empty_recall": q(s["empty_ok"], s["empty_n"]),
            "guest_count_mae": q(s["count_abs"], s["count_n"]), "guest_count_exact": q(s["count_exact"], s["count_n"]),
            "posture_balanced_accuracy": (q(s["sit_ok"], s["sit_n"]) + q(s["stand_ok"], s["stand_n"])) / 2}


# ------------------------------------------------------------------------------------------------ evaluation of one or many runs
def evaluate(truth: list[dict], preds: dict[str, list[dict]], thr: dict[str, float] | None = None) -> dict:
    """Matches for every class plus scene arrays. thr=None (validation) chooses score thresholds; the test run must pass them."""
    M = {c: match(truth, preds, c) for c in ontology.classes()}
    thr = thr or {c: best_threshold(m)[0] for c, m in M.items()}
    return {"match": M, "thr": thr, "scene": scene_scores(truth, preds, thr)}


def summary(ev: dict, w: np.ndarray | None = None) -> dict:
    out = {}
    for c, m in ev["match"].items():
        out[f"AP50/{c}"] = ap(m, w, 0)
        if w is None:
            out[f"AP/{c}"] = ap(m, w, None)
            out[f"n/{c}"] = int(m["npos"].sum())
    out.update(scene_metrics(ev["scene"], w))
    return out


def macro(s: dict, classes, key: str = "AP50") -> float:
    return float(np.nanmean([s[f"{key}/{c}"] for c in classes]))


def compare(new: list[dict], old: list[dict], classes, n_images: int, reps: int = 1000, seed: int = 8) -> dict:
    """Paired bootstrap over images; each replicate averages the seeds of both arms on the same resampled images."""
    g = np.random.default_rng(seed)
    keys = [f"AP50/{c}" for c in ontology.classes()] + list(scene_metrics(new[0]["scene"]))

    def arm(evs, w):
        S = [summary(e, w) for e in evs]
        r = {k: float(np.mean([s[k] for s in S])) for k in keys}
        r["macro_AP50"] = float(np.nanmean([r[f"AP50/{c}"] for c in classes]))
        return r
    one = np.ones(n_images)
    a, b, D = arm(new, one), arm(old, one), defaultdict(list)
    for _ in range(reps):
        w = np.bincount(g.integers(0, n_images, n_images), minlength=n_images).astype(float)
        x, y = arm(new, w), arm(old, w)
        for k in x:
            D[k].append((x[k], y[k], x[k] - y[k]))
    out = {}
    for k in a:
        d = np.array(D[k])
        q = np.nanpercentile(d, [2.5, 97.5], axis=0) if np.isfinite(d).any() else np.full((2, 3), np.nan)
        out[k] = {"new": a[k], "old": b[k], "diff": a[k] - b[k], "new_ci": q[:, 0].tolist(), "old_ci": q[:, 1].tolist(), "diff_ci": q[:, 2].tolist()}
    return out


def load_truth(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# ------------------------------------------------------------------------------------------------ label quality on a blind subset
def label_agreement(labels: list[dict], reference: list[dict], thr: float = 0.5) -> dict:
    """Labels against an independent reference made without proposals. Precision = labels confirmed by the reference, recall = reference
    objects present in the labels, box75 = share of matched pairs with IoU >= 0.75, state = same table state on matched tables that are
    decidable in both. Classes marked incomplete on either side and objects under MIN_SIDE do not count."""
    ref = {r["sample_id"]: r for r in reference}
    C, ious, st = defaultdict(lambda: [0, 0, 0]), [], [0, 0]
    for r in labels:
        q = ref.get(r["sample_id"])
        if q is None:
            continue
        skip = set(r.get("incomplete", [])) | set(q.get("incomplete", []))
        for c in ontology.classes():
            if c in skip:
                continue
            A = [o for o in r["objects"] if o["class"] == c]
            B = [o for o in q["objects"] if o["class"] == c]
            M = _iou_matrix(np.array([o["bbox"] for o in A], float).reshape(-1, 4), np.array([o["bbox"] for o in B], float).reshape(-1, 4))
            ma, mb = set(), set()
            while M.size and M.max() >= thr:
                i, j = np.unravel_index(M.argmax(), M.shape)
                ma.add(int(i)), mb.add(int(j)), ious.append(float(M[i, j]))
                a, b = A[int(i)].get("state"), B[int(j)].get("state")
                if a in ("occupied", "empty") and b in ("occupied", "empty"):
                    st[0] += a == b
                    st[1] += 1
                M[i], M[:, j] = 0, 0
            C[c][0] += len(ma)
            C[c][1] += sum(i not in ma and min(o["bbox"][2:]) >= MIN_SIDE for i, o in enumerate(A))
            C[c][2] += sum(j not in mb and min(o["bbox"][2:]) >= MIN_SIDE for j, o in enumerate(B))

    def pr(t, f, m):
        return {"matched": t, "only_labels": f, "only_reference": m, "precision": t / (t + f) if t + f else None, "recall": t / (t + m) if t + m else None}
    tot = np.array(list(C.values())).sum(0).tolist() if C else [0, 0, 0]
    return {"all": pr(*tot), "box75": float(np.mean(np.array(ious) >= 0.75)) if ious else None, "median_iou": float(np.median(ious)) if ious else None,
            "table_state_agreement": st[0] / st[1] if st[1] else None, "table_states_compared": st[1], "classes": {c: pr(*v) for c, v in C.items() if sum(v)}}
