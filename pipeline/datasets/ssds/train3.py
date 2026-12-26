"""Small comparison training for dataset versions (ADR-046 exception: experiments only, not production training).

Every arm uses the identical recipe: same COCO-pretrained RT-DETR r18 (Apache-2.0), same number of optimiser STEPS (not
epochs), same augmentation and resolution. Only the training table and the seed differ.

Coverage-aware classification loss: for a class whose coverage is unknown in an image, the background (negative) term of the
loss is removed, because a missing box there does not mean the object is absent. A labelled box still gives its positive term.
This is applied to every arm, so partially labelled sources are neither punished nor treated as negatives.

Training table (jsonl): {"sample_id","path","width","height","objects":[{"class","bbox","iscrowd"?}],"coverage":{class: state},
"weight"?: sampling weight}. The locked test set is refused by sample id and by image hash (evalset3.guard)."""
from __future__ import annotations
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np

from . import ontology

BASE = ("PekingU/rtdetr_r18vd", "ac77a11ff0170a41b771c03264987f8ce2b0d753")
COCO_INIT = {"person": 0, "bench": 13, "bottle": 39, "glass": 40, "cup": 41, "cutlery": 42, "bowl": 45, "food_item": 53, "chair": 56,
             "sofa": 57, "dining_table": 60, "kitchen_equipment": 69, "plate": 45, "booth": 57, "counter": 60, "tray": 45,
             "food_container": 45, "cleaning_equipment": 39}


# ------------------------------------------------------------------------------------------------ augmentation (training only)
def augment(img: np.ndarray, boxes: np.ndarray, cls: np.ndarray, rng: random.Random):
    """Flip, zoom crop, mild perspective, colour/low light, blur, sensor noise, JPEG and partial blocking."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        boxes = boxes.copy()
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    if rng.random() < 0.5:                                         # zoom crop; keep boxes with >= 40 % of their area inside
        s = rng.uniform(0.5, 1.0)
        cw, ch = int(w * s), int(h * s)
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
        nb = np.stack([boxes[:, 0].clip(x0, x0 + cw), boxes[:, 1].clip(y0, y0 + ch), boxes[:, 2].clip(x0, x0 + cw), boxes[:, 3].clip(y0, y0 + ch)], 1)
        a0 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        a1 = (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1])
        keep = a1 > 0.4 * a0
        img, boxes, cls = img[y0:y0 + ch, x0:x0 + cw], nb[keep] - np.array([x0, y0, x0, y0]), cls[keep]
        h, w = img.shape[:2]
    if rng.random() < 0.2 and len(boxes):                          # perspective (camera tilt)
        d = 0.08
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32([[rng.uniform(-d, d) * w, rng.uniform(-d, d) * h] for _ in range(4)])
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (w, h), borderValue=(114, 114, 114))
        c = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], 1).reshape(-1, 1, 2).astype(np.float32)
        p = cv2.perspectiveTransform(c, M).reshape(-1, 4, 2)
        boxes = np.concatenate([p.min(1), p.max(1)], 1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    x = img.astype(np.float32)
    if rng.random() < 0.6:                                         # brightness, contrast, colour cast
        x = x * rng.uniform(0.75, 1.25) + rng.uniform(-15, 15)
        x *= np.float32([rng.uniform(0.92, 1.08) for _ in range(3)])
    if rng.random() < 0.2:                                         # low light with sensor noise
        x = 255 * (x.clip(0, 255) / 255) ** rng.uniform(1.4, 2.4) * rng.uniform(0.5, 0.9)
        x += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(3, 12), x.shape).astype(np.float32)
    x = x.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.6, 2.0))
    if rng.random() < 0.05:
        x = cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.25:
        x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 70)])[1], cv2.IMREAD_COLOR)
    if rng.random() < 0.15:                                        # partial blocking: grey/noisy patches, labels stay (amodal cue is small)
        x = x.copy()
        for _ in range(rng.randint(1, 3)):
            pw, ph = int(w * rng.uniform(0.04, 0.15)), int(h * rng.uniform(0.04, 0.2))
            px, py = rng.randint(0, max(0, w - pw)), rng.randint(0, max(0, h - ph))
            x[py:py + ph, px:px + pw] = rng.randint(20, 200)
    return x, boxes, cls


class Table:
    def __init__(self, path: Path, root: Path, size: int, seed: int, train: bool = True):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self.root, self.size, self.seed, self.train = Path(root), size, seed, train
        self.names = ontology.classes()
        self.ix = {c: i for i, c in enumerate(self.names)}

    def item(self, row: dict, rng: random.Random):
        img = cv2.cvtColor(cv2.imread(str(self.root / row["path"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        obs = [o for o in row["objects"] if o["class"] in self.ix and not o.get("iscrowd")]
        boxes = np.array([[o["bbox"][0], o["bbox"][1], o["bbox"][0] + o["bbox"][2], o["bbox"][1] + o["bbox"][3]] for o in obs], np.float32).reshape(-1, 4)
        cls = np.array([self.ix[o["class"]] for o in obs], np.int64)
        neg = np.array([row["coverage"].get(c, "unknown") in ("exhaustive", "absent") for c in self.names], np.float32)
        for o in row["objects"]:                                   # crowd/group regions are not individually boxed: no negatives there
            if o.get("iscrowd") and o["class"] in self.ix:
                neg[self.ix[o["class"]]] = 0
        if self.train:
            img, boxes, cls = augment(img, boxes, cls, rng)
        h, w = img.shape[:2]
        ok = ((boxes[:, 2] - boxes[:, 0]) * self.size / w > 2) & ((boxes[:, 3] - boxes[:, 1]) * self.size / h > 2) if len(boxes) else np.zeros(0, bool)
        boxes, cls = boxes[ok], cls[ok]
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA if w > self.size else cv2.INTER_LINEAR)
        b = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2 / w, (boxes[:, 1] + boxes[:, 3]) / 2 / h, (boxes[:, 2] - boxes[:, 0]) / w, (boxes[:, 3] - boxes[:, 1]) / h], 1) \
            if len(boxes) else np.zeros((0, 4), np.float32)
        return img, b.astype(np.float32), cls, neg

    def order(self, n: int) -> list[int]:
        """n draws with the table's sampling weights (balancing by sampling, never by copying files)."""
        g = np.random.default_rng(self.seed)
        w = np.array([r.get("weight", 1.0) for r in self.rows], float)
        out: list[int] = []
        while len(out) < n:                                        # weighted without replacement inside each pass
            k = min(len(w), n - len(out)) if w.min() == w.max() else min(max(1, len(w) // 2), n - len(out))
            out += g.choice(len(w), size=k, replace=False, p=w / w.sum()).tolist()
        return out


class _Draws:
    def __init__(self, table: Table, order: list[int]):
        self.t, self.o = table, order

    def __len__(self):
        return len(self.o)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        return self.t.item(self.t.rows[self.o[i]], random.Random(f"{self.t.seed}|{i}"))


def _collate(batch):
    import torch
    x = torch.from_numpy(np.stack([b[0] for b in batch])).permute(0, 3, 1, 2)
    return x, [{"boxes": torch.from_numpy(b[1]), "class_labels": torch.from_numpy(b[2]), "neg_mask": torch.from_numpy(b[3])} for b in batch]


def patch_loss():
    """Coverage-aware VFL: zero the negative term of classes with unknown coverage (positives keep their term)."""
    import torch
    import torch.nn.functional as F
    from transformers.loss import loss_rt_detr as L

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, log=True):
        idx = self._get_source_permutation_idx(indices)
        src = outputs["pred_boxes"][idx]
        tgt = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], 0)
        ious = torch.diag(L.box_iou(L.center_to_corners_format(src.detach()), L.center_to_corners_format(tgt))[0])
        logits = outputs["logits"]
        orig = torch.cat([t["class_labels"][i] for t, (_, i) in zip(targets, indices)])
        tc = torch.full(logits.shape[:2], self.num_classes, dtype=torch.int64, device=logits.device)
        tc[idx] = orig
        target = F.one_hot(tc, self.num_classes + 1)[..., :-1]
        so = torch.zeros_like(tc, dtype=logits.dtype)
        so[idx] = ious.to(so.dtype)
        score = so.unsqueeze(-1) * target
        p = logits.detach().sigmoid()
        weight = self.alpha * p.pow(self.gamma) * (1 - target) + score
        mask = torch.stack([t["neg_mask"] for t in targets]).to(logits)[:, None, :]
        weight = weight * torch.maximum(mask.expand_as(weight), target.to(weight))
        loss = F.binary_cross_entropy_with_logits(logits, score, weight=weight, reduction="none")
        return {"loss_vfl": loss.mean(1).sum() * logits.shape[1] / num_boxes}

    L.RTDetrLoss.loss_labels_vfl = loss_labels_vfl


def build_model(cache: Path):
    import torch
    from transformers import RTDetrForObjectDetection
    names = ontology.classes()
    coco = RTDetrForObjectDetection.from_pretrained(BASE[0], revision=BASE[1], cache_dir=cache, local_files_only=True)
    m = RTDetrForObjectDetection.from_pretrained(BASE[0], revision=BASE[1], cache_dir=cache, local_files_only=True, num_labels=len(names),
                                                 id2label=dict(enumerate(names)), label2id={c: i for i, c in enumerate(names)}, ignore_mismatched_sizes=True)
    pick = torch.tensor([COCO_INIT[c] for c in names])
    with torch.no_grad():                                         # start the new head from the closest COCO class (same for every arm)
        src, dst = dict(coco.named_modules()), dict(m.named_modules())
        for n, mod in dst.items():
            if isinstance(mod, torch.nn.Linear) and mod.out_features == len(names) and src[n].out_features == 80:
                mod.weight.copy_(src[n].weight[pick])
                mod.bias.copy_(src[n].bias[pick])
            elif isinstance(mod, torch.nn.Embedding) and mod.num_embeddings == len(names) + 1:
                mod.weight[:len(names)].copy_(src[n].weight[pick])
    return m


def train(table: Path, root: Path, out: Path, cache: Path, *, seed: int, steps: int, size: int = 512, batch: int = 4, accum: int = 2,
          lr: float = 1e-4, lr_backbone: float = 1e-5, workers: int = 3, log_every: int = 100, save_every: int = 500, max_seconds: float = 0) -> dict:
    import torch
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    from .config import layout, load
    from .evalset3 import guard
    guard(layout(load()), [json.loads(l) for l in open(table, encoding="utf-8")])
    torch.manual_seed(seed)
    patch_loss()
    m = build_model(cache).cuda().train()
    for mod in m.modules():                                        # small batches: keep COCO batch-norm statistics
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.eval()
    bb = [p for n, p in m.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in m.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": lr_backbone}, {"params": rest, "lr": lr}], weight_decay=1e-4)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, s / steps))) * 0.95 + 0.05))
    scaler = torch.amp.GradScaler("cuda")
    ema = {k: v.detach().clone() for k, v in m.state_dict().items()}
    start = 0
    ck = out / "last.pt"
    if ck.exists():
        d = torch.load(ck, map_location="cuda", weights_only=True)
        m.load_state_dict(d["model"]); opt.load_state_dict(d["opt"]); sched.load_state_dict(d["sched"]); scaler.load_state_dict(d["scaler"])
        ema, start = d["ema"], d["step"]
    t = Table(table, root, size, seed)
    ds = _Draws(t, [int(i) for i in t.order(steps * batch * accum)])          # same seed -> same draws, so a resumed run continues exactly
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(start * batch * accum, steps * batch * accum)), batch_size=batch,
                                     num_workers=workers, collate_fn=_collate, persistent_workers=workers > 0, prefetch_factor=2 if workers else None)
    it, t0, hist = iter(dl), time.time(), []
    for step in range(start, steps):
        tot = 0.0
        for _ in range(accum):
            x, y = next(it)
            x = x.cuda(non_blocking=True).float() / 255
            y = [{k: v.cuda() for k, v in r.items()} for r in y]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = m(pixel_values=x, labels=y).loss / accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            scaler.scale(loss).backward()
            tot += float(loss.detach())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 0.1)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        d = 0.999 * (1 - math.exp(-(step + 1) / 300))
        with torch.no_grad():
            for k, v in m.state_dict().items():
                ema[k].mul_(d).add_(v, alpha=1 - d) if v.dtype.is_floating_point else ema[k].copy_(v)
        if (step + 1) % log_every == 0:
            hist.append({"step": step + 1, "loss": round(tot, 3), "s": round(time.time() - t0, 1)})
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(hist[-1]) + "\n")
        if (step + 1) % save_every == 0 and step + 1 < steps:
            tmp = out / "last.pt.tmp"
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "ema": ema, "step": step + 1}, tmp)
            tmp.replace(ck)
        if max_seconds and time.time() - t0 > max_seconds:
            return {"stopped_at": step + 1, "seconds": time.time() - t0, "peak_mb": torch.cuda.max_memory_allocated() / 1e6}
    m.load_state_dict(ema)
    m.half().save_pretrained(out / "model")
    res = {"table": str(table), "seed": seed, "steps": steps, "size": size, "batch": batch * accum, "seconds": round(time.time() - t0, 1),
           "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6), "base": BASE, "history": hist[-3:]}
    (out / "done.json").write_text(json.dumps(res, indent=1))
    ck.unlink(missing_ok=True)
    return res
