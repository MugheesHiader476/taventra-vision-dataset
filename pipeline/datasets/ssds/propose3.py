"""Open-vocabulary box proposals (LLMDet-L, Apache-2.0). Output is ai_candidate only: test, validation and reviewed training
labels exist only after independent agent review. Class phrases map to the project ontology; per-class NMS merges synonyms."""
from __future__ import annotations
import time
from pathlib import Path

from .manifest import append_jsonl, read_jsonl

MODEL, REV = "iSEE-Laboratory/llmdet_large", "bec37f296f05b22f6c6b39bc05a6c611239f4e31"
PHRASES = {
    "person": "person", "dining table": "dining_table", "chair": "chair", "stool": "chair", "restaurant booth seat": "booth", "bench": "bench",
    "sofa": "sofa", "bar counter": "counter", "service counter": "counter", "plate": "plate", "bowl": "bowl", "cup": "cup", "drinking glass": "glass",
    "wine glass": "glass", "bottle": "bottle", "fork": "cutlery", "knife": "cutlery", "spoon": "cutlery", "tray": "tray", "food": "food_item",
    "takeout box": "food_container", "cooking pot": "food_container", "mop": "cleaning_equipment", "broom": "cleaning_equipment",
    "bucket": "cleaning_equipment", "spray bottle": "cleaning_equipment", "oven": "kitchen_equipment", "refrigerator": "kitchen_equipment",
    "coffee machine": "kitchen_equipment"}
FLOOR = 0.12                                      # stored floor; review and pseudo-label thresholds are chosen later


def nms(boxes, scores, thr: float):
    import torch
    from torchvision.ops import nms as _n
    return _n(torch.tensor(boxes), torch.tensor(scores), thr).tolist() if boxes else []


def _low_memory_attention(self, value, value_spatial_shapes, value_spatial_shapes_list, level_start_index, sampling_locations, attention_weights, im2col_step):
    """Same result as transformers' MultiScaleDeformableAttention, but levels and query chunks are summed one at a time (4 GB GPU)."""
    import torch
    import torch.nn.functional as F
    B, _, H, D = value.shape
    _, Q, H, nl, npt, _ = sampling_locations.shape
    out = value.new_zeros(B * H, D, Q)
    w = attention_weights.transpose(1, 2).reshape(B * H, 1, Q, nl, npt)
    for l, ((h, wd), v) in enumerate(zip(value_spatial_shapes_list, value.split([a * b for a, b in value_spatial_shapes_list], dim=1))):
        v = v.flatten(2).transpose(1, 2).reshape(B * H, D, h, wd)
        g = (2 * sampling_locations[:, :, :, l] - 1).transpose(1, 2).flatten(0, 1)
        for s in range(0, Q, 6000):
            e = s + 6000
            out[:, :, s:e] += (F.grid_sample(v, g[:, s:e].to(v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False) * w[:, :, s:e, l]).sum(-1).to(out.dtype)
    return out.view(B, H * D, Q).transpose(1, 2).contiguous()


class Proposer:
    def __init__(self, cache: Path, short: int = 800, long: int = 1200):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from transformers.models.mm_grounding_dino import modeling_mm_grounding_dino as MG
        MG.MultiScaleDeformableAttention.forward = _low_memory_attention
        self.t = torch
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REV, cache_dir=cache, local_files_only=True)
        self.proc.image_processor.size = {"shortest_edge": short, "longest_edge": long}
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, revision=REV, cache_dir=cache, local_files_only=True, torch_dtype=torch.float16).cuda().eval()
        self.text = " . ".join(PHRASES) + " ."
        self.phr = list(PHRASES)
        # token -> phrase index, from character offsets of the exact text (no fuzzy string matching of decoded tokens)
        enc = self.proc.tokenizer(self.text, return_offsets_mapping=True)
        spans, pos = [], 0
        for p in self.phr:
            s = self.text.index(p, pos)
            spans.append((s, s + len(p)))
            pos = s + len(p)
        self.tok = [next((i for i, (a, b) in enumerate(spans) if s < b and e > a), -1) if e > s else -1 for s, e in enc["offset_mapping"]]

    def __call__(self, path: Path) -> tuple[list[dict], int, int]:
        from PIL import Image
        t = self.t
        im = Image.open(path).convert("RGB")
        W, H = im.size
        x = self.proc(images=im, text=self.text, return_tensors="pt").to("cuda")
        with t.no_grad(), t.autocast("cuda", dtype=t.float16):
            o = self.m(**x)
        logit, box = o.logits[0].float().sigmoid(), o.pred_boxes[0].float()
        per = t.zeros(logit.shape[0], len(self.phr), device=logit.device)
        for k, i in enumerate(self.tok):
            if i >= 0:
                per[:, i] = t.maximum(per[:, i], logit[:, k])
        q, c = (per > FLOOR).nonzero(as_tuple=True)
        by: dict[str, tuple[list, list, list]] = {}
        for a, b in zip(q.tolist(), c.tolist()):
            cx, cy, w, h = box[a].tolist()
            bx = [max(0, (cx - w / 2) * W), max(0, (cy - h / 2) * H), min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H)]
            if bx[2] - bx[0] < 3 or bx[3] - bx[1] < 3:
                continue
            e = by.setdefault(PHRASES[self.phr[b]], ([], [], []))
            e[0].append(bx); e[1].append(float(per[a, b])); e[2].append(self.phr[b])
        out = []
        for cls, (bs, ss, ps) in by.items():
            for i in nms(bs, ss, 0.6 if cls in ("person", "chair") else 0.5):
                x0, y0, x1, y1 = bs[i]
                out.append({"class": cls, "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)], "score": round(ss[i], 3), "phrase": ps[i]})
        return sorted(out, key=lambda d: -d["score"]), W, H


def run(items: list[tuple[str, Path]], out: Path, cache: Path, chunk: int = 5) -> dict:
    done = {r["id"] for r in read_jsonl(out)}
    todo = [i for i in items if i[0] not in done]
    if not todo:
        return {"proposed": 0}
    p, buf, t0 = Proposer(cache), [], time.time()
    for k, (i, path) in enumerate(todo):
        obj, W, H = p(path)
        buf.append({"id": i, "width": W, "height": H, "model": MODEL, "revision": REV, "provenance": "ai_candidate", "objects": obj})
        if len(buf) == chunk or k == len(todo) - 1:
            append_jsonl(out, buf)
            buf = []
    return {"proposed": len(todo), "s_per_image": round((time.time() - t0) / len(todo), 2)}
