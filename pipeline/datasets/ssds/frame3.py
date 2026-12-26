"""Zero-shot framing and camera-height tags (SigLIP, Apache-2.0) plus image embeddings for duplicate search.
Tags are ai_candidate metadata used to rank and audit images. They are never exported as labels."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

from .manifest import append_jsonl, read_jsonl

MODEL, REV = "google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
FRAMING = {
    "wide_dining": ["a wide view of a restaurant dining room with many tables and chairs", "a cafeteria hall with rows of tables and people eating",
                    "a food court seating area", "the interior of a cafe with several tables", "a restaurant terrace with several tables"],
    "table_group": ["a group of people sitting around a restaurant table", "friends eating dinner together at a table in a restaurant"],
    "bar_counter": ["people sitting at a bar counter with stools", "a bar with a counter and bottles"],
    "service": ["a waiter serving a table in a restaurant", "a restaurant worker cleaning a table"],
    "food_closeup": ["a close-up photo of a plate of food", "a close-up of a drink on a table"],
    "table_top": ["a restaurant table with plates and glasses seen from above, no people"],
    "exterior": ["the exterior of a restaurant building seen from the street", "a shop front with a sign"],
    "kitchen": ["cooks working in a commercial kitchen", "a home kitchen"],
    "portrait": ["a close-up portrait of a person", "a selfie"],
    "domestic": ["a family eating at a dining table at home", "a living room in a house"],
    "event": ["a conference meeting room with people at tables", "a wedding reception hall", "people on a stage"],
    "other": ["a landscape", "a sign with text", "an office desk with a computer", "a street with cars", "an animal", "a sports event"],
}
ANGLE = {"high": ["a photo of a restaurant taken from a high angle looking down at the tables", "a security camera view of a room from the ceiling",
                  "a view of a dining hall from an upstairs balcony"],
         "top_down": ["a top-down flat lay photo of a table"],
         "eye": ["an eye-level photo of people in a restaurant", "a photo taken by a person sitting at a table"]}


def score(items: list[tuple[str, Path]], out: Path, emb_out: Path, cache: Path, batch: int = 32) -> dict:
    """items: (id, image path). Appends {id, framing, framing_p, angle, angle_p} and saves float16 embeddings."""
    import torch
    from PIL import Image, ImageFile
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoProcessor
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    done = {r["id"] for r in read_jsonl(out)}
    todo = [(i, p) for i, p in items if i not in done]
    if not todo:
        return {"scored": 0}
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, cache_dir=cache, local_files_only=True)
    m = AutoModel.from_pretrained(MODEL, revision=REV, cache_dir=cache, local_files_only=True, torch_dtype=torch.float16).cuda().eval()

    class D(Dataset):
        def __len__(self):
            return len(todo)

        def __getitem__(self, k):
            im = Image.open(todo[k][1])
            im.draft("RGB", (448, 448))
            return k, np.asarray(im.convert("RGB").resize((224, 224), Image.BICUBIC), np.uint8)

    def text(d):
        keys, flat = list(d), [(k, f"This is a photo of {p}." if not p.startswith(("a photo", "a view")) else p) for k in d for p in d[k]]
        e = m.get_text_features(**proc(text=[t for _, t in flat], padding="max_length", return_tensors="pt").to("cuda"))
        e = e / e.norm(dim=-1, keepdim=True)
        c = torch.stack([e[[i for i, (k, _) in enumerate(flat) if k == q]].mean(0) for q in keys])
        return keys, (c / c.norm(dim=-1, keepdim=True)).float()

    ids, embs = [], []
    with torch.no_grad():
        fk, fe = text(FRAMING)
        ak, ae = text(ANGLE)
        for ks, x in DataLoader(D(), batch_size=batch, num_workers=4):
            x = ((x.permute(0, 3, 1, 2).cuda().float() / 255 - 0.5) / 0.5).half()
            e = m.get_image_features(pixel_values=x).float()
            e = e / e.norm(dim=-1, keepdim=True)
            pf, pa = (e @ fe.T * 60).softmax(-1).cpu(), (e @ ae.T * 60).softmax(-1).cpu()
            recs = []
            for j, k in enumerate(ks.tolist()):
                f, a = pf[j], pa[j]
                recs.append({"id": todo[k][0], "framing": fk[int(f.argmax())], "framing_p": {q: round(float(v), 3) for q, v in zip(fk, f) if v > 0.02},
                             "angle": ak[int(a.argmax())], "angle_p": {q: round(float(v), 3) for q, v in zip(ak, a)}})
                ids.append(todo[k][0])
            embs.append(e.half().cpu().numpy())
            append_jsonl(out, recs)
    E = np.concatenate(embs)
    if emb_out.exists():
        old = np.load(emb_out)
        ids, E = old["ids"].tolist() + ids, np.concatenate([old["emb"], E])
    tmp = emb_out.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.array(ids), emb=E)
    tmp.replace(emb_out)
    return {"scored": len(todo)}
