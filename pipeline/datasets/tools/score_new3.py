"""Framing/angle tags and embeddings for every downloaded CommonCatalog image that is not scored yet."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, frame3 as F  # noqa: E402

lay = C.layout(C.load())
rows = [json.loads(l) for l in open(lay.root / "raw/commoncatalog_cc_by/metadata/licence_checks.jsonl")]
items = [(f"commoncatalog_cc_by:{r['photo_id']}", lay.root / r["path"]) for r in rows if r["result"] == "ok"]
print(F.score(items, lay.root / "v3/framing_new.jsonl", lay.root / "v3/siglip_new.npz", lay.root / "models/hf/hub"))
