"""Download the evaluation-camera clips with the most annotated sit/stand events:  meva_clips.py [number of clips]"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, meva3 as M  # noqa: E402

lay = C.layout(C.load())
n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
ev = {}
for p in (lay.path("raw") / "meva/annotations").glob("*school.G421.activities.yml"):
    k = re.sub(r"^kwt?\.", "", p.name).replace(".activities.yml", "")
    ev[k] = max(ev.get(k, 0), len(re.findall(r"person_(?:sits_down|stands_up)", p.read_text())))
keys = {re.sub(r"\.r\d+\.avi$", "", k.rsplit("/", 1)[-1]): k for k in M.clips(lay, "school.G421")}
best = sorted((k for k in ev if ev[k] and k in keys), key=lambda k: (-ev[k], k))[:n]
print(len(ev), "annotated clips;", len(best), "chosen:", {k: ev[k] for k in best}, flush=True)
print(M.fetch_clips(lay, [keys[k] for k in best]))
