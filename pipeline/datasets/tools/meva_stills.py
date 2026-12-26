"""MEVA stills: every clip of the evaluation camera, a spread of clips from the training cameras."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssds import config as C, meva3 as M  # noqa: E402

lay = C.layout(C.load())
for cam, step in ((M.EVAL_CAMERAS[0], 1), (M.TRAIN_CAMERAS[0], 2), (M.TRAIN_CAMERAS[1], 3), (M.TRAIN_CAMERAS[2], 3)):
    print(M.stills(lay, cam, step), flush=True)
