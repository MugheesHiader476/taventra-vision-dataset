import json

import numpy as np
import pytest

from ssds import evalset3 as V


class Lay:
    def __init__(self, root):
        self.root = root

    def path(self, n):
        p = self.root / n
        p.mkdir(exist_ok=True)
        return p


def _set(tmp_path):
    (tmp_path / "i.jpg").write_bytes(b"image")
    t = tmp_path / "truth.jsonl"
    t.write_text(json.dumps({"sample_id": "s1", "path": "i.jpg", "group": "flickr:a", "objects": []}) + "\n")
    return Lay(tmp_path), t


def test_lock_detects_changed_labels_and_images(tmp_path):
    lay, t = _set(tmp_path)
    V.lock(lay, t)
    V.verify(lay)
    with pytest.raises(FileExistsError):
        V.lock(lay, t)
    (tmp_path / "i.jpg").write_bytes(b"other")
    with pytest.raises(RuntimeError):
        V.verify(lay)


def test_guard_refuses_id_bytes_and_group(tmp_path):
    lay, t = _set(tmp_path)
    V.guard(lay, [{"sample_id": "s1"}])                                    # nothing locked yet
    d = V.lock(lay, t)
    sha = json.loads((lay.path("manifests") / V.LOCK).read_text())["images"]["s1"]
    assert d["n"] == 1
    for bad in ({"sample_id": "s1"}, {"sample_id": "x", "sha256": sha}, {"sample_id": "x", "group": "flickr:a"}):
        with pytest.raises(PermissionError):
            V.guard(lay, [bad])
    V.guard(lay, [{"sample_id": "x", "group": "flickr:b", "sha256": "0"}])


def test_groups_merge_near_duplicates_and_choice_keeps_groups_together():
    rec = [{"id": str(i), "author": a, "framing": "wide_dining", "angle": "eye"} for i, a in enumerate("aabcd")]
    e = np.eye(5, dtype=np.float32)
    e[3] = e[2]                                                            # b and c look the same
    g = V.groups(rec, [str(i) for i in range(5)], e)
    assert g["0"] == g["1"] and g["2"] == g["3"] and g["0"] != g["2"]
    out = V.choose(rec, g, 3, 2, 1.0)
    for x, y in (("0", "1"), ("2", "3")):
        assert out.get(x) == out.get(y) or None in (out.get(x), out.get(y))
