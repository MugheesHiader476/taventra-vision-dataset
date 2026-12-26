"""Agent review: validation, independent merge, blind dispute resolution."""
import copy

from ssds import review3 as R

REC = {"key": "k", "width": 640, "height": 480, "scale": 2.0, "render": [1280, 960], "boxes": [
    {"n": 1, "class": "person", "bbox": [10, 10, 50, 100], "score": .9}, {"n": 2, "class": "dining_table", "bbox": [40, 80, 100, 60], "score": .9},
    {"n": 3, "class": "chair", "bbox": [200, 80, 50, 60], "score": .9}]}
V = {"height": "eye", "light": "normal", "crowding": "low", "occlusion": "low", "venue": "restaurant"}
A = {"image": "k", "usable": True, "reject": [], "relabel": {}, "fix": {}, "add": [], "posture": {"seated": [1]}, "tables": {"2": {"state": "occupied", "people": [1]}}, "view": V, "incomplete": []}


def test_validation_rules():
    assert R.problems(REC, A) == []
    bad = copy.deepcopy(A)
    bad["posture"] = {"standing": [1]}
    assert any("not seated" in m for m in R.problems(REC, bad))
    bad["tables"]["2"] = {"state": "empty", "people": [1]}
    assert any("must list none" in m for m in R.problems(REC, bad))
    del bad["tables"]["2"]
    assert any("missing ['2']" in m for m in R.problems(REC, bad))
    assert R.problems(REC, {"image": "k", "usable": False}) == []


def test_identical_answers_need_no_third_agent():
    m, d = R.merge(REC, A, copy.deepcopy(A))
    assert d == [] and set(m["objects"]) == {"1", "2", "3"} and m["objects"]["2"]["people"] == ["1"]


def test_added_boxes_match_and_leftovers_are_disputed():
    a, b = copy.deepcopy(A), copy.deepcopy(A)
    a["add"] = [{"class": "chair", "box": [800, 200, 900, 400]}, {"class": "cup", "box": [100, 100, 130, 130]}]
    b["add"] = [{"class": "chair", "box": [804, 204, 904, 404]}]
    m, d = R.merge(REC, a, b)
    assert m["objects"]["m1"]["bbox"] == [401.0, 101.0, 50.0, 100.0]
    assert [x["key"] for x in d] == ["x2"] and d[0]["type"] == "exists"


def test_resolution_keeps_tables_consistent():
    b = copy.deepcopy(A)
    b["reject"], b["posture"], b["tables"] = [1], {}, {"2": {"state": "empty", "people": []}}
    m, d = R.merge(REC, A, b)
    qs = R.disputes(REC, m, d, "s")
    pick = {}
    for q in qs:                                              # third agent: the person is not there, but keeps the 'occupied' option
        want = "reject" if q["type"] == "exists" else next(o for o in q["options"] if o["state"] == "occupied")
        pick[str(q["d"])] = q["options"].index(want) + 1
    out = R.resolve(REC, m, qs, {"choices": pick})
    assert "1" not in out["objects"] and out["objects"]["2"]["state"] == "unknown" and out["objects"]["2"]["people"] == []


def test_duplicate_proposals_of_one_seat_are_suppressed():
    o = [{"class": "chair", "bbox": [0, 0, 50, 50], "score": .8}, {"class": "sofa", "bbox": [1, 1, 50, 50], "score": .5}, {"class": "cup", "bbox": [0, 0, 5, 5], "score": .9}]
    assert [x["class"] for x in R.initial(o)] == ["chair"]
