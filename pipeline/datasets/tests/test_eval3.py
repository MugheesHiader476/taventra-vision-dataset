import numpy as np

from ssds import eval3 as E

T = [{"sample_id": "a", "width": 200, "height": 200, "incomplete": [], "objects": [
        {"class": "dining_table", "bbox": [50, 100, 80, 50], "state": "occupied", "people": ["1"]}, {"class": "person", "bbox": [60, 60, 40, 60], "posture": "seated"}]},
     {"sample_id": "b", "width": 200, "height": 200, "incomplete": ["cup"], "objects": [{"class": "dining_table", "bbox": [10, 10, 80, 50], "state": "empty", "people": []},
        {"class": "person", "bbox": [150, 20, 30, 100], "posture": "standing"}, {"class": "cup", "bbox": [20, 20, 5, 5]}]}]
P = {r["sample_id"]: [dict(o, score=0.9) for o in r["objects"]] for r in T}


def test_perfect_predictions_score_one():
    ev = E.evaluate(T, P, {c: 0.5 for c in ("person", "dining_table", "chair")})
    s = E.summary(ev)
    assert s["AP50/person"] == 1 and s["AP/dining_table"] == 1
    assert s["table_state_accuracy"] == 1 and s["guest_count_mae"] == 0 and s["posture_balanced_accuracy"] == 1


def test_tiny_objects_and_incomplete_classes_are_ignored():
    p = {"b": [{"class": "cup", "score": .9, "bbox": [20, 20, 5, 5]}, {"class": "cup", "score": .8, "bbox": [100, 100, 30, 30]}]}
    m = E.match(T, p, "cup")
    assert m["npos"].sum() == 0 and set(m["t"][:, 0]) == {-1}


def test_false_and_missing_boxes_lower_ap():
    p = {"a": [{"class": "person", "score": .9, "bbox": [0, 0, 20, 20]}, {"class": "person", "score": .5, "bbox": [60, 60, 40, 60]}]}
    assert abs(E.ap(E.match(T, p, "person")) - 0.5 * 51 / 101) < 1e-6


def test_bootstrap_of_identical_arms_has_zero_difference():
    ev = E.evaluate(T, P)
    c = E.compare([ev], [ev], ["person", "dining_table"], 2, reps=20)
    assert c["macro_AP50"]["diff"] == 0 and c["macro_AP50"]["diff_ci"] == [0, 0]


def test_missed_table_counts_as_wrong_state():
    ev = E.evaluate(T, {"a": P["a"]}, {c: 0.5 for c in ("person", "dining_table")})
    assert E.summary(ev)["table_state_accuracy"] == 0.5
    assert np.isclose(E.summary(ev)["empty_recall"], 0)


def test_label_agreement_counts_missing_extra_and_state():
    lab = [dict(T[0], objects=T[0]["objects"] + [{"class": "chair", "bbox": [0, 0, 30, 30]}])]
    ref = [dict(T[0], objects=[dict(T[0]["objects"][0], state="empty"), T[0]["objects"][1], {"class": "plate", "bbox": [0, 0, 30, 30]}])]
    a = E.label_agreement(lab, ref)
    assert a["all"]["matched"] == 2 and a["all"]["only_labels"] == 1 and a["all"]["only_reference"] == 1
    assert a["box75"] == 1 and a["table_state_agreement"] == 0
