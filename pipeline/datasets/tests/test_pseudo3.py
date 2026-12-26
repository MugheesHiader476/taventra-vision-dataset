from ssds import pseudo3 as P

THR = {c: {"hi": 0.5, "lo": 0.2} for c in P.ontology.classes()}


def test_uncertain_box_makes_class_unknown_and_human_labels_win():
    row = {"sample_id": "s", "objects": [{"class": "person", "bbox": [0, 0, 50, 100], "provenance": "source_provided"}], "coverage": {"chair": "exhaustive"}}
    prop = [{"class": "person", "bbox": [1, 0, 50, 100], "score": 0.9}, {"class": "person", "bbox": [200, 0, 50, 100], "score": 0.8}, {"class": "chair", "bbox": [300, 0, 50, 50], "score": 0.9},
            {"class": "dining_table", "bbox": [100, 100, 80, 50], "score": 0.3}, {"class": "cup", "bbox": [120, 90, 12, 12], "score": 0.6}]
    r = P.label(row, prop, THR)
    assert [o["class"] for o in r["objects"]] == ["person", "person", "cup"]
    assert r["coverage"]["dining_table"] == "unknown" and r["coverage"]["person"] == "exhaustive" and r["coverage"]["chair"] == "exhaustive"


def test_calibration_reaches_the_requested_precision():
    truth, prop = [], {}
    for i in range(40):
        truth.append({"sample_id": str(i), "objects": [{"class": "chair", "bbox": [0, 0, 50, 50]}]})
        prop[str(i)] = [{"class": "chair", "bbox": [0, 0, 50, 50], "score": 0.4 + i / 100}, {"class": "chair", "bbox": [200, 200, 50, 50], "score": 0.3}]
    t = P.calibrate(truth, prop)["chair"]
    assert 0.3 < t["hi"] <= 0.4 and t["precision_at_hi"] == 1 and t["recall_at_hi"] == 1
    assert P.calibrate(truth, prop)["booth"]["hi"] == 0.7


def test_missing_proposals_and_poorly_found_classes_are_never_called_complete():
    from ssds import ontology, pseudo3
    thr = {c: {"hi": 0.5, "lo": 0.2, "found": 0.6} for c in ontology.classes()}
    row = {"objects": [], "coverage": {"person": "exhaustive"}}
    r = pseudo3.label(row, None, thr)
    assert r["coverage"]["person"] == "exhaustive" and r["coverage"]["booth"] == "unknown" and r["objects"] == []
    box = [{"class": "chair", "bbox": [10, 10, 50, 50], "score": 0.9}]
    assert pseudo3.label(row, box, thr)["coverage"]["chair"] == "exhaustive"
    r = pseudo3.label(row, box, thr, min_found=0.85)
    assert r["coverage"]["chair"] == "unknown" and r["coverage"]["sofa"] == "exhaustive" and len(r["objects"]) == 1
