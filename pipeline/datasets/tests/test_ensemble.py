import pytest

from ssds import ensemble as E


def test_wbf_fuses_agreeing_boxes_and_downweights_single_model():
    pm = {"a": [{"class": "person", "bbox": [0, 0, 10, 10], "score": 0.9}, {"class": "cup", "bbox": [50, 50, 5, 5], "score": 0.8}],
          "b": [{"class": "person", "bbox": [2, 0, 10, 10], "score": 0.6}]}
    f = {x["class"]: x for x in E.fuse(pm)}
    p = f["person"]
    assert p["models"] == ["a", "b"] and p["agreement"] == "all_models"
    assert p["bbox"][0] == pytest.approx((0.9 * 0 + 0.6 * 2) / 1.5)          # score-weighted mean
    assert p["score"] == pytest.approx(0.75)
    c = f["cup"]
    assert c["agreement"] == "single_model" and c["score"] == pytest.approx(0.4) and c["mean_model_score"] == 0.8
    assert [d["class"] for d in E.disagreements(E.fuse(pm))] == ["cup"]
    assert all(x["provenance"] == "ai_ensemble_candidate" for x in f.values())


def test_classes_never_merge_and_nms_keeps_top_box():
    pm = {"a": [{"class": "cup", "bbox": [0, 0, 10, 10], "score": 0.9}], "b": [{"class": "glass", "bbox": [0, 0, 10, 10], "score": 0.9}]}
    assert len(E.fuse(pm)) == 2
    pm2 = {"a": [{"class": "cup", "bbox": [0, 0, 10, 10], "score": 0.9}], "b": [{"class": "cup", "bbox": [1, 0, 10, 10], "score": 0.5}]}
    n = E.fuse(pm2, method="nms")[0]
    assert n["bbox"] == [0, 0, 10, 10] and n["score"] == 0.9


def _write(path, rows):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_ensemble_eval_uses_same_images_and_scorer(lay):
    from ssds import benchmark as B
    sid = "openimages_v7:validation:x1"
    ref = {"sample_id": sid, "coverage": {"person": "exhaustive", "cup": "unknown"},
           "objects": [{"class": "person", "bbox": [0, 0, 10, 10], "iscrowd": False}]}
    _write(lay.path("normalized") / "openimages_v7.jsonl", [ref])
    bd = lay.path("candidates") / "benchmark"
    _write(bd / "a.jsonl", [{"sample_id": sid, "objects": [{"class": "person", "bbox": [0, 0, 10, 10], "score": 0.9},
                                                           {"class": "cup", "bbox": [30, 30, 5, 5], "score": 0.9}]}])
    _write(bd / "b.jsonl", [{"sample_id": sid, "objects": [{"class": "person", "bbox": [1, 0, 10, 10], "score": 0.8}]}])
    cfg = {"benchmark": {"ensembles": {"ab": {"members": ["a", "b"]}}}}
    r = B.ensemble_eval(cfg, lay, ["person", "cup"], bootstrap=0)
    assert set(r["runs"]) == {"ens_wbf_ab", "ens_nms_ab"}
    p = r["scores"]["per_model"]["ens_wbf_ab"]
    assert p["person"]["n_refs"] == 1 and p["person"]["AP50"] == pytest.approx(1.0)
    assert p["cup"] == {"scorable_images": 0}                      # unknown coverage never scores
    _write(bd / "b.jsonl", [])                                    # members on different images -> refuse
    with pytest.raises(RuntimeError):
        B.ensemble_eval(cfg, lay, ["person"], bootstrap=0)


def test_scene2_replay_matches_decide_and_floor_controls_abstention():
    from ssds import scene2 as S
    scores = {k: 0.001 for k in S.GROUP}
    scores["restaurant_dining"] = 0.004
    rec = dict(S.decide(scores, set()), scores=scores)
    assert rec["scene"] == "unknown"                                   # below the 0.05 floor -> abstain
    assert S._replay(rec, 0.05, 0.02)["scene"] == rec["scene"]
    r0 = S._replay(rec, 0.0, 0.0)
    assert r0["scene"] == "restaurant_dining" and r0["restaurant_specific_candidate"] is True
