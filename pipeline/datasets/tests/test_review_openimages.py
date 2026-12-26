import json

from ssds import review2


def _w(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_extend_openimages_items_by_coverage_and_idempotent(lay):
    coco_item = {"item_id": "c1", "sample_id": "coco2017:val2017:1", "kind": "random_audit", "priority": 40, "reason": "x", "payload": {}}
    _w(lay.path("review_pending") / "queue.jsonl", [coco_item])
    t, v = "openimages_v7:test:a", "openimages_v7:validation:b"
    cov = {c: "unknown" for c in review2.OI_REVIEW_CLASSES}
    _w(lay.path("normalized") / "openimages_v7.jsonl", [
        {"sample_id": t, "coverage": dict(cov, person="exhaustive"), "objects": [
            {"class": "person", "bbox": [0, 0, 10, 10], "iscrowd": 0}, {"class": "chair", "bbox": [50, 50, 10, 10], "iscrowd": 0}]},
        {"sample_id": v, "coverage": cov, "objects": [{"class": "chair", "bbox": [0, 0, 100, 100], "iscrowd": 1}]}])
    _w(lay.path("processed") / "samples.jsonl", [
        {"sample_id": t, "source": "openimages_v7", "split_source": "test", "scene_source_labels": ["restaurant_dining"]},
        {"sample_id": v, "source": "openimages_v7", "split_source": "validation", "scene_source_labels": []}])
    m = {"model": "m", "model_revision": "r"}
    _w(lay.path("candidates") / "rtdetr_openimages.jsonl", [
        dict(m, sample_id=t, objects=[{"class": "person", "bbox": [0, 0, 10, 10], "score": 0.95},     # matches source -> nothing
                                      {"class": "person", "bbox": [80, 80, 10, 10], "score": 0.9},    # exhaustive, unmatched -> missing label
                                      {"class": "person", "bbox": [30, 0, 10, 10], "score": 0.6},     # exhaustive, < 0.8 -> nothing
                                      {"class": "chair", "bbox": [50, 50, 10, 10], "score": 0.9},     # unknown but matches source box -> nothing
                                      {"class": "cup", "bbox": [20, 20, 5, 5], "score": 0.7},         # unknown, locked+restaurant -> eval_locked
                                      {"class": "cup", "bbox": [40, 40, 5, 5], "score": 0.3}]),       # below candidate threshold
        dict(m, sample_id=v, objects=[{"class": "chair", "bbox": [10, 10, 20, 20], "score": 0.9},     # inside group-of region -> absorbed
                                      {"class": "bowl", "bbox": [200, 200, 20, 20], "score": 0.8}])])  # unknown, not restaurant -> P2
    r = review2.extend_openimages(lay)
    assert r["by_kind"] == {"possible_missing_source_label": 1, "eval_locked": 1, "coverage_unknown": 1}
    assert r["coco_items_kept"] == 1
    r2 = review2.extend_openimages(lay)                                  # idempotent
    assert r2["openimages_items"] == 3
    q = [json.loads(l) for l in (lay.path("review_pending") / "queue.jsonl").read_text().splitlines()]
    assert len(q) == 4 and q[0]["item_id"] == "c1"
    tiers = {i["kind"]: review2.tier_of(i) for i in q}
    assert tiers == {"random_audit": "P3", "possible_missing_source_label": "P1", "eval_locked": "P0", "coverage_unknown": "P2"}
    assert all(i["payload"]["candidate"]["provenance"] == "ai_candidate" for i in q[1:])
