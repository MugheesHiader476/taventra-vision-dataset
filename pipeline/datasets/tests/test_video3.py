from ssds import video3 as V


def _walk(x0, x1, frames, h=200):
    n = len(frames)
    return {f: ([x0 + (x1 - x0) * k / n, 300 - h, x0 + (x1 - x0) * k / n + 80, 300], 0.9) for k, f in enumerate(frames)}


def test_two_people_keep_their_ids_through_a_short_gap():
    fr = list(range(0, 300, 6))
    a, b = _walk(0, 300, fr), _walk(900, 600, fr)
    frames = {f: [a[f], b[f]] if not 120 <= f < 138 else [b[f]] for f in fr}
    t = V.track(frames)
    truth = {1: {f: a[f][0] for f in fr}, 2: {f: b[f][0] for f in fr}}
    s = V.score_tracks(t, truth)
    assert len(t) == 2 and s["id_changes"] == 0 and s["never_found"] == 0 and s["covered_frames"] == s["frames"] - 3


def test_sitting_down_is_an_event_and_walking_is_not():
    fr = list(range(0, 600, 6))
    sit = {f: [100, 100 if f < 300 else min(170, 100 + (f - 300) * 2), 190, 300] for f in fr}
    walk = {f: [v for v in _walk(0, 500, fr)[f][0]] for f in fr}
    ev = V.events({1: sit, 2: walk})
    assert [(e["kind"], e["track"]) for e in ev] == [("sit", 1)]
    r = V.score_events(ev, [{"kind": "sit", "actor": 7, "start": 300, "end": 340}], {1: sit, 2: walk}, {7: sit})
    assert r["sit"] == {"truth": 1, "found": 1, "predicted": 1} and r["stand"]["predicted"] == 0


def test_both_kpf_quoting_styles_are_read(tmp_path):
    A = {"types": "- {'types': {'cset3': {'person': 1.0}, 'id1': 5}}\n- {'types': {'cset3': {'other': 1.0}, 'id1': 6}}\n",
         "geom": "- {'geom': {'g0': '1 2 3 4', 'id0': 1, 'id1': 5, 'keyframe': True, 'ts0': 9}}\n- {'geom': {'g0': '1 2 3 4', 'id0': 2, 'id1': 6, 'keyframe': True, 'ts0': 9}}\n",
         "activities": "- {'act': {'act2': {'person_sits_down': 1.0}, 'actors': [{'id1': 5, 'timespan': [{'tsr0': [7, 9]}]}], 'id2': 1}}\n"}
    B = {"types": '- { meta: "x" }\n- { types: { id1: 5, cset3: { person: 1.0 } } }\n', "geom": "- { geom: {id1: 5, id0: 1, ts0: 9, ts1: 0.3, g0: 1 2 3 4, keyframe: true } }\n",
         "activities": '- { meta: "person_sits_down 1 instances" }\n- { act: { act2: { person_sits_down: 1.0 }, id2: 1, timespan: [{ tsr0: [7, 9] }], actors: [{ id1: 5, timespan: [{ tsr0: [7, 9] }] }] } }\n'}
    for n, files in (("a", A), ("b", B)):
        for k, x in files.items():
            (tmp_path / f"kw.{n}.school.G421.{k}.yml").write_text(x)
        assert V.read_kpf(tmp_path, n) == ({5: {9: [1.0, 2.0, 3.0, 4.0]}}, [{"kind": "sit", "actor": 5, "start": 7, "end": 9}])
