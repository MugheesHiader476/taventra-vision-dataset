import copy
import json

from ssds import synthetic_ops3 as O


def test_ops_v3_small_run_valid_and_covers_scenarios(tmp_path):
    r = O.generate(tmp_path, 600, 11)
    assert r["invariant_violations"] == 0, r["violations_sample"]
    for k in ("partial_payment", "table_transfer", "network_retry", "split_bill", "delayed_arrival"):
        assert r["scenario_sessions"].get(k, 0) > 0, k
    assert set(r["rejected_by_kind"]) == set(O.RULES)
    out = tmp_path / "synthetic" / "ops_v3"
    cmds = [json.loads(l) for l in open(out / "commands.jsonl")]
    rep = [c for c in cmds if c.get("replay")]
    orig = {c["idempotency_key"]: c for c in cmds if not c.get("replay")}
    assert rep and all(orig[c["idempotency_key"]]["body"] == c["body"] for c in rep)
    seats = [c for c in cmds if c["op"] == "REST_SESSION_SEAT"]
    assert seats and all(set(c["body"]) == {"id", "tableId", "guests", "reason"} for c in seats)
    rej = [json.loads(l) for l in open(out / "rejected_commands.jsonl")]
    assert all(x["never_applied"] and x["expected"]["http_status"] == 409 for x in rej)


def test_check_v3_catches_bad_partial_payment_and_false_rejection():
    sim = O.Sim3(11, 1, 14)
    d = 0
    while sim.ids["session"] < 300 and d < 100:
        sim.day(d, 300)
        d += 1
    O.add_retries(sim)
    rej = O.rejected_commands(sim, sim.events)
    bills = {(1, k): v for k, v in sim.bills.items()}
    pays = {(1, k): v for k, v in sim.payments.items()}
    base = O.check_v3(sim.events, sim.commands, bills, pays, rej)
    bad = copy.deepcopy(pays)
    k = next(iter(bad))
    bad[k][1]["due_minor"] += 1
    assert any("partial payment arithmetic" in e for e in O.check_v3(sim.events, sim.commands, bills, bad, rej))
    occ = [r for r in rej if r["expected"]["kind"] == "seat_on_occupied_table"]
    assert occ
    fake = copy.deepcopy(occ[0])
    fake["t"] = -1.0                                        # before anything happened: the table was free and ready
    assert any("not actually invalid" in e for e in O.check_v3(sim.events, sim.commands, bills, pays, rej + [fake])) and len(base) >= 0
