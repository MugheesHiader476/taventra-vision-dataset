"""Synthetic restaurant operations v3 (P8A.2 §14 / 20 Dec 2026 recovery §21). Builds on v2 (unchanged; v1 and v2
outputs stay the reference sets) and adds scenarios v1/v2 lacked, each expressed through real REST_* contracts and the
real backend rules (cited):
  partial_payment   one bill settled by two REST_PAYMENT tenders; the first leaves the sale Pending, the second names
                    the new balance as expectedDue (packages/restaurant/bills.ts REST_PAYMENT: remaining must equal
                    expectedDue; bill_settled only when collected === remaining)
  table_transfer    REST_SESSION_SEAT moves a single-table session to another ready table with enough seats; the old
                    table is vacated and becomes dirty, then is cleaned (packages/restaurant/dining.ts assignTable)
  network_retry     the client resends a command with the same Idempotency-Key header after a timeout; the server's
                    command receipt returns the stored result, so a replay produces no new events
                    (services/core-api/http.ts Idempotency-Key; command_receipts)
Plus rejected_commands.jsonl: contract-valid commands that the backend must reject in the state they are sent in,
each with the rule text and source location, derived from the simulated state (never applied, never produce events):
  depart_with_outstanding_food  dining.ts REST_SESSION_DEPART -> 409 'Complete or cancel outstanding food ...'
  seat_on_occupied_table        dining.ts assignTable          -> 409 'This table already has a party.'
  seat_on_unready_table         dining.ts assignTable          -> 409 'Choose an active, clean table with enough seats.'
  stale_payment_balance         bills.ts REST_PAYMENT          -> 409 'Balance changed. Review the bill before accepting cash.'
  pay_settled_bill              bills.ts REST_PAYMENT          -> 409 'This bill is already settled.'
Simulated durations, demand and failure rates are parameters, NOT measurements of real restaurants."""
from __future__ import annotations
import heapq
import json
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from .synthetic_ops import check_invariants
from .synthetic_ops2 import Sim2, _delays, check_v2

GENERATOR = "synthetic_ops_v3"
NS = uuid.UUID("6f1c2a52-4d1e-4f43-9c1e-2b6a7f0e8d11")
RULES = {
    "depart_with_outstanding_food": ("REST_SESSION_DEPART", 409, "Complete or cancel outstanding food before recording departure.", "packages/restaurant/dining.ts"),
    "seat_on_occupied_table": ("REST_SESSION_SEAT", 409, "This table already has a party.", "packages/restaurant/dining.ts"),
    "seat_on_unready_table": ("REST_SESSION_SEAT", 409, "Choose an active, clean table with enough seats.", "packages/restaurant/dining.ts"),
    "stale_payment_balance": ("REST_PAYMENT", 409, "Balance changed. Review the bill before accepting cash.", "packages/restaurant/bills.ts"),
    "pay_settled_bill": ("REST_PAYMENT", 409, "This bill is already settled.", "packages/restaurant/bills.ts"),
}


class Sim3(Sim2):
    def __init__(self, seed, branch, n_tables):
        super().__init__(seed, branch, n_tables)
        self.payments: dict[int, list] = {}

    def seat(self, t, kind, party, tables, res, waitlist=None):
        super().seat(t, kind, party, tables, res, waitlist)
        sid = self.ids["session"]
        if len(tables) == 1 and self.rng.random() < 0.06:
            self.at(t + self.rng.uniform(5, 30), self.transfer, sid)

    def transfer(self, t, sid):
        s = self.sessions[sid]
        if s.get("billing") or "departed" in s or len(s["tables"]) != 1:
            return
        old = s["tables"][0]
        cands = [x for x in self.free_tables(s["party"]) if x != old]
        if not cands:
            return
        new = cands[0]
        self.cmd(t, "REST_SESSION_SEAT", {"id": sid, "tableId": new, "guests": s["party"], "reason": "Synthetic: guests asked to move"}, session=sid)
        self.tables[old]["session"] = None
        self.tables[old]["readiness"] = "dirty"
        self.ev(t, "restaurant.table_vacated", session=sid, table=old)
        self.tables[new]["session"] = sid
        self.tables[new]["last_closed"] = False
        self.ev(t, "restaurant.table_assigned", session=sid, table=new)
        s["tables"] = [new]
        s.setdefault("transfers", []).append({"t": round(t, 2), "from": old, "to": new})
        self.tags[sid].add("table_transfer")
        self.at(t + self.rng.uniform(1, 10), self.clean, old, "cleaning")

    def bill(self, t, sid):
        s = self.sessions[sid]
        s["billing"] = True
        served = [(lid, l) for lid, l in s["lines"].items() if l["status"] == "served"]
        if "long" in s or len(served) < 1 or self.rng.random() >= 0.08:
            return super().bill(t, sid)
        sub = sum(l["price"] * l["qty"] for _, l in served)
        if sub < 2:
            return super().bill(t, sid)
        self.cmd(t, "REST_SERVICE", {"id": sid, "kind": "bill_requested", "reason": "Synthetic: bill requested"}, session=sid)
        self.ev(t, "restaurant.bill_requested", session=sid)
        s["subtotal_minor"] = sub
        bid = self.nid("bill")
        tb = t + self.rng.uniform(1, 4)
        self.cmd(tb, "REST_BILL_ISSUE", {"id": sid}, session=sid, bill=bid)
        self.ev(tb, "restaurant.bill_issued", session=sid, bill=bid)
        first = self.rng.randint(1, sub - 1)                       # integer minor units; first tender leaves a balance
        t1 = tb + self.rng.uniform(1, 6)
        self.cmd(t1, "REST_PAYMENT", {"id": bid, "tender": first / 100, "expectedDue": sub / 100}, session=sid, bill=bid)
        self.ev(t1, "restaurant.payment_recorded", session=sid, bill=bid)
        t2 = t1 + self.rng.uniform(0.5, 5)
        rest = sub - first
        self.cmd(t2, "REST_PAYMENT", {"id": bid, "tender": rest / 100, "expectedDue": rest / 100}, session=sid, bill=bid)
        self.ev(t2, "restaurant.payment_recorded", session=sid, bill=bid)
        self.ev(t2, "restaurant.bill_settled", session=sid, bill=bid)
        self.payments[bid] = [{"t": round(t1, 2), "due_minor": sub, "tender_minor": first}, {"t": round(t2, 2), "due_minor": rest, "tender_minor": rest}]
        self.bills[bid] = {"session": sid, "lines": [lid for lid, _ in served], "due_minor": sub, "settled": True}
        s["settled"] = t2
        self.tags[sid].add("partial_payment")
        self.at(t2 + self.rng.uniform(0.5, 10), self.depart, sid)


def table_timeline(events: list[dict]) -> dict:
    """(branch, table) -> sorted [(t, session_or_None, readiness)] re-derived from events (same rules as check_invariants)."""
    out = defaultdict(list)
    state = defaultdict(lambda: (None, "ready"))
    for e in sorted(events, key=lambda e: (e["branch"], e["t"])):
        if "table" not in e:
            continue
        k = (e["branch"], e["table"])
        sess, rd = state[k]
        typ = e["type"]
        if typ == "restaurant.table_assigned":
            sess = e["session"]
        elif typ == "restaurant.table_vacated":
            sess, rd = None, "dirty"
        elif typ == "restaurant.table_cleaning":
            rd = "cleaning"
        elif typ == "restaurant.table_ready":
            rd = "ready"
        state[k] = (sess, rd)
        out[k].append((e["t"], sess, rd))
    return out


def line_windows(events: list[dict]) -> dict:
    """(branch, session, line) -> (first event t, end t or None); end = served or cancelled time. A line is
    outstanding (blocks departure) in [first, end)."""
    out = {}
    for e in events:
        if "line" in e and "session" in e:
            k = (e["branch"], e["session"], e["line"])
            a, b = out.get(k, (e["t"], None))
            end = e["t"] if e["type"] in ("restaurant.item_served", "restaurant.order_item_cancelled") else b
            out[k] = (min(a, e["t"]), end)
    return out


def bill_settled_at(events: list[dict]) -> dict:
    return {(e["branch"], e["bill"]): e["t"] for e in events if e["type"] == "restaurant.bill_settled" and "bill" in e}


def state_at(tl: list, t: float):
    cur = (None, "ready")
    for tt, sess, rd in tl:
        if tt > t:
            break
        cur = (sess, rd)
    return cur


def _uuid(*parts) -> str:
    return str(uuid.uuid5(NS, "|".join(map(str, parts))))


def add_retries(sim: Sim3, frac: float = 0.03) -> int:
    """Give every command a deterministic Idempotency-Key and append replays (same key, op and body) for a fraction."""
    n = 0
    replays = []
    for i, c in enumerate(sim.commands):
        c["idempotency_key"] = _uuid(GENERATOR, sim.branch, i, c["op"])
        if sim.rng.random() < frac:
            r = dict(c, t=round(c["t"] + sim.rng.uniform(0.01, 0.5), 2), replay=True, retry_reason="Synthetic: client timeout, resent")
            replays.append(r)
            n += 1
            sess = c.get("session")
            if sess is not None and sess in sim.sessions:
                sim.tags[sess].add("network_retry")
    sim.commands.extend(replays)
    return n


def rejected_commands(sim: Sim3, events: list[dict], per_kind: int = 60) -> list[dict]:
    """Contract-valid commands the backend must reject in the simulated state at time t. Each candidate is checked
    against the re-derived state before it is emitted."""
    rng, out = sim.rng, []
    tl = table_timeline(events)
    by_sess = defaultdict(dict)
    for e in events:
        if "session" in e:
            by_sess[e["session"]].setdefault(e["type"], e["t"])
    lines = line_windows(events)
    settled = bill_settled_at(events)

    def emit(kind, t, body, **ref):
        op, status, msg, src = RULES[kind]
        out.append({"t": round(t, 2), "branch": sim.branch, "op": op, "body": body, **ref, "expected": {"rejected": True, "http_status": status,
                    "code": "RESTAURANT_CONFLICT", "message": msg, "rule_source": src, "kind": kind}, "never_applied": True})

    sids = sorted(sim.sessions)
    rng.shuffle(sids)
    c = Counter()
    for sid in sids:
        s, ev = sim.sessions[sid], by_sess.get(sid, {})
        win = next(((a, b) for (br, ss, _), (a, b) in sorted(lines.items()) if br == sim.branch and ss == sid and b is not None and b - a > 1), None)
        if c["depart_with_outstanding_food"] < per_kind and win:
            emit("depart_with_outstanding_food", win[0] + 0.5 * (win[1] - win[0]), {"id": sid}, session=sid)
            c["depart_with_outstanding_food"] += 1
        opened = ev.get("restaurant.session_opened")
        if opened is None or len(s["tables"]) != 1:
            continue
        t = opened + 1.0
        for tid in sorted(sim.tables):
            occ, rd = state_at(tl.get((sim.branch, tid), []), t)
            if tid in s["tables"] or sim.tables[tid]["capacity"] < s["party"]:
                continue
            if occ is not None and occ != sid and c["seat_on_occupied_table"] < per_kind:
                emit("seat_on_occupied_table", t, {"id": sid, "tableId": tid, "guests": s["party"], "reason": "Synthetic: invalid move attempt"}, session=sid, table=tid)
                c["seat_on_occupied_table"] += 1
                break
            if occ is None and rd != "ready" and c["seat_on_unready_table"] < per_kind:
                emit("seat_on_unready_table", t, {"id": sid, "tableId": tid, "guests": s["party"], "reason": "Synthetic: invalid move attempt"}, session=sid, table=tid)
                c["seat_on_unready_table"] += 1
                break
    for bid, pays in sorted(sim.payments.items()):
        b = sim.bills[bid]
        if c["stale_payment_balance"] < per_kind:            # re-sends the first payment's expectedDue after the first payment
            emit("stale_payment_balance", pays[0]["t"] + 0.1 if pays[1]["t"] > pays[0]["t"] + 0.1 else pays[1]["t"] - 0.01,
                 {"id": bid, "tender": pays[0]["due_minor"] / 100, "expectedDue": pays[0]["due_minor"] / 100}, session=b["session"], bill=bid)
            c["stale_payment_balance"] += 1
    for bid, b in sorted(sim.bills.items()):
        if c["pay_settled_bill"] >= per_kind:
            break
        if b["due_minor"] > 0 and (sim.branch, bid) in settled:
            emit("pay_settled_bill", settled[(sim.branch, bid)] + 0.2,
                 {"id": bid, "tender": b["due_minor"] / 100, "expectedDue": b["due_minor"] / 100}, session=b["session"], bill=bid)
            c["pay_settled_bill"] += 1
    return out


def check_v3(events, commands, bills, payments, rejected) -> list[str]:
    errs = check_v2(events, [c for c in commands if not c.get("replay")], bills)
    seen = {}
    for c in sorted(commands, key=lambda c: (c["branch"], c["t"], bool(c.get("replay")))):
        k = c["idempotency_key"]
        if not c.get("replay"):
            if k in seen:
                errs.append(f"duplicate idempotency key on a non-replay {k}")
            seen[k] = c
        else:
            o = seen.get(k)
            if o is None or o["op"] != c["op"] or o["body"] != c["body"]:
                errs.append(f"replay without identical original {k}")
    for bid, p in payments.items():
        if not (0 < p[0]["tender_minor"] < p[0]["due_minor"]) or p[1]["due_minor"] != p[0]["due_minor"] - p[0]["tender_minor"] \
                or p[1]["tender_minor"] != p[1]["due_minor"] or p[1]["t"] < p[0]["t"]:
            errs.append(f"partial payment arithmetic {bid}")
    tl = table_timeline(events)
    lines, settled = line_windows(events), bill_settled_at(events)
    paid = defaultdict(list)
    for (br, bid), p in payments.items():
        paid[(br, bid)] = p
    for r in rejected:
        kind, t = r["expected"]["kind"], r["t"]
        if kind == "depart_with_outstanding_food" and not any(br == r["branch"] and ss == r["session"] and a <= t and (b is None or t < b)
                                                              for (br, ss, _), (a, b) in lines.items()):
            errs.append(f"depart rejection without outstanding food {r['branch']}/{r['session']} t={t}")
        if kind == "pay_settled_bill" and not (settled.get((r["branch"], r["bill"])) is not None and t > settled[(r["branch"], r["bill"])]):
            errs.append(f"pay_settled_bill before settlement {r['branch']}/{r['bill']}")
        if kind == "stale_payment_balance":
            p = paid.get((r["branch"], r["bill"]))
            if not p or not (p[0]["t"] < t < p[1]["t"]) or round(r["body"]["expectedDue"] * 100) == p[1]["due_minor"]:
                errs.append(f"stale balance not stale {r['branch']}/{r['bill']}")
        if kind in ("seat_on_occupied_table", "seat_on_unready_table"):
            occ, rd = state_at(tl.get((r["branch"], r["table"]), []), t)
            ok = (occ is not None and occ != r["session"]) if kind == "seat_on_occupied_table" else (occ is None and rd != "ready")
            if not ok:
                errs.append(f"rejected command not actually invalid {kind} {r['branch']}/{r['table']} t={t}")
    return errs


def generate(root, n_sessions: int, seed: int) -> dict:
    from .manifest import atomic_write, sha256_file, write_json, write_parquet
    out = Path(root) / "synthetic" / "ops_v3"
    out.mkdir(parents=True, exist_ok=True)
    events, commands, sessions, observations, rejected = [], [], [], [], []
    bills, payments = {}, {}
    per_branch = n_sessions // 2
    tag_counts = Counter()
    replays = 0
    for branch, n_tables in ((1, 14), (2, 20)):
        sim = Sim3(seed, branch, n_tables)
        d = 0
        while sim.ids["session"] < per_branch and d < 400:
            sim.day(d, per_branch)
            d += 1
        while sim.q:
            t, _, fn, a = heapq.heappop(sim.q)
            if fn in (sim.arrival, sim.arrival_retry):
                continue
            fn(t, *a)
        _delays(sim)
        replays += add_retries(sim)
        rejected += rejected_commands(sim, sim.events)
        events += sim.events
        commands += sim.commands
        observations += sim.observations
        bills.update({(branch, k): v for k, v in sim.bills.items()})
        payments.update({(branch, k): v for k, v in sim.payments.items()})
        for s in sim.sessions.values():
            tags = sorted(sim.tags[s["id"]])
            tag_counts.update(tags)
            sessions.append({"branch": branch, "session": s["id"], "kind": s["kind"], "party": s["party"], "tables": json.dumps(s["tables"]),
                             "transfers": json.dumps(s.get("transfers", [])), "waiter": s["waiter"], "reservation": s["reservation"],
                             "opened_min": round(s["opened"], 2), "departed_min": round(s.get("departed", -1), 2), "closed_min": round(s.get("closed", -1), 2),
                             "lines": len(s["lines"]), "cancelled_lines": sum(l["status"] == "cancelled" for l in s["lines"].values()),
                             "subtotal_minor": s["subtotal_minor"], "duration_min": round(s.get("departed", s["opened"]) - s["opened"], 2),
                             "scenarios": json.dumps(tags), "origin": "synthetic", "generator": GENERATOR, "seed": seed})
    errs = check_v3(events, commands, bills, payments, rejected)
    events.sort(key=lambda e: (e["branch"], e["t"]))
    commands.sort(key=lambda c: (c["branch"], c["t"], bool(c.get("replay"))))
    rejected.sort(key=lambda c: (c["branch"], c["t"]))
    write_parquet([{**e, "origin": "synthetic"} for e in events], out / "events.parquet")
    write_parquet(sessions, out / "sessions.parquet")
    write_parquet(observations, out / "observations_advisory.parquet")
    atomic_write(out / "commands.jsonl", "".join(json.dumps(c, sort_keys=True) + "\n" for c in commands))
    atomic_write(out / "rejected_commands.jsonl", "".join(json.dumps(c, sort_keys=True) + "\n" for c in rejected))
    manifest = {"generator": GENERATOR, "seed": seed, "sessions": len(sessions), "events": len(events), "commands": len(commands),
                "replayed_commands": replays, "rejected_commands": len(rejected),
                "rejected_by_kind": dict(Counter(r["expected"]["kind"] for r in rejected)),
                "event_types": sorted({e["type"] for e in events}), "scenario_sessions": dict(tag_counts),
                "operations": dict(Counter(c["op"] for c in commands)), "observations": len(observations),
                "invariant_violations": len(errs), "violations_sample": errs[:20],
                "note": "Synthetic. Durations, demand and error rates are simulation parameters, not measurements. "
                        "rejected_commands.jsonl lists commands the backend must reject; they were never applied.",
                "files": {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.suffix in (".parquet", ".jsonl")}}
    write_json(out / "manifest.json", manifest)
    return {k: manifest[k] for k in ("sessions", "events", "commands", "replayed_commands", "rejected_commands", "rejected_by_kind",
                                     "scenario_sessions", "invariant_violations", "violations_sample")}
