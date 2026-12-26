"""Acquisition for ssds-0.3.0 (restaurant-specific real images). Only sources with a per-image CC BY 2.0 / public-domain
licence record are read: Open Images V7 (all train images, not only the boxable subset) and CommonCatalog CC-BY
(YFCC100M photos whose licence row is 'Attribution License'). Selection uses source labels/captions only as *candidates*;
nothing here is a label."""
from __future__ import annotations
import csv
import gzip
import json
from collections import Counter, defaultdict

from . import openimages as OI
from .config import Layout
from .licenses import guard_acquisition

MACHINE_LABELS = f"{OI.GCS}/v7/oidv7-train-annotations-machine-imagelabels.csv"
VENUE_NAMES = ("Restaurant", "Diner", "Fast food restaurant", "Coffeehouse", "Bar", "Pub", "Tavern", "Cafeteria", "Canteen", "Food court",
               "Chinese restaurant", "Floating restaurant", "Function hall", "Banquet", "Buffet", "Waiting staff", "Dining room",
               "Rehearsal dinner", "Bird's-eye view", "Bartender", "Ballroom")


def machine_label_metadata(lay: Layout, min_conf: float = 0.5) -> dict:
    """Stream the official machine-generated train image labels once, keeping rows for venue-type classes (Confidence >= min_conf)."""
    guard_acquisition(OI.SOURCE)
    mids = {m for m, n in OI._csv(lay, "classes_all") if n in VENUE_NAMES}
    d = lay.path("raw") / OI.SOURCE / "metadata" / "train_filtered"
    return OI.stream_filter(MACHINE_LABELS, d / "train_machine_venue_labels.csv.gz",
                            lambda r, i: r[i["LabelName"]] in mids and float(r[i["Confidence"]]) >= min_conf, timeout=180,
                            filter_id=OI.filter_fingerprint(sorted(mids) + [str(min_conf)]))


# ------------------------------------------------------------------ CommonCatalog CC-BY (YFCC100M) caption index
CC_REPO, CC_REV = "common-canvas/commoncatalog-cc-by", "80f50fe4a1ca937f37a11be3f8eee5199d776ff3"
CAP_REPO, CAP_REV = "BootsofLagrangian/commoncatalog-cc-by-recap-qwen3p5-35b-a3b", "c6a6fed5b92eca93ec98d118107862efc8ba355b"
VENUE_RX = (r"\b(restaurants?|caf[eé]s?|cafeterias?|canteens?|food courts?|dining halls?|dining rooms?|diners?|bistros?|pubs?|taverns?|"
            r"eatery|eateries|coffee ?(?:shop|house)s?|banquets?|buffets?|pizzerias?|izakaya|trattoria|brasserie|steakhouse|mess hall|"
            r"bar interior|bar counter|waiters?|waitress(?:es)?)\b")


def caption_index(lay: Layout) -> dict:
    """Read the caption-only index row group by row group (resumable) and keep rows whose caption mentions a dining venue."""
    import re
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    from .manifest import Checkpoint, append_jsonl
    guard_acquisition("commoncatalog_cc_by")
    rx = re.compile(VENUE_RX, re.I)
    out = lay.path("raw") / "commoncatalog_cc_by" / "metadata" / "caption_matches.jsonl"
    ck = Checkpoint(lay.path("checkpoints") / "commoncatalog_caption_index.jsonl")
    fs = HfFileSystem(token=False)
    files = sorted(x.path for x in HfApi(token=False).list_repo_tree(CAP_REPO, "data", recursive=True, revision=CAP_REV, repo_type="dataset")
                   if x.path.endswith(".parquet"))
    n = Counter()
    for p in files:
        with fs.open(f"datasets/{CAP_REPO}@{CAP_REV}/{p}", block_size=8 << 20, cache_type="readahead") as h:
            pf = pq.ParquetFile(h)
            for g in range(pf.metadata.num_row_groups):
                key = f"{p}#{g}"
                if key in ck:
                    continue
                rows = pf.read_row_group(g, columns=["source_url", "source_sha256", "asset_instance_id", "image_shard", "image_member", "caption_text"])
                caps = rows.column("caption_text").to_pylist()
                hit = [i for i, c in enumerate(caps) if c and rx.search(c)]
                recs = [{k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in r.items()}
                        for r in rows.take(hit).to_pylist()] if hit else []
                append_jsonl(out, recs)
                ck.mark(key, rows=len(caps), kept=len(recs))
                n["rows"] += len(caps)
                n["kept"] += len(recs)
    return dict(n)


# ------------------------------------------------------------------ caption selection (search only; captions are never labels)
SITUATIONS = {                                   # situation -> regex on the caption; quotas are applied in this order (rarest first)
    "cleaning": r"\b(wip(?:es|ing) (?:down )?(?:a |the )?(?:table|counter)|mopping|sweeping|clearing (?:the |a )?tables?|bussing|cleaning (?:a |the )?tables?)\b",
    "high_angle": r"high[- ]angle|from above|elevated (?:angle|vantage|view|position|perspective|viewpoint)|looking down|bird.?s.?eye|from (?:a|an|the) (?:upper|balcony|mezzanine)|overhead (?:view|angle|perspective)",
    "dirty_table": r"\b(?:empty|used|dirty|finished|soiled|half-eaten) (?:plates?|dishes|bowls?|glasses|cups)\b|crumpled napkins?|leftovers?|remnants",
    "booth": r"\bbooths?\b|\bbanquettes?\b",
    "staff_near_tables": r"\b(?:waiters?|waitress(?:es)?|servers?|staff members?|busser)\b",
    "hall": r"\b(?:food court|cafeteria|canteen|mess hall|dining hall|dining room)\b",
    "empty_room": r"\bunoccupied\b|\bvacant\b|\bdeserted\b|empty (?:tables|chairs|restaurant|dining|caf|seats)|no (?:people|patrons|customers|diners|human)",
    "crowded": r"\b(?:crowded|packed|bustling|busy)\b|filled with (?:people|patrons|diners|customers)",
    "low_light": r"dimly[- ]lit|low[- ]light|dim (?:light|ambient|interior|room)|candle",
    "counter": r"\bcounter\b|\bbar stools?\b|\bstools\b",
    "terrace": r"outdoor (?:seating|dining|caf|terrace|patio)|\bpatio\b|\bterrace\b",
    "general": r".",
}
SEATING_RX = r"\b(?:chairs?|booths?|seats?|stools?|benches|seated|sits?|sitting|diners|patrons|customers|dining)\b"
REJECT_HEAD_RX = (r"close-up|macro|illustration|painting|drawing|poster|screenshot|logo|storefront|fa[cç]ade|exterior|street (?:scene|view)|aerial view|"
                  r"skyline|\bmenu\b|collage|sculpture|statue|vehicle|\bcar\b|train|airplane|aircraft|conference|classroom|\boffice\b|church|\bhome\b|kitchen|"
                  r"living room|bride|wedding|stage|concert|black-and-white|black and white|monochrome|vintage photograph")


def flickr_id(url: str) -> str | None:
    """Flickr photo id from a static image URL or a photo page URL (the exact cross-dataset key)."""
    import re
    m = re.search(r"static\.?flickr\.com/(?:\d+/)?(\d+)_[0-9a-f]+", url or "") or re.search(r"flickr\.com/photos/[^/]+/(\d+)", url or "")
    return m.group(1) if m else None


def flickr_short(photo_id: str) -> str:
    """flic.kr short link (base58 of the photo id): the only page URL oEmbed accepts without knowing the author."""
    a, n, s = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ", int(photo_id), ""
    while n:
        n, r = divmod(n, 58)
        s = a[r] + s
    return f"https://flic.kr/p/{s}"


def known_flickr_ids(lay: Layout) -> dict[str, str]:
    """Flickr ids already used by COCO 2017 (all 123k images: pretrained weights have seen them) or by the held Open Images pool."""
    out: dict[str, str] = {}
    for f in ("instances_train2017.json", "instances_val2017.json"):
        for im in json.loads((lay.path("raw") / "coco2017" / "annotations" / f).read_text())["images"]:
            if i := flickr_id(im.get("flickr_url", "")):
                out[i] = "coco2017"
    for im in json.loads((lay.path("manifests") / f"{OI.SOURCE}_selection.json").read_text())["images"]:
        if i := flickr_id(im["landing_url"]):
            out.setdefault(i, OI.SOURCE)
    return out


def caption_score(cap: str) -> tuple[float, list[str]]:
    import re
    head = cap[:220]
    if re.search(REJECT_HEAD_RX, head, re.I) or not re.search(SEATING_RX, cap, re.I) or not re.search(r"\btables?\b|\bcounter\b|\bbooths?\b", cap, re.I):
        return 0.0, []
    s = 1.0 * bool(re.search(VENUE_RX, head, re.I)) + 0.5 * bool(re.search(VENUE_RX, cap, re.I))
    s += 1.5 * bool(re.search(r"\btables\b", cap, re.I)) + 0.7 * bool(re.search(r"\bchairs\b", cap, re.I)) + 0.7 * bool(re.search(r"\b(patrons|diners|customers|people)\b", cap, re.I))
    s += 0.7 * bool(re.search(r"\b(interior|spacious|room|hall)\b", head, re.I)) - 1.0 * bool(re.search(r"close-up|shallow depth|blurred background|out of focus", cap, re.I))
    return s, [k for k, rx in SITUATIONS.items() if re.search(rx, cap, re.I)]


def select_captions(lay: Layout, quotas: dict[str, int], name: str, seed: int = 8, min_score: float = 2.0) -> dict:
    """Pick images per situation (best caption score first, seeded tie-break), never repeating an earlier batch or a held photo."""
    import random
    from .manifest import read_jsonl
    md = lay.path("raw") / "commoncatalog_cc_by" / "metadata"
    known = known_flickr_ids(lay)
    for p in md.glob("selection_*.jsonl"):
        known.update({r["photo_id"]: "earlier_batch" for r in read_jsonl(p)})
    rng, n, pool = random.Random(seed), Counter(), []
    seen = set()
    for r in read_jsonl(md / "caption_matches.jsonl"):
        pid = r["asset_instance_id"].split(":")[1]
        if pid in known or pid in seen:
            n[f"skipped_{known.get(pid, 'repeat')}"] += 1
            continue
        seen.add(pid)
        s, sit = caption_score(r["caption_text"])
        if s >= min_score:
            pool.append((s + rng.random() * 0.5, pid, sit, r))
    pool.sort(key=lambda t: -t[0])
    chosen: dict[str, dict] = {}
    for sit, q in quotas.items():
        got = 0
        for s, pid, sits, r in pool:
            if got >= q:
                break
            if pid not in chosen and sit in sits:
                chosen[pid] = {"photo_id": pid, "picked_for": sit, "situations": sits, "caption_score": round(s, 2), "source_url": r["source_url"],
                               "upstream_sha256": r["source_sha256"], "image_shard": r["image_shard"], "image_member": r["image_member"], "caption": r["caption_text"]}
                got += 1
        n[f"picked_{sit}"] = got
    from .manifest import append_jsonl
    append_jsonl(md / f"selection_{name}.jsonl", chosen.values())
    return {"pool": len(pool), "chosen": len(chosen), **n}


OEMBED_OK = {"4": "CC BY 2.0", "9": "CC0 1.0", "10": "Public Domain Mark 1.0", "11": "CC BY 4.0"}


def verify_and_fetch(cfg: dict, lay: Layout, name: str, concurrency: int = 4) -> dict:
    """For every selected photo: ask Flickr for its CURRENT licence, author and 1024 px URL; download only when the licence is
    CC BY / CC0 / PDM and the page still exists. Every response is stored as licence evidence."""
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from .download import USER_AGENT, fetch
    from .manifest import append_jsonl, now, read_jsonl
    from .media import difficulty_tags, inspect_image
    from .storage import Budget
    guard_acquisition("commoncatalog_cc_by")
    base = lay.path("raw") / "commoncatalog_cc_by"
    ev = base / "metadata" / "licence_checks.jsonl"
    done = {r["photo_id"] for r in read_jsonl(ev) if r["result"] != "retry"}
    todo = [r for r in read_jsonl(base / "metadata" / f"selection_{name}.jsonl") if r["photo_id"] not in done]
    budget = Budget(lay.root, cfg["budget"]["max_total_bytes"], cfg["budget"]["min_free_bytes"])

    def one(r):
        pid = r["photo_id"]
        out = {"photo_id": pid, "checked_at": now(), "batch": name}
        page = flickr_short(pid)
        for a in range(4):
            try:
                req = urllib.request.Request(f"https://www.flickr.com/services/oembed/?format=json&maxwidth=1024&maxheight=1024&url={page}", headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=20) as h:
                    d = json.loads(h.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404, 410):
                    return dict(out, result="page_unavailable", http=e.code)
                time.sleep(3 * (a + 1))
            except (OSError, ValueError):
                time.sleep(2 * (a + 1))
        else:
            return dict(out, result="retry")
        out.update(licence_id=str(d.get("license_id")), licence_url=d.get("license_url"), author=d.get("author_name"), author_url=d.get("author_url"),
                   title=d.get("title"), page=d.get("web_page"), image_url=d.get("url"))
        if out["licence_id"] not in OEMBED_OK:
            return dict(out, result="licence_not_allowed")
        if d.get("type") != "photo" or flickr_id(d.get("url", "")) != pid:
            return dict(out, result="not_a_photo")
        dest = base / "images" / f"{pid}.jpg"
        f = fetch(d["url"], dest, budget=budget, timeout=30, retries=3, max_bytes=20_000_000)
        if not f.ok:
            return dict(out, result="download_failed", error=f.error)
        info = inspect_image(dest)
        if not info.ok or info.exif_orientation not in (1, None) or min(info.width, info.height) < 400:
            return dict(out, result="bad_image", error=info.error or f"{info.width}x{info.height} exif {info.exif_orientation}")
        return dict(out, result="ok", path=str(dest.relative_to(lay.root)), sha256=f.sha256, bytes=f.bytes, width=info.width, height=info.height,
                    image=info.dict(), difficulty=difficulty_tags(info.dict()))
    n = Counter()
    with ThreadPoolExecutor(concurrency) as ex:
        for s in range(0, len(todo), 100):
            recs = list(ex.map(one, todo[s:s + 100]))
            append_jsonl(ev, recs)
            n.update(r["result"] for r in recs)
    return dict(n)
