# Restaurant dataset gap analysis (Phase 8A.2, 20 Dec 2026)

This analysis compares the Phase 8A.2 coverage targets (18 Dec instruction §19) with what exists on disk and what can legally be acquired.

Counts are unique assets. Annotation overlays, augmentations and duplicates are not counted as new images. Synthetic assets are never
counted as real.

## 1. Targets vs achieved

| Target (§19) | Achieved | Evidence | Gap / reason |
|---|---|---|---|
| 10,000–20,000 general real images | **10,878** in `ssds-0.2.0`: 2,425 COCO + 8,453 Open Images V7. 8,458 were downloaded; 5 are excluded as duplicates of COCO photos already in another split. | release `counts.json`, audit | Met at the low end. More Open Images is possible within licence and disk limits (§3). |
| 5,000–10,000 restaurant-specific real images | **1,458** Open Images images with a human (source) restaurant-type scene label: restaurant 721, bar 563, café 252, cafeteria 175, food court 136. Split: train 1,025 / validation 108 / test 325. | `processed/samples.jsonl` `scene_source_labels` | **Gap of about 3,500–8,500.** The AI scene candidates (scene v2) are not counted. Open Images has more verified restaurant-type images outside the *boxable* subset (see the ceiling below). Other restaurant sources are blocked (§2). |
| ≥ 5,000 posture samples | **5,476** COCO persons with source keypoints in `ssds-0.2.0` (3,665 with ≥ 5 visible keypoints), plus about 28k synthetic seated/standing persons (exact posture) | release `counts.json` `keypoint_persons`; normalized COCO | Met nominally for general posture (dining-context COCO images). Restaurant-viewpoint seated posture (CCTV angles, occlusion by tables) has no real source. |
| ≥ 5,000 occupancy samples | **23,326** occupancy rows in `ssds-0.2.0`; real rows are heuristic candidates, synthetic rows are exact | release audit `occupancy_rows` | Met only with synthetic or heuristic rows. **0 human-verified real occupancy labels.** |
| up to 10,000 useful synthetic images | 3,000 (v1) in `ssds-0.2.0` + 3,000 hard-case v3 generated 20 Dec (not yet released) | `synthetic/images`, `synthetic/images_v3` | We deliberately did not pad to 10,000 with near-identical scenes. v3 adds targeted ambiguity instead (standing near tables, staff, queues, low mounts). |
| ≥ 200 tracking sequences | **260** synthetic: 40 v1 + 220 v2 (10,560 frames) | release `tracking_sequences` | Met synthetically. **0 real sequences.** |
| 1,000–2,000 real service-action clips | **0** | — | Every eligible public action/tracking source was rejected or unclear: AVA (rejected), MOMA (licence unclear), MOT17 (NC-SA), CrowdHuman (NC). No authorised restaurant recordings exist. |
| 300–500 independent evaluation images | **0 locked**. Only 6 Open Images test images meet the ≥ 3-known-class rule. | PHASE8A2_EXECUTION §6 | Blocked on an owner decision: (a) 1-known-class federated scoring (626 images) or (b) P0 coverage-completion review (items now queued). |
| 10–20 h authorised real video | **0** | REAL_WORLD_RECORDING_PLAN.md | Needs owner authorisation, a consenting site and notices (Phase 9 prerequisites). |
| Preserve 10,002 simulated sessions | Preserved: v1 10,002 sessions / 315,984 commands, unchanged. Added v2 (4,000 / 128,457) and v3 (4,000 / 133,222 + 600 rejected) | ops manifests | — |

## 2. Restaurant-specific sources: status

| Source | Status | Why |
|---|---|---|
| Open Images V7 | acquired | CC BY 2.0 images, CC BY 4.0 annotations. Restaurant scenes are only image-level human verifications, and furniture coverage is never exhaustive (Table/Food subtrees are open). |
| LVIS v1 | acquired (overlay) | Adds plate/tray/cleaning labels on held COCO images. Not new images. |
| Roboflow "AI smart restaurant surveillance", "restaurant tables" | blocked | Requires an account and API key, which we do not have. Advertised licences are unverified, and image provenance (CCTV vs scraped) is unknown. Adapter path documented; nothing bypassed. |
| Kaggle restaurant candidates | licence unclear | Download needs credentials. Dataset pages lack verifiable media rights. |
| Stanford MOMA | licence unclear | Derived from video platforms; no media licence for commercial training. |
| AVA actions | rejected | YouTube-derived; no media rights. |
| MOT17 / CrowdHuman | rejected | Non-commercial (NC-SA / NC). |
| Objects365 | licence unclear | Terms do not establish commercial training rights. |
| Hugging Face Hub search results | licence unclear | Archived evidence; no candidate with verifiable media plus annotation rights for restaurant CCTV. |
| Authorised restaurant recordings | blocked (authorisation) | The only route to independent, site-specific CCTV data. |

**Open Images ceiling** (checked 20 Dec 2026 from the official metadata; `ssds.cli openimages-scene-extra`):
- The full train split has **3,021** images with a human-verified restaurant-type label (Restaurant, Diner, Fast food restaurant,
  Coffeehouse, Bar, Pub, Tavern, Cafeteria, Canteen, Food court). Validation and test are already fully taken.
- **1,190** of them are in the boxable subset; the original selection took the 1,025 that pass the licence and rotation filter.
- **1,831** are outside the boxable subset. The 8A.2 selection excluded them only because no image or licence metadata had been fetched
  for non-boxable images. They carry **no human boxes for any class**, so they could add restaurant-scene images with AI candidates and
  coverage-unknown review items, not box ground truth.
- **Licence and rotation filter on those 1,831:**
  - Source: the official all-train image list (`oidv6-train-images-with-labels-with-rotation.csv`, 2,684,720,962 bytes, sha256
    `5758734f…9a79`, 7,337,077 rows), streamed once; only the 1,831 matching rows were kept.
  - All 1,831 are CC BY 2.0. **1,477 are eligible**; 354 are excluded by rotation (343 missing, 11 rotated), the same rule as `select`.
  - Report: `data/reports/openimages_scene_extra.json`.

**Ceiling:** 1,458 selected + 1,477 eligible = **2,935** Open Images restaurant-scene images, below the 5,000 target.

**The 1,477 images are not acquired in this session. Concrete reasons:**
- **No box ground truth.** They have no human boxes for any class, so every box class has unknown coverage. They would add only
  image-level scene labels and AI-candidate review items (P1 coverage completion), on top of a queue that already holds 16,233 P1 items
  with 0 reviews done.
- **Code work comes first.** The selection, ingest and normalize steps assume boxable images. Adding non-boxable images needs a tested
  change so that coverage is `unknown` for every box class while verified image-level negatives stay `absent`.
- **Not release-relevant yet.** They could only enter the next release, which is deferred until the first human review round (PHASE8A2_EXECUTION §9).
- **Cost is small:** about 0.5 GB of images over ~1,500 requests, well inside the disk reserve. Acquisition is the first engineering step
  if the owner wants the scene-classification pool enlarged before review starts.

**Conclusion:** within the licence policy (no NC/ND, ShareAlike excluded pending legal review, no scraping), restaurant-specific real data
is capped by Open Images' human scene labels at 2,935 images. The rest of the gap cannot be closed by engineering. It needs one of:
- (1) owner-approved credentials plus licence review for specific Roboflow/Kaggle datasets;
- (2) a legal decision on the ShareAlike pool;
- (3) authorised recordings (REAL_WORLD_RECORDING_PLAN.md).

## 3. What engineering can still do (no new rights needed)

1. **Complete Open Images coverage by review.** dining_table, food_item, sofa and kitchen_equipment are never exhaustive in Open Images.
   - The coverage-completion queue (P0 for locked-pool restaurant images, P1 for other restaurant-scene images) turns them into
     exhaustive labels after human review.
   - This also unblocks the locked evaluation set (owner option b).
2. **More Open Images general images** (selection criteria unchanged) are possible: about 19 GB is usable above the 15 GB reserve. Value is
   low, though. Restaurant-relevant classes are still not exhaustive.
3. **Synthetic v3 hard cases** are used for association studies (SPATIAL_ASSOCIATION_DATASET_REPORT.md). They are never presented as real
   or photorealistic.

## 4. Coverage of restaurant conditions (real data)

| Condition | Real coverage | Note |
|---|---|---|
| CCTV-like viewpoints | ~0 | Public photos are eye-level. The synthetic oblique, overhead and low-mount views are the only elevated views. |
| Crowding / occlusion | partial | Open Images group-of boxes and COCO crowd regions. |
| Low light | partial | `difficulty` tags (e.g. `low_light`) from image statistics only. |
| Booths, benches, counters | weak | Counter and booth are never exhaustive. Booth exists only in synthetic data. |
| Staff/waiter activity, cleaning, food delivery | none | No eligible real source. Synthetic v2 tracking and v3 images carry exact service activities. |
| Seated vs standing near tables | COCO posture rule (source keypoints) + synthetic | Real association ground truth does not exist. |
