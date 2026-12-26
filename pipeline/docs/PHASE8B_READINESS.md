# Phase 8B entry gate: model-development readiness (updated 20 Dec 2026, after Phase 8A.2)

**Status: stopped at the gate. Phase 8B is not authorised, and no model has been trained.**
- Phase 8A.2 engineering is complete where it was feasible.
- Dataset *quality* acceptance is not met. Its blockers are listed in §2.
- Only two kinds of model execution have happened, neither of which is training:
  - inference: candidates, benchmark, scene scoring, Open Images candidates;
  - the 8A bounded 10-step loader smoke on an untrained detector (no weights saved).
- Engineering completion ≠ dataset readiness ≠ field readiness.

The 18 Dec 2026 version of this document (based on `ssds-0.1.0`) is superseded; it is kept in git history.

## 1. What 8B can consume

**Current release:** `hoteldataset/data/releases/ssds-0.2.0`.
- Provisional training dataset: structurally valid, governance valid, human review required.
- Audited on 20 Dec: 0 errors, 0 leakage.
- Rebuilt byte-identically from code commit `6edc999`; the checksum file hash is `5394f4ca…f8d5`.
- Releases 0.1.0 and 0.1.1 are unchanged. Exact figures are in [DATASET_RELEASE_MANIFEST.json](DATASET_RELEASE_MANIFEST.json).

| Export | Content (provenance) | Fit for 8B |
|---|---|---|
| `detection/real` | 2,425 COCO dining-context images (`source_provided`) | General person/table/chair baselines. Not restaurant-specific. Contaminated for COCO-pretrained models. |
| `detection/openimages` | 8,453 Open Images V7 images, LVIS-style federated COCO with per-image `neg`/`not_exhaustive` ids (`source_provided`) | Federated fine-tuning and evaluation. **Must** be trained and scored with federated losses and metrics; no YOLO export because coverage is partial. 1,458 images have a human restaurant-type scene label. |
| `detection/lvis_overlay` | plate/tray (and cleaning) labels on 2,416 held COCO images (federated) | Rare dining-object research. Not new images. |
| `keypoints/real` | 5,476 COCO persons with keypoints | Pose and posture baselines (contaminated). |
| `candidates/` | RT-DETR candidates and scene v2 (`ai_candidate`) | Review prioritisation and pseudo-label research only. |
| `occupancy/`, `relations/` | Real: heuristic. Synthetic: exact. | Association and occupancy prototyping. Real rows need review. |
| `detection/synthetic`, `tracking/`, `temporal/` | 3,000 procedural images; 260 sequences (40 v1 + 220 v2) | Integration and association studies. Not field evidence. |
| `operations/` | ops v1 (10,002 sessions) and ops v2 (4,000 sessions), contract-validated | Forecasting engineering and software tests. |

Generated on 20 Dec but **not in any release yet** (they belong to the next version, with a documented relationship to 0.2.0):
- synthetic v3 hard cases (3,000 images);
- ops v3 (partial payments, transfers, retries, 600 rejected commands);
- Open Images RT-DETR candidates (8,458 images);
- the extended review queue.

## 2. Blocking gaps

| # | Gap | Effect on 8B | Minimum owner action |
|---|---|---|---|
| G1 | **0 human-reviewed labels.** Quality gates (P ≥ 98 %, R ≥ 95 %, ≥ 90 % IoU ≥ 0.75, occupancy ≥ 98 %, temporal ≥ 95 %) are unevaluated. | No trustworthy evaluation or fine-tuning signal for restaurant classes | Provide reviewers (two-reviewer P0/P1). The review app and queue are ready ([DATASET_REVIEW_PRIORITY_REPORT](DATASET_REVIEW_PRIORITY_REPORT.md)). |
| G2 | **No locked independent evaluation set.** Only 6 Open Images test images meet the ≥ 3-known-class rule. | No unbiased final metric | Decide (a) 1-known-class federated scoring (626 images) or (b) P0 coverage completion of a test subset (items queued as `eval_locked`). |
| G3 | **Restaurant-specific real data:** 1,458 vs a 5,000–10,000 target; Open Images ceiling 2,935; no CCTV viewpoints | Domain gap unmeasured | Approve credentials plus licence review for specific Roboflow/Kaggle datasets, the ShareAlike decision, or authorised recordings ([RESTAURANT_DATASET_GAP_ANALYSIS](RESTAURANT_DATASET_GAP_ANALYSIS.md)) |
| G4 | **No real video:** 0 clips, 0 hours | Tracking and temporal models only on synthetic data | Authorise recordings per [REAL_WORLD_RECORDING_PLAN](REAL_WORLD_RECORDING_PLAN.md) (consent, notices, retention) |
| G5 | **Restaurant furniture never exhaustive in public labels** (dining_table, food_item, sofa, counter, booth) | No public reference for the most important classes | Same as G1 / G2(b) |
| G6 | **Hardware:** Quadro P2000, 4 GB VRAM, 14 GiB RAM, 8 CPUs | Inference and small fine-tunes only. Faster R-CNN batch 4 ran out of memory; RT-DETR r50 peaks at 376 MB per image in inference. | A 16–24 GB GPU or an approved cloud budget for full training |
| G7 | **Licence and privacy decisions:** ShareAlike pool; publicity rights of identifiable people; commercial-deployment eligibility not approved | Commercial model use not cleared | Owner / legal |
| G8 | **Contamination:** COCO-pretrained detectors may have seen COCO–Open Images shared photos; pose models trained on COCO | Public-photo agreement overstates accuracy | Evaluate on venue data that no model or threshold choice has seen |

## 3. Evidence already available for 8B planning

- **Detector choice:** RT-DETR r50 and Faster R-CNN v2 are statistically tied on person (AP50 0.584 vs 0.593, overlapping CIs). RT-DETR r50
  is 3× faster and uses 5× less memory.
- **Ensembles:** none beats the best single model ([ANNOTATION_MODEL_BENCHMARK](ANNOTATION_MODEL_BENCHMARK.md) §3).
- **Open-vocabulary models:** OWLv2 and Grounding DINO are slower and not better on these classes.
- **Association:** synthetic mask contact reaches 0.891. Adding a posture oracle gives 0.962, an upper bound that a real system cannot
  reach. Temporal persistence cuts non-seated false associations from 0.58 to 0.27. See
  [SPATIAL_ASSOCIATION_DATASET_REPORT](SPATIAL_ASSOCIATION_DATASET_REPORT.md).
- **Synthetic v3 hard cases:** mask contact falls to 0.677 and occupancy precision to 0.710, because staff and people standing near tables
  are attached to them. The posture-oracle bound is still 0.956.
- **Implication for 8B.8 and 8B.9:** posture plus temporal persistence plus the twin's table geometry is required to approach the ≥ 98 %
  occupancy gate. v3 is the regression set for that work.
- **Scene filtering:** zero-shot SigLIP separates food-service venues (precision 0.98, recall 0.84 at group level) but not venue subtypes.

## 4. Phase 8B execution plan (technically justified; not authorised)

Each work package lists its entry condition and its own gate. Work packages marked **[now]** need only authorisation; **[G#]** marks a
dependence on a blocking gap.

| WP | Content | Entry condition | Gate / deliverable |
|---|---|---|---|
| 8B.1 | Hardware and environment qualification: CUDA 13 / driver 580, PyTorch from the hash-pinned lock, VRAM budget per model, storage plan, reproducible seeds, training budget | [now] | Signed hardware report. A decision whether 4 GB is enough for each WP, or G6 is required. |
| 8B.2 | Dataset qualification: choose the training, validation and locked-evaluation releases; federated sampling; leakage proof; licence eligibility per sample | G2 decided; G1 in progress | Next release (`ssds-0.3.0`, see §5) with a review-status manifest |
| 8B.3 | Baselines with no training: detector, pose, scene, tracking (ByteTrack/BoT-SORT on candidates), association, temporal rules | [now] on public and synthetic data; real evaluation needs G1/G2 | Baseline table with CIs on the locked set |
| 8B.4 | Detector fine-tuning: RT-DETR r50 (Apache-2.0), federated loss on Open Images plus COCO, restaurant classes | G1 + G2 + G6 for full runs. Bounded smoke [now] | Improvement over the 8B.3 baseline on the locked set, per class with CIs |
| 8B.5 | Segmentation: SAM-family masks for persons and furniture only where they help association | Reviewed masks (G1) | Mask IoU on a reviewed sample |
| 8B.6 | Pose: seated, standing and walking posture from ViTPose / RTMPose; occlusion by tables | G1 (reviewed restaurant keypoints) or G4 | Posture accuracy on venue data |
| 8B.7 | Anonymous multi-object tracking: ByteTrack / BoT-SORT, temporary ids only, no re-identification across sessions | G4 for real evaluation; synthetic v2 for integration | IDF1 / HOTA on reviewed clips |
| 8B.8 | Spatial association with digital-twin geometry (`layoutDocument`, calibrated homography), posture, persistence, explicit `unknown` | Camera calibration (Phase 9 contract) and G4 | Association accuracy against POS truth (`rest_assignments`) |
| 8B.9 | Occupancy and counting: table and seat occupancy, party size, stale or unknown handling, calibration | 8B.8 | ≥ 98 % occupancy agreement on venue data (target, not claim) |
| 8B.10 | Temporal action recognition: approach, seating, delivery, departure, cleaning | G4 (≥ 1,000 reviewed clips) | Temporal P/R, boundary error |
| 8B.11 | Fusion into observation events with uncertainty; advisory only | 8B.7–8B.10 | Event contract tests; no authoritative POS effects |
| 8B.12 | Optimisation: ONNX export, CPU and GPU parity, quantisation where justified, latency and throughput | Trained or selected model | Parity ≤ documented tolerance; latency report |
| 8B.13 | Model registry: ids, weights, configs, dataset version, licence, evaluation, rollback | [now] (schema) | Registry entries for every model used |
| 8B.14 | Independent evaluation: venue, viewpoint, lighting, occlusion, crowding, calibration, failure analysis | G2 + G4 | Evaluation report on data never used for any decision |
| 8B.15 | Phase 9 readiness: inference service and observation event contracts, calibration, hardware, privacy, failure recovery | 8B.11–8B.14 | Integration requirements, coordinated with the Codex-owned backend contracts |

**Recommended order once authorised:**
1. 8B.1 and 8B.13 schema.
2. 8B.3 baselines on public and synthetic data.
3. Owner decisions G2 and G1, then reviewer work on P0 items.
4. 8B.2 (`ssds-0.3.0` with review status).
5. 8B.3 on the locked set.
6. A bounded 8B.4 smoke on 4 GB.
7. Full 8B.4 only with G6.
8. 8B.6–8B.10 after G4.

**Full training must not start before all of these:**
- release status;
- reviewed evaluation availability;
- model licences;
- hardware;
- duration and resource estimates;
- written owner authorisation.

## 4a. Integration requirement from the Codex workstream (read-only, commit `8a9152e`)

Codex added `service-intelligence/contracts.ts → observationInput`, schema version 1. Its fields are eventId, cameraId, modelId,
modelVersion, layoutVersion, zoneId/tableId, trackId, occurredAt, confidence, occupancy, personCount, an event-type candidate,
cameraHealth and `simulated: literal(true)`.

**Implications for 8B.11 and 8B.15:**
- **Occupancy values:** the contract has occupied / vacant / unknown. The dataset labels `obstructed` and `partially_observed` must map
  to `unknown`, never to vacant.
- **Model identity:** `modelId` and `modelVersion` must come from the 8B.13 registry.
- **Layout:** `layoutVersion` must be the twin layout version used for calibration.
- **Real observations:** the contract currently accepts only simulated observations. Accepting real ones is a Codex/backend contract
  change, made through a documented integration requirement, not by Claude.
- **Track ids:** `trackId` must stay a temporary, anonymous id.

## 5. Next dataset version

`ssds-0.2.0` must not be rebuilt. The 20 Dec additions (synthetic v3, ops v3, Open Images candidates, review queue items) and any human review
results go into the next version with a documented relationship to 0.2.0.
- **0.2.1** if the additions are only extra candidate and synthetic files with unchanged real samples and labels.
- **0.3.0** if review changes labels or coverage, or a locked evaluation set is added.

## 6. Entry checklist

| Item | State |
|---|---|
| Immutable, audited, reproducible release | **Done:** `ssds-0.2.0` (0.1.0 and 0.1.1 preserved) |
| Licence and source registry with evidence | **Done:** verify-sources ok; owner decisions pending (G7) |
| Model licence gate | **Done:** every benchmarked model registered with a pinned revision |
| Human-reviewed evaluation set | **Blocked:** G1, G2 |
| Restaurant / CCTV real data, real video | **Blocked:** G3, G4 |
| Training hardware or budget | **Blocked:** G6 |
| Written 8B authorisation | **Not given** |
