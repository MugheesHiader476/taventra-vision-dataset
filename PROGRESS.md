# Progress of ssds-0.3.0 (state of 26 December 2026)

## Goal
Release `ssds-0.3.0` with the best measured accuracy on real restaurant views it has never seen. Priorities, in order:
1. detect people, tables, chairs, booths, benches, sofas and counters;
2. classify each table as occupied, empty or unknown and count its people;
3. separate seated customers from people standing or walking nearby;
4. detect tableware, food, trays and cleaning equipment;
5. follow people anonymously and recognise seating, delivery, departure and cleaning.

It must beat `ssds-0.2.0` on a locked test. **There are no accuracy results yet.**

## Done
- **Audit of ssds-0.2.0** (model estimates): of the real images keep 1,506, relabel 5,864, drop 6,513 (`data/v3/audit_existing.jsonl`). The
  3,000 synthetic images are undecided until the comparison. Only about 341 old images show a wide dining room.
- **New real images**: 5,187 CC BY photos from CommonCatalog, each licence checked again at Flickr; 334 stills from MEVA security cameras (CC BY 4.0).
- **Evaluation set chosen**: 320 test, 109 validation, 39 CCTV stills from a real café camera. No photographer or near-duplicate is shared with
  the training data, old or new.
- **Labelling method**: guide, task sheets, two blind reviewers plus a third agent, merge tools, tests.
- **Training pool**: 8,251 images isolated from the evaluation set (180 MEVA, 3,496 new photos, 4,575 old real images).
- **Baseline**: a small detector (RT-DETR r18) trained on ssds-0.2.0 with seeds 1, 2 and 3. Not scored yet.
- **Tools written and tested**: evaluation with confidence intervals, test lock and guard, label calibration, training tables, blind quality check,
  anonymous tracker with sit/stand scoring.

### Label review
| Set | Settled | Open |
|---|---|---|
| Validation | 109 of 109 | none: `data/v3/truth/val.jsonl` written (5,220 objects) |
| Test | 176 of 320 | see the line on b11 to b25 below |
| CCTV | 1 of 39 | see the line on b36 to b39 below |

- Settled batches: pilot, b01 to b10, b26 to b35.
- b09 and b10: settled on 26 Dec 2026 by a third agent (b09R: 178 questions, b10R: 104 questions).
- b26 (t310 to t319, v000, v001): settled on 26 Dec 2026 (b26K, b26M, 157 questions, b26R); `tools/truth3.py` then wrote the validation file.
- b11 to b25 and b36 to b39 (updated 27 Dec 2026 05:24 UTC): settled: b11, b12, b13; both reviews done, third agent next: b14, b15; review K done: b16; not started: b17, b18, b19, b20, b21, b22, b23, b24, b25, b36, b37, b38, b39.
- Raw model proposals reached 80 % precision and 68 % recall against the settled labels of the pilot, so every evaluation image needs the review.
- Exceptions to the procedure are listed in `data/v3/answers/eval/NOTES.md`.

## Left to do, in this order
1. ~~**b26**, then `tools/truth3.py` writes the validation file.~~ Done 26 Dec 2026; steps 5 to 7 are unblocked.
2. Third agent for **b09 and b10**, then review b11 to b25 and b36 to b39.
3. **Label quality**: review the 24 blind images in `data/v3/review_blind` (no proposals shown) the same way into `data/v3/answers/blind/`, then
   `tools/blind_eval3.py score`. Targets: precision 98 %, recall 95 %, 90 % of boxes at IoU 0.75 or better, occupancy 98 %. If they are missed,
   improve the guide and labels, and report it honestly.
4. **Lock the test set** (`evalset3.lock`), by checksum of images and labels.
5. **Proposals for the training images** (GPU): 440 of 6,614 done, about 5 seconds per image on a 4 GB card.
   `tools/keep_running.py` restarts the job when it hangs.
6. **Training tables** with `tools/build_tables3.py`: real only, and real plus different amounts of synthetic images. Review rare classes, occupancy,
   disagreements and a random sample of these training labels.
7. **Compare on validation** (GPU, about 30 minutes per run): three seeds per version, same frozen recipe (`[train3]` in `config/default.toml`), per class
   and condition with confidence intervals (`tools/run_train3.py`, `tools/eval_val3.py`). Fix the worst errors, drop sources that do not help, repeat until two
   rounds bring no clear gain.
8. **Video**: score the tracker on 16 café clips (`tools/meva_clips.py` downloads them). The sit/stand rule found only 12 of 71 events on the four
   tuning clips even with perfect boxes, so it needs a better idea. MEVA boxes only people in annotated activities, so false detections of people
   cannot be measured there.
9. **Before opening the locked test**, commit a file with the main metric, thresholds from validation and the win rule: the lower end of the paired
   confidence interval across seeds must be above zero. Then run the test **once**, on the old and new versions.
10. **Release**: extend export, split, audit and governance for the new sources and `agent_reviewed`; build `ssds-0.3.0` with checksums, licences, sources,
    split manifest and dataset card; run the audit and all tests.
11. **Deleting old data** only on the owner's machine, only if the new version wins, passes its audit and its checksums verify, with a log.

## Known limits
- Validation has only 2 sofas and 1 cleaning item, so accuracy for these classes cannot be reported reliably.
- Real CCTV comes from one café camera. That cannot prove accuracy for restaurants in general.
- Not usable: Roboflow and Kaggle (no login), Wikimedia Commons (unreachable from the owner's machine), Openverse (needs registration).

## Only on the owner's machine
The full `ssds-0.1.x` and `ssds-0.2.0` releases, synthetic images (the generator is in the code), MEVA clips (public, can be downloaded again) and model caches.
Old test files that need those releases fail or are skipped without them.

The test images and labels in this public repository are not secret. Never train on them.
