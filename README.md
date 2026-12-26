# Taventra vision dataset

Work in progress on `ssds-0.3.0`, an object-detection dataset of real restaurant views: people, tables, chairs, booths, benches, sofas,
counters, tableware, food, trays and cleaning equipment, with table occupancy and seated/standing posture.

**Status: unfinished, stopped on 26 December 2026.** No accuracy has been measured yet and the test set is not locked.
Read [PROGRESS.md](PROGRESS.md) for what is done and what is left. Agents start with [CLAUDE.md](CLAUDE.md).

| Where | What |
|---|---|
| `pipeline/datasets` | Python pipeline (`ssds` package), tools, tests, config |
| `pipeline/docs` | labelling guide, task sheets for reviewers, ontology, source and licence registries |
| `data/v3` | labels, reviews, proposals, image selection, training pool, baseline run logs |
| `data/raw` | the 468 evaluation images, licence checks, MEVA annotations |
| GitHub release `handover-2026-12-26` | training images, review pictures, baseline models (`./get_data.sh`) |

## Licences and credits
- **Images** belong to their authors. `ATTRIBUTION.csv` lists author, source and licence of each one: CC BY 2.0 or "no known copyright
  restrictions" (Flickr, through CommonCatalog, Open Images and COCO) and CC BY 4.0 (MEVA, Kitware Inc. and IARPA). Keep these credits when
  you share anything. Some images were resized; labels were added.
- **COCO, LVIS and Open Images annotations** are CC BY 4.0.
- **Pipeline code and documents**: no licence is granted; all rights reserved by the repository owner.

## People in the pictures
The images are public photographs and staged research video. Labels say only "person", seated or standing. Do not use this data for face
recognition, biometrics, emotion recognition or to identify anyone. To have an image removed, open an issue with its file name.

## Label provenance
Labels in `data/v3/answers/**/*truth.jsonl` are `agent_reviewed`: two AI reviewers worked independently and a third settled their
disagreements. **No human has verified them.** Proposals are raw model output.
