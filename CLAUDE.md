# Instructions for the agent continuing this work (Claude Duet)

Read `PROGRESS.md` first, then `pipeline/docs/REVIEW_GUIDE_V3.md`. Work in this repository only. The main Taventra product is a separate private
repository; do not add its code here.

## Setup
```
python3 -m venv .venv && . .venv/bin/activate
pip install numpy opencv-python-headless scipy pillow pytest
export PYTHONPATH=pipeline/datasets
python -m pytest -q pipeline/datasets/tests/test_review3.py pipeline/datasets/tests/test_eval3.py pipeline/datasets/tests/test_pseudo3.py pipeline/datasets/tests/test_evalset3.py pipeline/datasets/tests/test_video3.py
./get_data.sh review          # pictures for the open review batches
sh pipeline/datasets/tools/review_status.sh
```
Training and proposals also need `pipeline/requirements-ml.txt`, a CUDA GPU (4 GB is enough), `./get_data.sh all` and the pretrained models from
Hugging Face (cache folder `data/models/hf/hub`).

## Rules that never change
- The evaluation images (`data/v3/eval_selection.jsonl`: test, val, cctv) are never used for training, pseudo-labelling or data selection. The test
  set is not used for tuning either. Once locked, `evalset3.guard` refuses them.
- A blocked or partly seen table is `unknown`, never `empty`. A class that is not fully labelled in an image goes into `incomplete`.
- Labels are `agent_reviewed`, never `human_verified`. Report only measured results.
- No face recognition, biometrics, emotion recognition or identity tracking. Track ids are temporary. Do not guess staff roles from appearance.
- New images need a licence that allows commercial use, changes and sharing without ShareAlike. Read the current licence and record it.
- No synthetic images in validation or test. Do not run full production training.
- Do not delete old data. That needs a winning locked test first, and the old releases are only on the owner's machine.
- This repository is public: no secrets, private e-mail addresses or private paths.

## Reviewing a batch
Batches of 12 images are in `data/v3/review_eval/bNN`; the image keys are in its `items.jsonl`. For each batch:
1. Two reviewers, each in a fresh context, follow `pipeline/docs/REVIEW_TASK_V3.md` with codes `bNNK` and `bNNM`, and write
   `data/v3/answers/eval/bNNK.jsonl` and `bNNM.jsonl`. They never see each other's answers and ask nobody for a second opinion.
2. `python pipeline/datasets/tools/review_merge.py disputes data/v3/review_eval/bNN data/v3/answers/eval/bNN_q data/v3/answers/eval/bNNK.jsonl data/v3/answers/eval/bNNM.jsonl <keys>`
   only after both have **finished**; rebuilding later changes the question numbers.
3. A third agent in a fresh context follows `pipeline/docs/ADJUDICATION_TASK_V3.md` and writes `bNNR.jsonl`.
4. `review_merge.py check <bNN_q> <bNNR.jsonl> <keys>`, then `review_merge.py apply data/v3/review_eval/bNN <bNN_q> <bNNR.jsonl> data/v3/answers/eval/bNN_truth.jsonl`.
5. Commit the answers, ruling and truth file. Record anything unusual in `data/v3/answers/eval/NOTES.md`.

`review_status.sh` shows every batch and also does steps 2 and 4 by itself, so do not run it while a reviewer is still writing. Use the strongest model
available: a smaller one missed about four times as many objects. One review costs roughly 200,000 to 300,000 tokens, so run a few at a time.
If `check` says the questions were rebuilt after the ruling although they were not (git does not keep file times), run `touch` on the ruling file.
If the review pictures cannot be downloaded, move the batch folder away and run `tools/review_batches.py`; it redraws them from the images in git.

After each step update `PROGRESS.md`, commit on a branch and open a pull request to `main`.
