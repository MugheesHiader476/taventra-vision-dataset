# Prompt for Claude Duet

Copy everything below the line.

---

Continue the Taventra vision dataset in https://github.com/MugheesHiader476/taventra-vision-dataset. Clone it, then read `CLAUDE.md`, `PROGRESS.md` and
`pipeline/docs/REVIEW_GUIDE_V3.md` completely before you change anything.

**Goal:** release `ssds-0.3.0`, a dataset of real restaurant views on which a small detector beats `ssds-0.2.0` on a locked test set it has never seen.
Most important are people, tables, chairs, booths, benches, sofas and counters, then table occupancy and seated or standing people, then tableware
and cleaning equipment, then anonymous tracking.

**Do not repeat finished work.** The settled labels, image selection, training pool and trained baseline are in the repository or its release. The list
"Left to do, in this order" in `PROGRESS.md` is your plan.

**Start with this:**
1. Do the setup in `CLAUDE.md`, run the tests and `./get_data.sh review`.
2. Review batch b26 with two independent reviewers and a third agent. It holds the last two validation images.
3. Give b09 and b10 to a third agent. Both reviews are already there.
4. Review b11 to b25 and b36 to b39, then the 24 blind images, then lock the test set.

If you have a GPU, also run the training proposals, the comparison trainings and the scoring. If you have none, do all the review and code work, prepare the
exact commands for the GPU steps and write in `PROGRESS.md` that they wait for the owner's machine.

**Rules:** follow "Rules that never change" in `CLAUDE.md`. In particular: never train or tune on evaluation images, mark a blocked table as unknown,
record labels as `agent_reviewed`, report only measured results, do no face recognition or identification of people, spend no money, and put no secrets
or private data in this public repository. Run the locked test only once, after the metric and win rule are committed.

Work without asking me questions. If something is blocked, record it and take the next best step. After each step update `PROGRESS.md`, commit on a branch
and open a pull request. Finish with a plain-language report: old and new scores, what was added and dropped, how labels were reviewed, and what still
limits real-life accuracy.
