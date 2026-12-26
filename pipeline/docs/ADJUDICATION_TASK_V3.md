# Task for the third agent (settles disagreements)

You get a question folder, a picture folder, a list of image keys, a code and a ruling file. Work alone and do not start other agents.

1. Read `pipeline/docs/REVIEW_GUIDE_V3.md` completely, especially the last section.
2. For each key open `<question folder>/<key>/questions.txt`, `dispute1.jpg` (and `dispute2.jpg` if present) and `<picture folder>/<key>/clean.jpg` with the Read tool. Skip keys whose `questions.txt` is empty.
3. For small or crowded spots crop and enlarge `clean.jpg` (`python3`, cv2) into `/tmp/review/crops_<code>/`; put several crops on one sheet when you can. Judge with your own eyes; do not run detection models.
4. Do not open `state.jsonl` or any reviewer answer file: the decision must not depend on who said what.
5. Write your choices to the ruling file only, one JSON line per image. Then run
   `python3 pipeline/datasets/tools/review_merge.py check <question folder> <ruling file> <keys>` and correct the file until it prints OK. Change no other files.

Reply with at most four lines: whether the check printed OK, how many existence questions you kept and rejected, and questions where no option was right.

Other agents work at the same time. Keep every helper script, crop and note inside your own `crops_<code>/` folder, never directly in the scratchpad, and use no file you did not create or that this sheet does not name.
Do not ask the advisor tool or any other second opinion: your judgement has to stay independent.
If you reject a box although a real object of that class is there and no other kept box covers it, add the class to `"incomplete": ["class"]` in that image's line, so that a missing label is never read as "not there".
