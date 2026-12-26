# Task for an independent label reviewer

You get a review folder, a list of image keys, a reviewer code and an answer file. Work alone and do not start other agents.

1. Read `pipeline/docs/REVIEW_GUIDE_V3.md` completely (the last section is for the third agent only).
2. For each key open `<folder>/<key>/clean.jpg` first with the Read tool, then `main*.jpg`, `small*.jpg` and `boxes.txt`. Judge with your own eyes. Do not run detection models or scripts that produce labels.
3. For crowded or small spots crop and enlarge `clean.jpg` (`python3`, cv2) into `/tmp/review/crops_<code>/`. Keep offset and zoom so that coordinates stay in render pixels. Two to five crops per image are normally enough; put several crops on one sheet when you can.
4. For every image reject wrong or doubled boxes, relabel wrong classes, fix loose boxes, add every missing object in scope, set postures, table states with their seated people, view fields and `incomplete`. A missing object is an error, and so is a box on nothing.
5. Write one JSON line per image to your answer file and nowhere else. Save after every few images. Do not open other files in the answers folder.
6. Run `python3 pipeline/datasets/tools/review_answers.py <folder> <answer file> <keys>` and correct your file until it prints OK. Change no other files.

Reply with at most four lines: whether the check printed OK, the numbers of added and rejected objects, and the keys you were least sure about.

Other agents work at the same time. Keep every helper script, crop and note inside your own `crops_<code>/` folder, never directly in the scratchpad, and use no file you did not create or that this sheet does not name.
Do not ask the advisor tool or any other second opinion: your judgement has to stay independent.
