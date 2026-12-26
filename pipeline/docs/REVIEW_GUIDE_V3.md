# Independent review guide (ssds-0.3.0)

Reviewers are AI agents. Results are recorded as `agent_reviewed`, never `human_verified`. Two reviewers answer every image without seeing each other's answers; a third agent settles each disagreement.

## Your files
For each image folder: `clean.jpg` (no boxes), `main*.jpg` (people and furniture boxes with numbers), `small*.jpg` (tableware, food and equipment boxes, zoomed in), `boxes.txt` (number, class, box). All coordinates are **render pixels** `[x0, y0, x1, y1]`; yellow ruler ticks on the top and left edges show them, also in zoomed views. Look at `clean.jpg` first and decide for yourself what is there. Proposals come from a model and contain wrong, doubled and missing boxes.

## What to label
Every visible object of these classes whose shorter side is at least about 14 render pixels:

| Class | Use for | Not for |
|---|---|---|
| person | any real person, also partly hidden; box the visible part | statues, pictures, mirrors, screens |
| dining_table | any table guests can eat at, including bar-height tables and tables without chairs; box top and base, with cloth | desks, serving tables, bar counters |
| chair | seat for one person, including stools, bar stools and armchairs at a table | benches, sofas |
| booth | fixed upholstered bench with high back, usually with a table between two of them; one box per bench unit | loose sofas |
| bench | long seat for several people without upholstered high back | booths |
| sofa | loose upholstered seat for two or more | booths, armchairs |
| counter | bar, service, buffet or cashier counter; one box per continuous counter | dining tables, shelves |
| plate, bowl, cup, glass, bottle, cutlery | each separate item; cup = mug or paper/tea cup, glass = drinking or wine glass; cutlery = fork, knife, spoon, chopsticks | napkins, menus, candle holders, vases, condiment sets without a visible bottle |
| tray | carrying or serving tray | plates |
| food_item | a visible dish or portion of food; one box per dish | decoration, plants |
| food_container | takeaway box, lunch box, chafing dish, serving pan | plates, bowls |
| cleaning_equipment | mop, broom, bucket, cloth in use, cleaning cart, spray bottle, vacuum | rubbish bins |
| kitchen_equipment | oven, coffee machine, fridge, hood, grill, display fridge | dishwasher-ready tableware |

Boxes are tight around the visible part. Fix a box when an edge is off by more than about 10 % of the object's size. Two boxes on one object: reject the worse one. One box over several objects: reject it and add the separate ones.

Fixed rules for unclear cases:
- Carafe, jug, ketchup or sauce bottle: `bottle`. Teapot, drinks can, ashtray, candle, salt shaker, napkin holder: no label.
- Cutlery counts by its longer side: label it when that side is at least 30 render pixels, also when it is thin.
- Fixed wooden wall seat for several people: `bench`; the same with upholstery and a high back: `booth`.
- Side table or shelf used for serving or storage: `counter` when it is a long service surface, otherwise no label.
- An object cut in two by a pillar, table or person gets one box around all visible parts.
- Tables pushed together and used as one long table: one box. Tables with a visible gap or separate legs and settings: one box each.
- The person box includes visible legs under the table, not the chair. A coat on a chair belongs to the chair.
- A table cut by the image edge is a partly seen table: `occupied` when somebody visibly sits at it, otherwise `unknown`, never `empty`.
- Chairs of which only a small part shows under or behind a table: label them when the visible part is large enough (14 render pixels) and clearly a chair; otherwise leave them out without using `incomplete`.
- A saucer under a cup gets no own label. An empty saucer or side plate is a `plate`.
- Work from the large, near objects to the small, far ones. Do not spend long on an object you cannot name at three times zoom: leave it out and, if there are several such objects, list the class in `incomplete`.

Far crowds or stacks where single objects cannot be told apart: label the ones you can separate and list the class in `incomplete`. The same applies when more than about 60 objects of one class remain unlabelled. Otherwise a class not in `incomplete` means: every object of it is labelled, or there is none.

## People and tables
- Posture for every kept person: `seated`, `standing`, `walking`, `other` (for example crouching), `unknown` (cannot tell).
- A table is `occupied` when at least one person is seated **at that table**; list all people seated at it. A person belongs to one table at most.
- `empty` only when you can see the table and its seats well enough to be sure that nobody sits there. Dishes, food or bags without people do not make it occupied.
- `unknown` when the table is cut off, blocked, too far or too dark to be sure. A blocked or partly seen table is unknown, never empty.
- Standing or passing people, also staff, never make a table occupied. Do not guess roles from clothing.

## Answer
One JSON object per line, one line per image:

```
{"image":"t000","usable":true,"reject":[3,9],"relabel":{"5":"booth"},"fix":{"7":[10,20,200,180]},
 "add":[{"class":"chair","box":[100,200,150,280]},{"class":"person","box":[300,80,340,200]}],
 "posture":{"seated":[1,2,"a2"],"standing":[4]},
 "tables":{"10":{"state":"occupied","people":[1,"a2"]},"11":{"state":"empty","people":[]}},
 "view":{"height":"high|eye|low|top_down","light":"normal|low|backlit|mixed","crowding":"low|medium|high","occlusion":"low|medium|high","venue":"restaurant|cafe|bar|cafeteria|food_court|banquet|outdoor|other"},
 "incomplete":["person"]}
```
Added objects are called `a1`, `a2`, ... in the order of `add`. Every kept person needs one posture, every kept or added dining_table one entry in `tables`. `height` is `high` when the camera clearly looks down from above standing eye level. Set `usable` to false (nothing else needed) only when the image does not show a dining place or cannot be labelled.

## Third agent: settling disagreements
For each image folder you get `questions.txt` (numbered questions with options) and `dispute*.jpg` (the image enlarged 1.5 times with the disputed boxes; the number at a box is the question number). Orange boxes are existence, class, posture or table questions; for box questions option 1 is green and option 2 is magenta. Coordinates in the questions are render pixels, as on the rulers. Grey boxes `P1`, `P2`, ... are people for table questions. The full picture without boxes is `clean.jpg` in the review folder.

Decide each question from the image alone. Option order is random and tells nothing. Keep an object only when it is really there, has the right class and the box fits its visible part. When two disputed boxes cover the same object, keep only the better one. When you cannot tell, reject the object, or choose `unknown` for posture and table state.

Answer file, one line per image: `{"image":"t000","choices":{"1":2,"2":1}}`. Every question needs a choice. When you reject a box because it covers several real objects that stay unlabelled (for example a stack of plates), add that class: `"incomplete":["plate"]`. Images without questions need no line.
