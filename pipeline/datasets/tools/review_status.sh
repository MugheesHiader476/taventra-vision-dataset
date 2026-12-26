#!/bin/sh
# Review progress. Outputs older than their inputs are rebuilt; start a third agent only after both reviewers have reported.
# Merges every batch whose two answers are valid and that has no question folder yet; applies finished rulings.
old() { [ -f "$1" ] && [ $(( $(date +%s) - $(stat -c %Y "$1") )) -gt 90 ]; }          # still being corrected by its agent? then wait
cd "$(dirname "$0")/.." || exit 1
D=../../data/v3; P=${PY:-python3}; A=$D/answers/eval
for f in "$D"/review_eval/b*; do
  b=$(basename "$f"); K=$($P -c "import json;print(*[json.loads(l)['key'] for l in open('$f/items.jsonl')])")
  if [ -f "$A/${b}_truth.jsonl" ]; then echo "$b DONE"; continue; fi      # to redo a batch, move its truth file away
  k=no; m=no; r=no
  [ -f "$A/${b}K.jsonl" ] && k=$($P tools/review_answers.py "$f" "$A/${b}K.jsonl" $K | tail -1 | cut -c1-40)
  [ -f "$A/${b}M.jsonl" ] && m=$($P tools/review_answers.py "$f" "$A/${b}M.jsonl" $K | tail -1 | cut -c1-40)
  case "$k$m" in OK*OK*) old "$A/${b}K.jsonl" && old "$A/${b}M.jsonl" && { { [ "$A/${b}_q/state.jsonl" -nt "$A/${b}K.jsonl" ] && [ "$A/${b}_q/state.jsonl" -nt "$A/${b}M.jsonl" ]; } || $P tools/review_merge.py disputes "$f" "$A/${b}_q" "$A/${b}K.jsonl" "$A/${b}M.jsonl" $K; } ;; esac
  [ -f "$A/${b}R.jsonl" ] && r=$($P tools/review_merge.py check "$A/${b}_q" "$A/${b}R.jsonl" $K | tail -1 | cut -c1-50)
  case "$r" in OK*) old "$A/${b}R.jsonl" && { { [ "$A/${b}_truth.jsonl" -nt "$A/${b}R.jsonl" ] && [ "$A/${b}_truth.jsonl" -nt "$A/${b}_q/state.jsonl" ]; } || $P tools/review_merge.py apply "$f" "$A/${b}_q" "$A/${b}R.jsonl" "$A/${b}_truth.jsonl"; } ;; esac
  echo "$b K:$k M:$m R:$r $([ -f "$A/${b}_truth.jsonl" ] && echo DONE)"
done
[ -r /sys/class/power_supply/AC/online ] && echo "proposals $(wc -l < $D/proposals_eval.jsonl)/468, AC $(cat /sys/class/power_supply/AC/online), battery $(cat /sys/class/power_supply/BAT0/capacity)%"
