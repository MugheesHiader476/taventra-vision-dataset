#!/bin/sh
# Download the large files from the GitHub release and unpack them into data/.  Usage: ./get_data.sh review | train | models | all
set -e
cd "$(dirname "$0")"
URL=https://github.com/MugheesHiader476/taventra-vision-dataset/releases/download/handover-2026-12-26
case "$1" in
  review) F="review-packs-open.tar" ;;
  train) F="train-images-new.tar train-images-existing.tar" ;;
  models) F="baseline-models.tar" ;;
  all) F="review-packs-open.tar train-images-new.tar train-images-existing.tar baseline-models.tar" ;;
  *) echo "usage: $0 review|train|models|all"; exit 1 ;;
esac
mkdir -p .download
curl -fL -o .download/assets.sha256 "$URL/assets.sha256"
for f in $F; do
  curl -fL -C - -o ".download/$f" "$URL/$f"
  (cd .download && grep " $f\$" assets.sha256 | sha256sum -c -)
  tar -xf ".download/$f"
done
echo "done (the archives stay in .download/ and can be deleted)"
