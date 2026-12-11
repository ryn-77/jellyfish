#!/bin/bash
# GCE startup script: runs (or resumes) one shard of the tournament.
# It runs on every boot, so a preempted spot VM resumes where it stopped.
#
# Instance metadata it reads (all optional):
#   shard   k/n of the grid this VM runs           (default 0/1)
#   bucket  gs://... folder to copy results to     (default: none)
#   repo    git URL                                (default: course repo)
#   branch  git branch                             (default: main)
set -euo pipefail

meta() {
  curl -sf -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || true
}
SHARD=$(meta shard);   SHARD=${SHARD:-0/1}
BUCKET=$(meta bucket)
REPO=$(meta repo);     REPO=${REPO:-https://github.com/ryn-77/jellyfish.git}
BRANCH=$(meta branch); BRANCH=${BRANCH:-main}
DIR=/opt/jellyfish
LOG=$DIR/tournament.log
NAME="shard-${SHARD/\//-of-}"   # e.g. shard-0-of-4
export HOME=/root

if [ ! -d "$DIR/.git" ]; then
  apt-get update -q && apt-get install -yq git
  git clone --branch "$BRANCH" "$REPO" "$DIR"
fi
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi
cd "$DIR"
uv sync --frozen

upload() {
  if [ -n "$BUCKET" ]; then
    gcloud storage cp "$DIR/results/tournament/results.jsonl" "$BUCKET/$NAME.jsonl" -q || true
    gcloud storage cp "$LOG" "$BUCKET/$NAME.log" -q || true
  fi
}

# Copy partial results to the bucket every 10 minutes while running.
( while sleep 600; do upload; done ) &
UPLOADER=$!

echo "=== boot $(date -Is), shard $SHARD ===" >> "$LOG"
if uv run tournament.py run --shard "$SHARD" --progress 20 >> "$LOG" 2>&1; then
  echo "=== finished $(date -Is) ===" >> "$LOG"
else
  echo "=== FAILED $(date -Is): see the error above ===" >> "$LOG"
fi

kill $UPLOADER || true
upload
# With a bucket the results are safe, so stop the VM to stop paying for CPU.
if [ -n "$BUCKET" ]; then shutdown -h now; fi
