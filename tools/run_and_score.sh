#!/usr/bin/env bash
# Trains, goes on by itself after a crash, then picks the best model and scores it and the old one. Start it in tmux.
# FROM=<model> starts from the weights of that model instead of from scratch.
# Usage: tools/run_and_score.sh <run name> <old model> <train.py arguments...>
set -uo pipefail
cd "$(dirname "$0")/.."
RUN=$1 OLD=$2; shift 2
PYTHON=${PYTHON:-.venv/bin/python}
DIR=runs/$RUN; mkdir -p "$DIR"
say() { echo "$(date '+%F %T') $*" | tee -a "$DIR/status.txt"; }

say "training"
for try in 1 2 3 4 5; do
  "$PYTHON" train.py --run_name "$RUN" ${FROM:+--init_from "$FROM"} --resume "$@" >> "$DIR/train.log" 2>&1 && break
  say "stopped with an error (try $try), going on from the last save"
  [ "$try" = 5 ] && { say "FAILED, see train.log"; exit 1; }
  sleep 20
done
say "trained, scoring"
for try in 1 2 3; do
  "$PYTHON" tools/pick_model.py "$DIR" --old "$OLD" ${PICK_ARGS:-} >> "$DIR/score.log" 2>&1 && break
  say "scoring stopped with an error (try $try), see score.log"
  [ "$try" = 3 ] && { say "FAILED"; exit 1; }
done
say "DONE"
