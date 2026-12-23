#!/usr/bin/env bash
# Trains, goes on by itself after a crash, then scores the new models and the old one. Start it in tmux.
# Usage: tools/run_and_score.sh <run name> <old model> <train.py arguments...>
set -uo pipefail
cd "$(dirname "$0")/.."
RUN=$1 OLD=$2; shift 2
PYTHON=${PYTHON:-.venv/bin/python}
DIR=runs/$RUN; mkdir -p "$DIR"
say() { echo "$(date '+%F %T') $*" | tee -a "$DIR/status.txt"; }

say "training"
for try in 1 2 3 4 5; do
  "$PYTHON" train.py --run_name "$RUN" --init_from "$OLD" --resume "$@" >> "$DIR/train.log" 2>&1 && break
  say "stopped with an error (try $try), going on from the last save"
  [ "$try" = 5 ] && { say "FAILED, see train.log"; exit 1; }
  sleep 20
done
say "trained, scoring"
for model in "best $DIR/ppo-best.pth" "latest $DIR/ppo-latest.pth" "old $OLD"; do
  set -- $model
  for way in false true; do
    "$PYTHON" eval.py --model_path "$2" --laps 5 --held_out_laps 10 --reverse $way --out_dir "$DIR/score-$1-reverse-$way" >> "$DIR/score.log" 2>&1 \
      && say "scored $1, reverse $way" || say "scoring $1, reverse $way FAILED, see score.log"
  done
done
say "DONE"
