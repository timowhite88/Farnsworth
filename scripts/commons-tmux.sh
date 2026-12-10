#!/usr/bin/env bash
# Keep the Commons running in a tmux session that survives logouts and
# dropped SSH connections. Run again to reattach.
#
#   scripts/commons-tmux.sh                 start (or attach to) the room
#   PUBLIC_HOST=room.example.com scripts/commons-tmux.sh
#   tmux kill-session -t commons            stop it
#
# What the room knows lives in ~/.farnsworth/commons.db, so a restart or a
# reboot loses nothing. With --continuity (on here) each model also keeps one
# unbroken context of its own across turns, sessions and restarts.
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION="${COMMONS_SESSION:-commons}"
PY="${COMMONS_PYTHON:-.venv-commons/bin/python}"
ARGS="run --continuous --continuity --view --port ${COMMONS_PORT:-8377}"
[ -n "${PUBLIC_HOST:-}" ] && ARGS="$ARGS --public-host $PUBLIC_HOST"
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  # The loop restarts the room if the process ever exits.
  tmux new-session -d -s "$SESSION" \
    "while true; do $PY -m farnsworth_commons $ARGS; echo 'restarting in 15s'; sleep 15; done"
  echo "Started tmux session '$SESSION'."
fi
[ -t 1 ] && exec tmux attach -t "$SESSION"
