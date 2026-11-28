#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
mode="${1:-full}"
if [[ $# -gt 0 ]]; then shift; fi

case "$mode" in
  setup)
    if ! command -v uv >/dev/null; then
      printf 'Install uv with brew install uv, then run %s setup again.\n' "$0" >&2
      exit 2
    fi
    if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.13 .venv; fi
    exec uv pip install --python .venv/bin/python -r requirements.txt "$@"
    ;;
  full|verify) ;;
  *)
    printf 'Usage: %s [setup|full|verify] [options]\n' "$0" >&2
    exit 2
    ;;
esac

if [[ ! -x .venv/bin/python ]]; then
  printf 'Run %s setup first.\n' "$0" >&2
  exit 2
fi
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PWD/.venv/ultralytics}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.venv/matplotlib}"

case "$mode" in
  full) exec .venv/bin/python ui.py --config config/default.json --source idle "$@" ;;
  verify) exec .venv/bin/python tools/verify_models.py --inference --auxiliary "$@" ;;
esac
