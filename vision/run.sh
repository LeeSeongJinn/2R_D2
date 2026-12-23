#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
unset PYTHONPATH
exec "$root/.venv/bin/python" "$root/tools/probe/vision_test.py" "$@"
