#!/usr/bin/env bash
# Prints the project's disk use and warns past the budget. Budget is 2 GB.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIMIT_MB=2048
USED_MB=$(du -sm "$PROJECT_DIR" 2>/dev/null | cut -f1)
echo "kao disk use: ${USED_MB} MB of ${LIMIT_MB} MB budget"
if [ "$USED_MB" -gt "$LIMIT_MB" ]; then
  echo "OVER BUDGET. Biggest items:"
  du -sm "$PROJECT_DIR"/* "$PROJECT_DIR"/.cache/* 2>/dev/null | sort -rn | head -8
  echo "Clean with: rm -rf .cache/uv .cache/pip profiles/raw media/generated  (then rerun this script)"
  exit 1
fi
