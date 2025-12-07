#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_PATH="$REPO_ROOT/src"
if [[ ":${PYTHONPATH-}:" != *":${SRC_PATH}:"* ]]; then
  export PYTHONPATH="${PYTHONPATH-}${PYTHONPATH:+:}${SRC_PATH}"
fi
exec uvicorn hr_ranking.api:app --reload "$@"
