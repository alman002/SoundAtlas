#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -n "${SOUNDATLAS_PYTHON:-}" ]; then
  PY="$SOUNDATLAS_PYTHON"
else
  if ! test -x .venv-demo/bin/python; then
    if command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv .venv-demo
    elif command -v uv >/dev/null 2>&1 && REF="$(uv python find --no-python-downloads 3.12 2>/dev/null)"; then
      "$REF" -m venv .venv-demo
    else
      python3 -m venv .venv-demo
    fi
  fi
  PY=.venv-demo/bin/python
  if ! "$PY" -c 'import numpy,scipy; assert numpy.__version__=="2.3.5" and scipy.__version__=="1.17.0"' 2>/dev/null; then
    "$PY" -m pip install -r requirements.txt
  fi
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$PY" -m soundatlas.server "$@"
