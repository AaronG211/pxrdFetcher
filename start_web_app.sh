#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PY_BIN="$VENV_DIR/bin/python"
STREAMLIT_BIN="$VENV_DIR/bin/streamlit"
REQUIREMENTS_FILE="$ROOT_DIR/requirements.txt"

if [[ ! -x "$PY_BIN" ]]; then
  python3 -m venv "$VENV_DIR"
fi

"$PY_BIN" -m pip install --upgrade pip >/dev/null

MISSING_PACKAGES="$(
  "$PY_BIN" - <<'PY'
import importlib.util
modules = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "fitz": "pymupdf",
    "openai": "openai",
    "matplotlib": "matplotlib",
    "streamlit": "streamlit",
}
missing = []
for module, package in modules.items():
    if importlib.util.find_spec(module) is None:
        missing.append(package)
print(" ".join(sorted(set(missing))))
PY
)"

if [[ -n "$MISSING_PACKAGES" ]]; then
  echo "Installing missing packages: $MISSING_PACKAGES"
  "$PY_BIN" -m pip install -r "$REQUIREMENTS_FILE"
fi

exec "$STREAMLIT_BIN" run "$ROOT_DIR/web_app.py" "$@"
