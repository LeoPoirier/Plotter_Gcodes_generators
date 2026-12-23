#!/usr/bin/env bash

set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# The Python environment is here, or on this computer if the project is on a
# network drive, where it can't be.
LOCAL_VENV="${XDG_DATA_HOME:-$HOME/.local/share}/plotter-gcodes/venv"
PYTHON="$SCRIPT_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$LOCAL_VENV/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Virtual environment not found."
    echo "Create it with:"
    echo "  python -m venv .venv"
    echo "  .venv/bin/python -m pip install -r REQUIREMENTS"
    echo "On a network drive, use \"$LOCAL_VENV\" instead of .venv"
    exit 1
fi

exec "$PYTHON" "$SCRIPT_DIR/Src/plotter_gui.py"
