#!/usr/bin/env bash
# Runs scripts/reference.py with Python 3.12 to 3.14. Installs its packages into
# target/python only. Arguments go to reference.py.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

venv="$root/target/python"
find_venv() {
  for venv_python in "$venv/bin/python" "$venv/Scripts/python.exe"; do
    if [ -x "$venv_python" ]; then return 0; fi
  done
  return 1
}
if ! find_venv; then
  python=""
  for candidate in python3 python python3.14 python3.13 python3.12; do
    if command -v "$candidate" >/dev/null &&
      "$candidate" -c 'import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))' 2>/dev/null; then
      python="$candidate"; break
    fi
  done
  [ -n "$python" ] || { echo "Install Python 3.12, 3.13 or 3.14, for example from https://www.python.org/downloads/" >&2; exit 1; }
  mkdir -p "$root/target"
  "$python" -m venv "$venv"
  find_venv
fi
"$venv_python" -m pip install --quiet --disable-pip-version-check -r "$root/scripts/requirements.txt"
"$venv_python" "$root/scripts/reference.py" "$@"
