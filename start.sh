#!/usr/bin/env bash
# QEngine: set up and start a model, with questions:  ./start.sh        (from any folder, as often as you like)
# The first time it makes .venv in this folder with the Python packages of the server. It asks for nothing without a terminal and never uses sudo itself.
# PYTHON=/path/to/python3 ./start.sh: this Python instead of the one it finds.
set -euo pipefail
export QE_FROM="$PWD"      # a folder that is typed later means the one from here
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
[ "$(uname -s)" = Linux ] || { echo "start.sh is for Linux. On Windows use the installer: https://github.com/bpx03/QEngine/releases" >&2; exit 1; }
[ -f tools/setup/prereq.py ] || { echo "start.sh: this folder is not complete (tools/setup is missing). Get it again: git clone https://github.com/bpx03/QEngine" >&2; exit 1; }

fits() { command -v "$1" > /dev/null 2>&1 && "$1" -c "import sys, venv; sys.exit(not ((3, 10) <= sys.version_info[:2] <= ($2)))" > /dev/null 2>&1; }
PY=""
if [ -n "${PYTHON:-}" ]; then
    fits "$PYTHON" "3, 99" && PY=$PYTHON || { echo "start.sh: PYTHON=$PYTHON is not a Python from 3.10 on" >&2; exit 1; }
else   # 3.12 is what QEngine is tested with; one that is newer than 3.14 only when there is no other
    for p in python3.12 python3.13 python3 python3.11 python3.14 python3.10 .venv/bin/python; do fits "$p" "3, 14" && { PY=$p; break; }; done
    [ -n "$PY" ] || ! fits python3 "3, 99" || PY=python3
fi
if [ -z "$PY" ]; then
    have=$(python3 --version 2> /dev/null || echo "none")
    how="install Python 3.12 with the package manager of your system"
    if command -v apt-get > /dev/null; then how="sudo apt update && sudo apt install python3        (Ubuntu 22.04, Debian 12 or newer: older ones have no Python that is new enough)"
    elif command -v dnf > /dev/null; then how="sudo dnf install python3.12"
    elif command -v pacman > /dev/null; then how="sudo pacman -S python"
    elif command -v zypper > /dev/null; then how="sudo zypper install python312        (Leap 16: python313)"; fi
    printf 'start.sh: QEngine needs Python 3.10 or newer (found: %s).\n  %s\n' "$have" "$how" >&2
    exit 1
fi
for a in "$@"; do case "$a" in -h|--help) exec "$PY" -m tools.setup.wizard --help ;; esac; done      # nothing is installed to read the help
"$PY" -m tools.setup.prereq --venv
WIZARD=tools.setup.wizard; [ -f tools/setup/wizard.py ] || WIZARD=tools.setup.prereq   # (until the wizard is there: what this computer is and what it lacks)
exec .venv/bin/python -m $WIZARD "$@"
