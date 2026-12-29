#!/usr/bin/env bash
# Assemble the Windows package of QEngine on Linux (or any POSIX host): engine DLLs from the Windows build job, the
# embeddable CPython 3.13 with the server's packages (Windows wheels, installed cross-platform), the server, llama-swap,
# the launcher. Output: QEngine-<version>-win-x64.zip, QEngine-<version>-win-x64-setup.exe (NSIS), SHA256SUMS.
# Every download is checked against pins.env. Models are never bundled.
#
# Usage: packaging/windows/build_package.sh --engine DIR [--src REPO] [--version V] [--out DIR] [--cache DIR]
#                                           [--requirements FILE] [--no-installer]
#   --engine        folder with the DLLs of pins.env ENGINE_TARGETS, cudart64_13.dll, qe_build.txt
#                   (build_engines.ps1 -Out); refuses nvml.dll / nvcuda.dll
#   --requirements  the server requirements (default REPO/requirements.txt); the PY_EXCLUDE packages are left out
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$HERE/../.." && pwd)"
ENGINE="" VERSION="" OUT="" CACHE="" REQ="" INSTALLER=1
while [ $# -gt 0 ]; do
  case "$1" in
    --engine) ENGINE="$2"; shift 2 ;;
    --src) SRC="$(cd "$2" && pwd)"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --cache) CACHE="$2"; shift 2 ;;
    --requirements) REQ="$2"; shift 2 ;;
    --no-installer) INSTALLER=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$ENGINE" ] || { echo "--engine DIR is required" >&2; exit 2; }
ENGINE="$(cd "$ENGINE" && pwd)"
pin() { sed -n "s/^$1=//p" "$HERE/pins.env" | head -1; }
[ -n "$VERSION" ] || VERSION="$(tr -d '[:space:]' < "$SRC/VERSION")"
[ -n "$OUT" ] || OUT="$SRC/dist-win"
[ -n "$CACHE" ] || CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/qengine-winpkg"
[ -n "$REQ" ] || REQ="$SRC/requirements.txt"
[ -f "$REQ" ] || { echo "requirements file not found: $REQ (--requirements)" >&2; exit 2; }
mkdir -p "$OUT" "$CACHE"
OUT="$(cd "$OUT" && pwd)"

fetch() {  # fetch URL FILE SHA256: download unless a file with that hash is there; stop on a mismatch
  local url="$1" f="$2" sha="$3"
  if [ -f "$f" ] && echo "$sha  $f" | sha256sum -c --status; then return 0; fi
  echo "download $url"
  curl -fsSL --retry 3 -o "$f.part" "$url"
  if ! echo "$sha  $f.part" | sha256sum -c --status; then
    echo "SHA-256 mismatch for $url: expected $sha, got $(sha256sum "$f.part" | cut -d' ' -f1)" >&2
    rm -f "$f.part"; exit 1
  fi
  mv "$f.part" "$f"
}

NAME="QEngine-$VERSION-win-x64"
STAGE="$OUT/$NAME"
rm -rf "$STAGE"
mkdir -p "$STAGE"/{build,python,llama-swap}

# ---- engine libraries + CUDA runtime (next to the DLLs: ctypes does not search PATH for their dependencies)
IFS=, read -r -a targets <<< "$(pin ENGINE_TARGETS)"
for t in "${targets[@]}"; do
  [ -f "$ENGINE/$t.dll" ] || { echo "missing $ENGINE/$t.dll" >&2; exit 1; }
  cp "$ENGINE/$t.dll" "$STAGE/build/"
done
ls "$ENGINE"/cudart64_*.dll >/dev/null 2>&1 || { echo "missing cudart64_*.dll in $ENGINE" >&2; exit 1; }
cp "$ENGINE"/cudart64_*.dll "$STAGE/build/"
[ -f "$ENGINE/qe_build.txt" ] && cp "$ENGINE/qe_build.txt" "$STAGE/build/"
for bad in nvml.dll nvcuda.dll; do  # the driver's DLLs: never shipped
  if [ -n "$(find "$ENGINE" "$STAGE" -iname "$bad")" ]; then echo "$bad must not be in the package" >&2; exit 1; fi
done

# ---- embeddable CPython + the server packages (Windows wheels only, cp313)
PYV="$(pin PYTHON_VERSION)"; PYTAG="$(echo "$PYV" | cut -d. -f1,2 | tr -d .)"
fetch "https://www.python.org/ftp/python/$PYV/python-$PYV-embed-amd64.zip" "$CACHE/python-$PYV-embed-amd64.zip" "$(pin PYTHON_EMBED_SHA256)"
unzip -q "$CACHE/python-$PYV-embed-amd64.zip" -d "$STAGE/python"
# ._pth: the import path of the embedded interpreter (no PYTHONPATH, no user site, no script folder by default):
# the stdlib zip, site-packages, and the server folder (server/app.py imports its sibling modules)
printf '%s\r\n' "python$PYTAG.zip" "." "Lib\\site-packages" "..\\server" > "$STAGE/python/python$PYTAG._pth"
IFS=, read -r -a excl <<< "$(pin PY_EXCLUDE)"
REQ_BASE="$CACHE/requirements-win.txt"
pat="$(IFS='|'; echo "${excl[*]}")"
grep -v -i -E "^[[:space:]]*($pat)[[:space:]]*([=<>!~;[]|$)" "$REQ" > "$REQ_BASE"
echo "pip=$(pin PIP_VERSION)" | sed 's/=/==/' >> "$REQ_BASE"
for x in $(pin PY_WIN_EXTRA | tr , ' '); do echo "$x" >> "$REQ_BASE"; done
if [ ! -x "$CACHE/venv/bin/pip" ]; then python3 -m venv "$CACHE/venv"; fi
"$CACHE/venv/bin/pip" install -q --disable-pip-version-check --target "$STAGE/python/Lib/site-packages" \
  --platform win_amd64 --python-version "$(echo "$PYV" | cut -d. -f1,2)" --implementation cp --abi "cp$PYTAG" \
  --only-binary=:all: --no-compile -r "$REQ_BASE"
rm -rf "$STAGE/python/Lib/site-packages/bin"   # POSIX entry-point scripts of the cross install
find "$STAGE/python/Lib/site-packages" -maxdepth 1 -name '*.dist-info' -printf '%f\n' | sed 's/\.dist-info$//' | sort \
  > "$STAGE/python/packages.txt"

# ---- server (as in the Docker image: server/, VERSION, LICENSE, vectors/)
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$SRC/server/" "$STAGE/server/"
cp "$SRC/VERSION" "$SRC/LICENSE" "$STAGE/" 2>/dev/null || cp "$SRC/VERSION" "$STAGE/"
[ -d "$SRC/vectors" ] && rsync -a "$SRC/vectors/" "$STAGE/vectors/"

# ---- llama-swap (the release zip, SHA-256 pinned)
LSV="$(pin LLAMA_SWAP_VERSION)"
fetch "https://github.com/mostlygeek/llama-swap/releases/download/v$LSV/llama-swap_${LSV}_windows_amd64.zip" \
  "$CACHE/llama-swap_${LSV}_windows_amd64.zip" "$(pin LLAMA_SWAP_SHA256)"
unzip -q -o -j "$CACHE/llama-swap_${LSV}_windows_amd64.zip" llama-swap.exe LICENSE.md -d "$STAGE/llama-swap"

# ---- launcher, panel, wrappers, readme
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$HERE/payload/" "$STAGE/"
cp "$SRC/tools/setup/hw.py" "$SRC/tools/setup/hub.py" "$STAGE/panel/qepanel/"   # shared with the setup wizard of Linux
cp "$SRC/tools/setup/models.json" "$STAGE/panel/"
for f in "$STAGE"/*.bat; do sed -i 's/\r$//; s/$/\r/' "$f"; done   # CRLF whatever the checkout did
sed -i 's/\r$//; s/$/\r/' "$STAGE/README-WINDOWS.txt"
echo "$VERSION" > "$STAGE/launcher/package_version.txt"

# ---- guard: no models, no driver DLLs, no stray big files
# (vectors/*.gguf are small steering vectors, as in the Docker image, not models)
big="$(find "$STAGE" -iname '*.safetensors' -o -type f -size +1G)"
if [ -n "$big" ]; then echo "model-sized files in the package: $big" >&2; exit 1; fi
du -sh "$STAGE" | sed 's/^/package size: /'

# ---- zip + NSIS installer + checksums
rm -f "$OUT/$NAME.zip" "$OUT/$NAME-setup.exe"
( cd "$OUT" && zip -q -r -9 "$NAME.zip" "$NAME" )
if [ "$INSTALLER" = 1 ]; then
  makensis -V2 -DVERSION="$VERSION" -DSRCDIR="$STAGE" -DOUTFILE="$OUT/$NAME-setup.exe" \
    -DGPUCHECK="$HERE/installer_gpucheck.ps1" "$HERE/installer.nsi"
fi
files=("$NAME.zip"); [ "$INSTALLER" = 1 ] && files+=("$NAME-setup.exe")
( cd "$OUT" && sha256sum "${files[@]}" > "$NAME.sha256" )
cat "$OUT/$NAME.sha256"
