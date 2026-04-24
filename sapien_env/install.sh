#!/usr/bin/env bash
# Create a project venv and install SAPIEN + deps.
# Safe to re-run.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "${HERE}"

# SAPIEN wheels target CPython 3.10-3.12. Ubuntu 24.04 ships python3.12.
PY="${PY:-python3.12}"
if ! command -v "${PY}" >/dev/null 2>&1; then
  echo "python3.12 not found; install it with: sudo apt install python3.12 python3.12-venv" >&2
  exit 1
fi

if [ ! -d .venv ]; then
  "${PY}" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

pip install --upgrade pip wheel
pip install -r requirements.txt

# System libs SAPIEN's renderer needs at runtime (Vulkan).
# apt packages only installed if missing.
need_apt=()
for pkg in libvulkan1 vulkan-tools mesa-vulkan-drivers libx11-6 libxrandr2 libxinerama1 libxcursor1 libxi6 libgl1; do
  if ! dpkg -s "${pkg}" >/dev/null 2>&1; then need_apt+=("${pkg}"); fi
done
if [ "${#need_apt[@]}" -gt 0 ]; then
  echo "installing system libs: ${need_apt[*]}"
  sudo apt update
  sudo apt install -y "${need_apt[@]}"
fi

echo
echo "done. activate with:  source ${HERE}/.venv/bin/activate"
