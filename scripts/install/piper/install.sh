#!/usr/bin/env bash
# The verification program uses in-memory CAN only.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
export PYTHONPATH="$root/harness/src"
env_dir="${piper_venv:-$root/.venv-piper}"
python_bin="$env_dir/bin/python"
if [[ ! -x $python_bin ]]; then
  uv venv --python "${piper_python:-3.12}" "$env_dir"
fi
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
uv pip install --python "$python_bin" --build-constraint "$here/build_constraints.txt" -r "$here/requirements.txt"
# This repository runs the harness from its source tree. Make python -m work
# in the dedicated environment even when the shell has no PYTHONPATH.
site_dir=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$root/harness/src" > "$site_dir/rua_harness_piper.pth"
src="$(mktemp -d)"
trap 'rm -rf -- "$src"' EXIT
revision=d90e234ba8e408cfa964b38aa9120b3131fc9f85
git init -q "$src"
git -C "$src" fetch --depth 1 "${piper_sdk_remote:-https://github.com/agilexrobotics/pyAgxArm.git}" "$revision"
git -C "$src" checkout --detach "$revision"
git -C "$src" apply "$here/pyagxarm-firmware-fps.patch"
uv pip install --python "$python_bin" --no-deps --reinstall --no-build-isolation "$src"
# The SDK excludes its test slave from the wheel. Keep just its fixtures for future offline runs.
mkdir -p "$env_dir/virtual-can/tests/slaves"
cp "$src/tests/slaves/"{piper_can_slave,_can_payloads}.py "$env_dir/virtual-can/tests/slaves/"
touch "$env_dir/virtual-can/tests/"{,slaves/}__init__.py
uv pip check --python "$python_bin"
"$python_bin" "$here/verify_virtual.py"
