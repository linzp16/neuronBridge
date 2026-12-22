#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
work=$(mktemp -d "${RUNNER_TEMP:-/tmp}/nr-release-XXXXXXXX")
out=${NR_DIST_DIR:-$root/artifacts/wheel-focal}
export NR_DIST_DIR="$(realpath -m "$out")"
export NR_BUILD_DIR="$work/build" NR_DEPENDENCY_ROOT="$work/sdk"
export NR_PINOCCHIO_URDF_SOURCE="$work/bundle/urdf"
export MAMBA_ROOT_PREFIX="$work/mamba"
echo "Release workspace: $work"
archive=$(python3.12 scripts/release_assets.py verify linux-x86_64-gcc-cuda12)
tar -xf "$archive" -C "$work"
bash scripts/bootstrap_linux_dependencies.sh "$work/bundle" "$NR_DEPENDENCY_ROOT"
export PATH="$NR_DEPENDENCY_ROOT/bin:$PATH"
python3.12 scripts/check_release_metadata.py
bash scripts/build_linux_focal_wheel.sh
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
wheel=("$NR_DIST_DIR"/neuronbridge-*.whl)
[[ ${#wheel[@]} == 1 && ${wheel[0]} == *-cp312-cp312-manylinux_2_31_x86_64.whl ]]
# Use a separate host CPython so its ELF path cannot select SDK libstdc++.
"${NR_TEST_PYTHON:?Specify a standalone Python 3.12}" -m venv "$work/test"
py="$work/test/bin/python"
"$py" -m pip install --disable-pip-version-check --no-index --find-links "$work/bundle/wheels" --find-links "$work/bundle/test" pytest pyzmq "${wheel[0]}"
"$py" -m pip check
for first in zmq neuronbridge numpy matplotlib; do
    "$py" -I scripts/check_linux_import_order.py "$first"
done | tee "$NR_DIST_DIR/import-orders.jsonl"
"$py" -I scripts/validate_neuronbridge_wheel_cuda_runtime.py --output "$NR_DIST_DIR/cuda.json"
"$py" -I -m pytest -q -rs python/tests tests/python tests/release --junitxml="$NR_DIST_DIR/tests.xml"
