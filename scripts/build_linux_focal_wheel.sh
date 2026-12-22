#!/usr/bin/env bash
# Build on Ubuntu 20.04 x86_64 with the Stage 2 SDK and system libzmq3-dev.
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
sdk="$(realpath "${NR_DEPENDENCY_ROOT:?Set NR_DEPENDENCY_ROOT to the Stage 2 SDK}")"
[[ "$(getconf GNU_LIBC_VERSION)" == "glibc 2.31" ]]
[[ "$(/usr/bin/g++ -dumpversion)" == 9 ]]
grep -q 'PINOCCHIO_VERSION "3.1.0"' "$sdk/include/pinocchio/config.hpp"
export NR_BUILD_DIR="${NR_BUILD_DIR:-$scripts/../build/wheel-focal}"
export NR_DIST_DIR="${NR_DIST_DIR:-$scripts/../artifacts/wheel-focal}"
export NR_DEPENDENCY_MODE=SYSTEM NR_WHEEL_PLATFORM=manylinux_2_31_x86_64
export PYTHON_EXE="$sdk/bin/python3.12" PATH="$sdk/bin:$PATH"
export CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++ CUDACXX="$sdk/bin/nvcc"
unset CMAKE_TOOLCHAIN_FILE LD_PRELOAD CMAKE_PREFIX_PATH
mkdir -p "$NR_BUILD_DIR"
prefix="$(realpath "$NR_BUILD_DIR")/focal-deps"
mkdir -p "$prefix"/{include,lib}
ln -sfn "$sdk"/include/{boost,eigen3,pinocchio,urdf_*,console_bridge,tinyxml2.h,zmq.hpp} "$prefix/include/"
cp -L "$sdk"/lib/{liburdfdom_model.so,liburdfdom_model.so.4.0,libconsole_bridge.so.1.0,libtinyxml2.so.10} "$prefix/lib/"
for file in model.cpp utils.cpp; do
  if [[ -n "${NR_PINOCCHIO_URDF_SOURCE:-}" ]]; then
    cp "$NR_PINOCCHIO_URDF_SOURCE/$file" "$prefix/$file"
  elif [[ ! -s "$prefix/$file" ]]; then
    curl --fail --location --retry 2 --max-time 60 \
      "https://raw.githubusercontent.com/stack-of-tasks/pinocchio/v3.1.0/src/parsers/urdf/$file" \
      -o "$prefix/$file.tmp"
    mv "$prefix/$file.tmp" "$prefix/$file"
  fi
done
(cd "$prefix" && sha256sum -c - <<'SUMS'
60ea2cade78f9dc7f0b6d1c25ea2f365dd9822d1b5d2b817583bef5e166acab5  model.cpp
63f1a8f29d63d7143232d6ae0711f852ff4df827366aa0a36bfdec95ec9eb514  utils.cpp
SUMS
)
export LD_LIBRARY_PATH="$prefix/lib"
export CMAKE_ARGS="-DNR_FOCAL_PREFIX=$prefix"
bash "$scripts/build_neuronbridge_wheel.sh"
