#!/usr/bin/env bash
set -euo pipefail
bundle="$(realpath "${1:?Pass the extracted Linux bundle directory}")"
prefix="$(realpath -m "${2:?Pass a new environment path}")"
[[ ! -e "$prefix" ]] || { echo "Destination already exists: $prefix" >&2; exit 2; }
cd "$bundle"
sha256sum --check --quiet SHA256SUMS
spec="$(mktemp --suffix=.txt)"
trap 'rm -f "$spec"' EXIT
{
  echo '@EXPLICIT'
  for package in "$bundle"/conda/*/*; do
    printf 'file://%s\n' "$package"
  done
} > "$spec"
"${MICROMAMBA_EXE:-micromamba}" create --offline --no-rc -y -p "$prefix" -f "$spec"
"$prefix/bin/python3.12" -m pip install --no-index --no-deps --disable-pip-version-check wheels/*.whl
"$prefix/bin/python3.12" -c 'import pybind11, numpy, pytest, zmq, build, auditwheel'
