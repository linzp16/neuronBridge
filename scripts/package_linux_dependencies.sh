#!/usr/bin/env bash
# Inputs: verified SDK package cache (conda/, wheels/), Pinocchio URDF sources, output tar.
set -euo pipefail
base=$(realpath "${1:?SDK bundle directory}")
urdf=$(realpath "${2:?Pinocchio URDF source directory}")
out=$(realpath -m "${3:?output tar}")
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
(cd "$base" && sha256sum -c --quiet SHA256SUMS)
mkdir -p "$stage/bundle/urdf" "$(dirname "$out")"
cp -r "$base/conda" "$base/wheels" "$stage/bundle/"
mkdir "$stage/bundle/test"
cp "${4:?packaging wheel for clean venv}" "$stage/bundle/test/"
cp "$urdf/model.cpp" "$urdf/utils.cpp" "$stage/bundle/urdf/"
cd "$stage/bundle"
sha256sum conda/*/* wheels/*.whl urdf/*.cpp test/*.whl > SHA256SUMS
tar --format=gnu --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX -cf "$out" -C "$stage" bundle
sha256sum "$out"
