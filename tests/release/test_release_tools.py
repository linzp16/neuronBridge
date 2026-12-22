from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_dual_release_checks_tag_pair_and_internal_tags(tmp_path):
    spec = importlib.util.spec_from_file_location("assets", ROOT / "scripts/release_assets.py")
    assets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(assets)
    version = (ROOT / "VERSION").read_text().strip()
    tag = "v" + version
    source = tmp_path / "inputs"
    source.mkdir()
    output = tmp_path / "out"
    info = f"neuronbridge-{version}.dist-info"

    def write(platform, internal):
        with zipfile.ZipFile(source / f"neuronbridge-{version}-cp312-cp312-{platform}.whl", "w") as z:
            z.writestr(info + "/WHEEL", f"Tag: cp312-cp312-{internal}\n")
            z.writestr(info + "/METADATA", f"Version: {version}\n")

    linux = "manylinux_2_31_x86_64"
    write("win_amd64", "win_amd64")
    with pytest.raises(ValueError):
        assets.collect(source, output, tag)
    write(linux, "win_amd64")
    with pytest.raises(ValueError):
        assets.collect(source, output, tag)
    write(linux, linux)
    (source / "raw").mkdir()
    (source / "raw" / f"neuronbridge-{version}-cp312-cp312-win_amd64.whl").write_bytes(b"raw")
    with pytest.raises(ValueError):
        assets.collect(source, output, "v0")
    assets.collect(source, output, tag)
    assert len((output / "SHA256SUMS").read_text().splitlines()) == 2


def load_wheel_inspector():
    path = ROOT / "scripts" / "inspect_neuronbridge_wheel.py"
    spec = importlib.util.spec_from_file_location("wheel_inspector", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_versions_are_consistent():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_release_metadata.py"), "--root", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    expected_version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert set(report["versions"].values()) == {expected_version}
    assert report["project_license_present"] == (ROOT / "LICENSE").is_file()
    assert report["public_release_ready"] == report["project_license_present"]


def test_wheel_inspector_accepts_required_runtime_layout(tmp_path: Path):
    wheel = tmp_path / "neuronbridge-0.1.0a0-cp312-cp312-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("neuronbridge/_core.cp312-win_amd64.pyd", b"pyd")
        archive.writestr("neuronbridge/cudart64_12.dll", b"cuda")
        archive.writestr("neuronbridge/pinocchio_default.dll", b"pin")
        archive.writestr("neuronbridge/libzmq-mt-4_3_5.dll", b"zmq")
    report = load_wheel_inspector().inspect_wheel(wheel)
    assert report["result"] == "PASS"
    assert report["platform"] == "windows"
    assert report["native_dll_count"] == 3


def test_wheel_inspector_accepts_linux_cuda_layout(tmp_path: Path):
    wheel = tmp_path / (
        "neuronbridge-0.1.0a0-cp312-cp312-manylinux_2_28_x86_64.whl"
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "neuronbridge/_core.cpython-312-x86_64-linux-gnu.so", b"extension"
        )
        archive.writestr(
            "neuronbridge.libs/libpinocchio_default-a1b2c3.so.4", b"pin"
        )
        archive.writestr("neuronbridge.libs/libzmq-d4e5f6.so.5", b"zmq")
    report = load_wheel_inspector().inspect_wheel(wheel)
    assert report["result"] == "PASS"
    assert report["platform"] == "linux"
    assert report["native_shared_object_count"] == 3


def test_wheel_inspector_rejects_bundled_nvidia_driver(tmp_path: Path):
    wheel = tmp_path / (
        "neuronbridge-0.1.0a0-cp312-cp312-manylinux_2_28_x86_64.whl"
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "neuronbridge/_core.cpython-312-x86_64-linux-gnu.so", b"extension"
        )
        archive.writestr("neuronbridge.libs/libcuda.so.1", b"driver")
    report = load_wheel_inspector().inspect_wheel(wheel)
    assert report["result"] == "FAIL"
    assert "neuronbridge.libs/libcuda.so.1" in report["forbidden_entries"]


def test_wheel_inspector_rejects_build_products(tmp_path: Path):
    wheel = tmp_path / "neuronbridge-invalid.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("neuronbridge/Release/debug.pdb", b"debug")
    report = load_wheel_inspector().inspect_wheel(wheel)
    assert report["result"] == "FAIL"
    assert report["forbidden_entries"]
    assert report["missing_requirements"]


def test_ci_separates_hosted_checks_from_cuda_release_runner():
    hosted = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    cuda = (ROOT / ".github" / "workflows" / "windows-cuda-release.yml").read_text(encoding="utf-8")
    linux_cuda = (ROOT / ".github" / "workflows" / "linux-cuda-release.yml").read_text(
        encoding="utf-8"
    )
    assert "runs-on: windows-2022" in hosted
    assert "NR_ENABLE_CUDA=ON" not in hosted
    assert "runs-on: [self-hosted, Windows, X64, neuronbridge-cuda]" in cuda
    assert "validate_neuronbridge_wheel.ps1" in cuda
    assert "runs-on: [self-hosted, Linux, X64, neuronbridge-cuda]" in linux_cuda
    assert "release_linux.sh" in linux_cuda
    assert "build_linux_focal_wheel.sh" in (ROOT / "scripts/release_linux.sh").read_text()


def test_portable_bundle_owns_python_and_offline_dependencies():
    script = (ROOT / "scripts" / "build_neuronbridge_offline_bundle.ps1").read_text(encoding="utf-8")
    assert 'Join-Path $runtimeDir "python.exe"' in script
    assert "--no-index" in script
    assert "--ignore-installed" in script
    assert "SHA256SUMS.txt" in script


def test_python_extension_bundles_msvc_and_openmp_runtimes():
    root_cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    cmake = (ROOT / "python" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "CMAKE_INSTALL_OPENMP_LIBRARIES TRUE" in cmake
    assert "include(InstallRequiredSystemLibraries)" in cmake
    assert "${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}" in cmake
    assert 'install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION neuronbridge)' in cmake
    assert "private_runtime_directory.py" in cmake
    assert "_nr_private_runtime_install_result" in cmake
    assert "NR_BUNDLE_MSVC_RUNTIME=OFF would create an unsafe" in root_cmake


def test_wheel_and_build_tree_share_private_runtime_rewriter():
    directory_tool = (
        ROOT / "scripts" / "private_runtime_directory.py"
    ).read_text(encoding="utf-8")
    wheel_tool = (ROOT / "scripts" / "private_runtime_wheel.py").read_text(
        encoding="utf-8"
    )
    assert "def privatize_directory" in directory_tool
    assert "public_runtime_dependencies" in directory_tool
    assert "from private_runtime_directory import privatize_directory" in wheel_tool
    assert "privatize_directory(package_dir)" in wheel_tool


def test_linux_cuda_full_feature_build_is_wired_without_cpu_feature_removal():
    root_cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    native_cmake = (ROOT / "cmake" / "NeuronBridgeNativeCore.cmake").read_text(
        encoding="utf-8"
    )
    python_cmake = (ROOT / "python" / "CMakeLists.txt").read_text(encoding="utf-8")
    linux_build = (ROOT / "scripts" / "build_neuronbridge_wheel.sh").read_text(
        encoding="utf-8"
    )
    assert "include(platforms/LinuxGNU)" in root_cmake
    assert "CMAKE_POSITION_INDEPENDENT_CODE ON" in root_cmake
    assert "neuronbridge_core_cpp" in native_cmake
    assert "neuronbridge_core_cuda" in native_cmake
    assert "neuronbridge_dense_runtime" in native_cmake
    assert 'INSTALL_RPATH "$ORIGIN"' in python_cmake
    assert "-DNR_ENABLE_CUDA=ON" in linux_build
    assert "auditwheel repair" in linux_build
