"""Build a local Linux test wheel from an auditwheel-repaired CPython 3.12 wheel."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def build(wheel: Path, runtime: Path, output: Path) -> None:
    if not wheel.name.startswith("neuronbridge-") or "-cp312-cp312-manylinux" not in wheel.name:
        raise ValueError("Expected a repaired NeuronBridge cp312 manylinux wheel")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "wheel", "unpack", str(wheel), "-d", tmp], check=True)
        root, = Path(tmp).iterdir()
        libs = root / "neuronbridge.libs"
        # Keep the standard SONAME so other extensions reuse this runtime.
        # Two libstdc++ instances can crash pyzmq worker threads on Focal.
        init = root / "neuronbridge" / "__init__.py"
        source = init.read_text()
        anchor = "    _core = None"
        if source.count(anchor) != 1:
            raise ValueError("Cannot locate package initialization hook")
        init.write_text(source.replace(anchor, '    raise ImportError("Private runtime wheel: import neuronbridge first in a fresh process or use a compatible libstdc++.")'))
        original = "libstdc++.so.6"
        shutil.copyfile(runtime, libs / original)
        metadata, = root.glob("*.dist-info/WHEEL")
        lines = [line for line in metadata.read_text().splitlines() if not line.startswith("Tag:")]
        metadata.write_text("\n".join(lines).rstrip() + "\nTag: cp312-cp312-linux_x86_64\n")
        subprocess.run([sys.executable, "-m", "wheel", "pack", str(root), "-d", str(output)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.wheel, args.runtime, args.output)
