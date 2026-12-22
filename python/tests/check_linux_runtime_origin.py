"""Check the build-tree extension without developer library path overrides."""

from pathlib import Path
import sys

package, prefix = (Path(arg).resolve() for arg in sys.argv[1:])
sys.path.insert(0, str(package))
import neuronbridge._core as core

if not Path(core.__file__).resolve().is_relative_to(package):
    raise RuntimeError(f"Unexpected extension: {core.__file__}")

libraries = set()
for line in Path("/proc/self/maps").read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and fields[-1].startswith("/"):
        libraries.add(Path(fields[-1]).resolve())

for name in ("libzmq", "libpinocchio_parsers", "libstdc++", "libgomp"):
    matches = [path for path in libraries if path.name.startswith(name + ".so")]
    if len(matches) != 1 or not matches[0].is_relative_to(prefix):
        raise RuntimeError(f"Expected one {name} from {prefix}, got {matches}")
    print(matches[0])
