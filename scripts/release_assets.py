"""Verify dependency payloads and assemble exactly two same-version wheels."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(platform):
    directory = ROOT / "dependencies"
    bundles = json.loads((directory / "manifest.json").read_text())["bundles"]
    entry = max((b for b in bundles if b["platform_key"] == platform), key=lambda b: b["revision"])
    archive = directory / entry["archive"]
    if archive.stat().st_size != entry["archive_size_bytes"] or digest(archive) != entry["archive_sha256"]:
        raise ValueError(f"Bad archive or Git LFS pointer: {archive}")
    return archive


def collect(source, output, tag):
    version = (ROOT / "VERSION").read_text().strip()
    if tag != "v" + version:
        raise ValueError(f"Expected tag v{version}")
    wheels = []
    for platform in ("win_amd64", "manylinux_2_31_x86_64"):
        name = f"neuronbridge-{version}-cp312-cp312-{platform}.whl"
        matches = [p for p in source.rglob(name) if "raw" not in p.relative_to(source).parts]
        if len(matches) != 1:
            raise ValueError(f"Expected one repaired {name}, got {matches}")
        wheel = matches[0]
        info = f"neuronbridge-{version}.dist-info"
        with ZipFile(wheel) as z:
            if z.testzip() or f"Tag: cp312-cp312-{platform}" not in z.read(info + "/WHEEL").decode().splitlines():
                raise ValueError(f"Invalid wheel: {wheel}")
            if f"Version: {version}" not in z.read(info + "/METADATA").decode().splitlines():
                raise ValueError(f"Version mismatch: {wheel}")
        wheels.append(wheel)
    output.mkdir(parents=True, exist_ok=False)
    for wheel in wheels:
        shutil.copyfile(wheel, output / wheel.name)
    (output / "SHA256SUMS").write_text("".join(
        f"{digest(output / w.name)}  {w.name}\n" for w in wheels), encoding="ascii", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("verify").add_argument("platform")
    group = commands.add_parser("collect")
    group.add_argument("source", type=Path)
    group.add_argument("output", type=Path)
    group.add_argument("tag")
    args = cli.parse_args()
    if args.action == "verify":
        print(verify(args.platform))
    else:
        collect(args.source, args.output, args.tag)
