"""Run each order in a fresh installed-wheel interpreter with python -I."""

import argparse
import importlib
import json
from pathlib import Path
import platform

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("first", choices=["zmq", "neuronbridge", "numpy", "matplotlib"])
first = parser.parse_args().first
importlib.import_module(first)
import neuronbridge as nb
import neuronbridge._core
import zmq

if not nb.backend_info()["cuda_enabled"]:
    raise RuntimeError("CUDA backend unavailable")

request = nb.InputConvFrameRequest(
    time_step=5, inputconv_index=2, source_camera_index=1, width=2, height=2,
    channels=1, preferred_pixel_format="uint8_gray", max_lag_steps=3,
)


def provide(req):
    return nb.InputConvFrame(
        time_step=req.time_step, source_camera_index=req.source_camera_index,
        width=2, height=2, channels=1, pixel_format=req.preferred_pixel_format,
        bytes=b"1234",
    )


with nb.InputConvFrameServer(provide) as server:
    with nb.InputConvFrameClient(port=server.port) as client:
        for _ in range(5):
            if client.request_frame(request).bytes != b"1234":
                raise RuntimeError("InputConv frame mismatch")

runtime = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/libstdc++" in line})
if len(runtime) != 1 or "site-packages" in runtime[0]:
    raise RuntimeError(f"Unexpected C++ runtimes: {runtime}")
print(json.dumps(dict(first=first, libc=platform.libc_ver(), runtime=runtime,
                      extension=neuronbridge._core.__file__, roundtrips=5)))
