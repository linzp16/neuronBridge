"""Compare equal-work serial and threaded runs of two independent simulations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import median
import threading
import time

import neuronbridge as nb


def create(kind, queues, count, steps, seed):
    network = nb.Network()
    if kind == "dense":
        layer = nb.NeuronLayer.poisson_rate(count, rate_bias_hz=75, dense_name="bench")
    else:
        model = "PoissonRate_GPU" if kind == "gpu" else "PoissonRate"
        layer = nb.NeuronLayer(model, count, output=True,
                               parameters={"rate_bias_hz": nb.float32(75)})
    network.add_layer(layer)
    return nb.Simulation(network, nb.SimulationConfig(
        steps=steps, timestep=1.0, queues=queues, seed=seed)).init()


def snapshot(sim, kind):
    if kind == "dense":
        state = sim.dense_subnetwork_snapshot(0)
        return state["time_step"], tuple(state["fired"]), tuple(state["membrane_v"])
    return sorted((s["time"], s["neuron_id"]) for s in sim.output_spikes())


def measure(pool, kind, queues, count, steps, repeats):
    sims = [create(kind, q, count, steps, seed) for q, seed in zip(queues, (17, 29))]
    baseline = None
    serial, parallel, overlap, cpu_usage = [], [], [], []

    def run(sim, gate):
        if gate:
            gate.wait(timeout=15)
        start = time.perf_counter()
        sim.run(steps)
        return start, time.perf_counter()

    # Each measurement covers only run(), not pool setup, reset or readback.
    for trial in range(repeats + 1):
        for threaded in ((False, True) if trial % 2 == 0 else (True, False)):
            for sim in sims:
                sim.reset()
            cpu_start = time.process_time()
            if threaded:
                gate = threading.Barrier(2)
                jobs = [pool.submit(run, sim, gate) for sim in sims]
                spans = [job.result(timeout=45) for job in jobs]
            else:
                spans = [pool.submit(run, sim, None).result(timeout=45) for sim in sims]
            cpu_seconds = time.process_time() - cpu_start
            starts, ends = zip(*spans)
            elapsed = max(ends) - min(starts)
            result = [snapshot(sim, kind) for sim in sims]
            if baseline is None:
                baseline = result
                if baseline[0] == baseline[1]:
                    raise AssertionError("Expected distinguishable seeded outputs")
            if result != baseline:
                raise AssertionError(f"Simulation mismatch: {kind=} {queues=} {trial=} {threaded=}")
            if trial:
                (parallel if threaded else serial).append(elapsed)
                if threaded:
                    cpu_usage.append(cpu_seconds / elapsed)
                    overlap.append(max(0, min(ends) - max(starts)) / elapsed)
    return dict(backend=kind, queues=queues, serial_s=serial, concurrent_s=parallel,
                serial_steps_s=2 * steps / median(serial), concurrent_steps_s=2 * steps / median(parallel),
                speedup=median(serial) / median(parallel), host_overlap=median(overlap),
                concurrent_cpu_equivalents=median(cpu_usage))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.count, args.repeats) < 1:
        parser.error("steps, count and repeats must be positive")
    if not nb.backend_info()["native_extension_loaded"]:
        raise RuntimeError("Native extension required")
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for kind, queues in (("cpu", (1, 1)), ("cpu", (2, 2)), ("cpu", (1, 2)),
                             ("gpu", (1, 1)), ("gpu", (1, 2)), ("dense", (1, 1))):
            row = measure(pool, kind, queues, args.count, args.steps, args.repeats)
            rows.append(row)
            print(kind, queues, *(round(row[k], 3) for k in (
                "serial_steps_s", "concurrent_steps_s", "speedup", "host_overlap",
                "concurrent_cpu_equivalents")), flush=True)
    args.output.write_text(json.dumps(dict(
        package=nb.__file__, graph=os.getenv("NEURONBRIDGE_CUDA_GRAPH", "auto"),
        count=args.count, steps=args.steps, repeats=args.repeats, cases=rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
