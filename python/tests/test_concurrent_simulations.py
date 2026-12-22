"""Bound native failures and OpenMP deadlocks to a child process."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import threading
import time


def probe(package_root):
    sys.path.insert(0, package_root)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from benchmark_simulation_concurrency import create, measure
    import neuronbridge as nb

    with ThreadPoolExecutor(max_workers=2) as pool:
        # Running is set before releasing the GIL and cleared on return.
        sims = [create("cpu", 1, 1024, 4096, seed) for seed in (17, 29)]
        gate = threading.Barrier(3)

        def advance(sim):
            gate.wait(timeout=10)
            sim.run()

        jobs = [pool.submit(advance, sim) for sim in sims]
        gate.wait(timeout=10)
        while not all(sim.running for sim in sims):
            if any(job.done() for job in jobs):
                raise AssertionError("No simultaneous native run calls observed")
            time.sleep(0.0001)
        for operation in (sims[0].reset, lambda: sims[0].run(1)):
            try:
                operation()
            except RuntimeError as exc:
                if "running" not in str(exc):
                    raise
            else:
                raise AssertionError("Same-instance reentry was allowed")
        for job in jobs:
            job.result()
        for sim in sims:
            assert not sim.running
            sim.reset()
        for backend, queues in (("cpu", (1, 2)), ("gpu", (1, 2)), ("dense", (1, 1))):
            measure(pool, backend, queues, 256, 128, 2)

        def vision(width):
            network = nb.Network()
            ids = list(range(width * 4 * 8))
            network.add_layer(nb.NeuronLayer.poisson_rate(len(ids), dense_name="vision"))
            network.add_input_conv(nb.InputConv.v1_bar(
                width=width, height=4, channels=1, speed=1.5, bar_width=1, motion_period_steps=16,
                output_target="dense_subnetwork", target_dense_subnetwork_name="vision",
                output_source_indices=ids, output_target_neuron_ids=ids, output_pending_channel=2,
            ))
            return nb.Simulation(network, nb.SimulationConfig(steps=12, timestep=1.0, seed=7)).init()

        def frames(sim, barrier=None):
            history = []
            for _ in range(12):
                if barrier:
                    barrier.wait(timeout=10)
                sim.run(1)
                snapshot = sim.dense_subnetwork_snapshot(0)
                rates = snapshot["model_debug_states"][0]["float_state_vectors"]["rate_hz"]
                history.append((list(sim.input_conv_output(0)), list(rates), list(snapshot["fired"])))
            return history

        reference = [frames(vision(width)) for width in (4, 8)]
        barrier = threading.Barrier(2)
        instances = [vision(width) for width in (4, 8)]
        jobs = [pool.submit(frames, sim, barrier) for sim in instances]
        assert [job.result() for job in jobs] == reference


def test_concurrent_simulations():
    import neuronbridge as nb
    import pytest

    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")
    result = subprocess.run(
        [sys.executable, "-I", "-X", "faulthandler", __file__, str(Path(nb.__file__).resolve().parents[1])],
        timeout=90, capture_output=True, text=True, errors="replace",
    )
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)


if __name__ == "__main__":
    probe(sys.argv[1])
