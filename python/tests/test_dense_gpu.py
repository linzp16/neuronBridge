from pathlib import Path
import subprocess
import sys

import pytest

import neuronbridge as nb


@pytest.mark.parametrize("window", [1, 4, 32, 256])
def test_dense_graph_replay_matches_legacy_after_reset(monkeypatch, window):
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    monkeypatch.setenv("NEURONBRIDGE_CUDA_SYNC_WINDOW", str(window))

    def trajectory(mode, parts):
        monkeypatch.setenv("NEURONBRIDGE_CUDA_GRAPH", mode)
        net = nb.Network()
        net.add_layer(nb.NeuronLayer.lif_double(
            3, dense_name="replay", dense_steps_to_keep=8,
            V_rest=nb.float32(-60), V_reset=nb.float32(-60), V_th=nb.float32(-50),
            random_sigma=nb.float32_array4([0.0] * 4),
        ))
        net.add_layer(nb.NeuronLayer.input_current(1))
        net.connect(nb.Connection(source=3, target=0, synapse_type=3, weight=1.0, delay=1))
        net.connect(nb.Connection(source=[0, 0], target=[1, 2],
                                  weight=[0.25, 0.5], delay=[1, 3]))
        sim = nb.Simulation(net, nb.SimulationConfig(steps=32, timestep=1.0))
        sim.init()
        results = []
        for _ in range(2):
            if results:
                sim.reset()
            sim.add_external_currents([0, 7, 19], [3] * 3, [1000.0, 0.0, 1000.0])
            for n in parts:
                sim.run(n)
                snap = sim.dense_subnetwork_snapshot(0)
            results.append([snap[k] for k in ("time_step", "fired", "membrane_v",
                                              "gexc", "ginh", "pending_channels")])
        assert results[0] == results[1]
        return results[0]

    expected = trajectory("0", [32])
    assert trajectory("1", [32]) == expected
    assert trajectory("1", [7, 1, 11, 13]) == expected
    assert trajectory("1", [1] * 32) == expected


@pytest.mark.parametrize("threads", [64, 128, 256])
@pytest.mark.parametrize("second", [
    "TimeDrivenLIF_Exponential_double",
    "TimeDrivenLIF_Voltage_jump",
    "TimeDrivenIzhikevic_Exponential_Decay",
])
def test_dense_update_specialization_preserves_span_fields(monkeypatch, threads, second):
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    def trajectory(enabled):
        monkeypatch.setenv("NEURONBRIDGE_UPDATE_SPECIALIZE", enabled)
        monkeypatch.setenv("NEURONBRIDGE_UPDATE_THREADS", str(threads))
        net = nb.Network()
        # Cross both a warp boundary and the largest tested block boundary.
        for model, size, threshold in [
            ("TimeDrivenLIF_Exponential_double", 127, -55),
            (second, 132, 30 if "Izhikevic" in second else -40),
        ]:
            net.add_layer(nb.NeuronLayer(model, size, parameters={
                "dense_subnetwork_name": "span_test",
                "dense_steps_to_keep": nb.int32(8),
                "V_th": nb.float32(threshold),
                "random_sigma": nb.float32_array4([0.0] * 4),
            }))
        net.add_layer(nb.NeuronLayer.input_current(1))
        net.connect(nb.Connection(source=259, target=list(range(259)),
                                  synapse_type=3, weight=1.0, delay=1))
        net.connect(nb.Connection(source=[0, 258], target=[258, 0], weight=0.25, delay=1))
        sim = nb.Simulation(net, nb.SimulationConfig(steps=64, timestep=1.0))
        sim.init()
        sim.add_external_currents([0], [259], [30.0])
        result = []
        for steps in (1, 7, 16, 40):
            sim.run(steps)
            d = sim.dense_subnetwork_snapshot(0)
            result.append([d[k] for k in ("fired", "membrane_v", "gexc", "ginh", "pending_channels")])
        return result

    assert trajectory("1") == trajectory("0")


@pytest.mark.parametrize("model", [
    "TimeDrivenLIF_Exponential_double",
    "TimeDrivenLIF_Voltage_jump",
    "TimeDrivenIzhikevic_Exponential_Decay",
])
@pytest.mark.parametrize("graph", ["0", "1"])
def test_dense_prebound_fields_survive_reset(monkeypatch, model, graph):
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    monkeypatch.setenv("NEURONBRIDGE_CUDA_GRAPH", graph)
    monkeypatch.setenv("NEURONBRIDGE_UPDATE_SPECIALIZE", "1")

    def trajectory(prebind):
        monkeypatch.setenv("NEURONBRIDGE_UPDATE_PREBIND", prebind)
        net = nb.Network()
        net.add_layer(nb.NeuronLayer(model, 33, parameters={
            "dense_subnetwork_name": "bound",
            "dense_steps_to_keep": nb.int32(8),
            "V_th": nb.float32(30 if "Izhikevic" in model else -50),
            "random_sigma": nb.float32_array4([0.0] * 4),
        }))
        net.add_layer(nb.NeuronLayer.input_current(1))
        net.connect(nb.Connection(source=33, target=list(range(33)),
                                  synapse_type=3, weight=1.0, delay=1))
        net.connect(nb.Connection(source=[0, 32], target=[32, 0], weight=0.25, delay=1))
        sim = nb.Simulation(net, nb.SimulationConfig(steps=64, timestep=1.0))
        sim.init()
        runs = []
        for current in (30.0, 20.0):
            if runs:
                sim.reset()
            sim.add_external_currents([0], [33], [current])
            for steps in (3, 13, 48):
                sim.run(steps)
                d = sim.dense_subnetwork_snapshot(0)
                runs.append([d[k] for k in ("membrane_v", "fired", "gexc", "ginh", "pending_channels")])
        return runs

    assert trajectory("1") == trajectory("0")


def test_dense_switches_from_full_scan_to_delayed_bitmap():
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    net = nb.Network()
    net.add_layer(nb.NeuronLayer.lif_double(
        8, dense_name="switch", dense_steps_to_keep=8,
        V_rest=nb.float32(-60.0), V_reset=nb.float32(-60.0),
        V_th=nb.float32(-50.0), tau=nb.float32(20.0), t_ref=nb.int32(10),
        random_sigma=nb.float32_array4([0.0] * 4),
    ))
    ids = list(range(8))
    net.add_layer(nb.NeuronLayer.input_current(1))
    net.connect(nb.Connection(source=8, target=ids, synapse_type=3, weight=1.0, delay=1))
    # Two arrivals per target at delay one, then just one at delay two.
    net.connect(nb.Connection(source=ids + ids + [0],
                              target=ids[1:] + [0] + ids[2:] + [0, 1] + [7],
                              weight=[0.25] * 16 + [0.5], delay=[1] * 16 + [2]))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=8, timestep=1.0))
    sim.init()
    sim.add_external_currents([0], [8], [1000.0])
    sim.run(1)
    assert all(sim.dense_subnetwork_snapshot(0)["fired"])
    sim.run(1)
    assert list(sim.dense_subnetwork_snapshot(0)["gexc"]) == pytest.approx([0.5] * 8)
    sim.run(1)
    g = sim.dense_subnetwork_snapshot(0)["gexc"]
    assert 0 < g[0] < 0.5
    assert list(g) == pytest.approx([g[0]] * 7 + [g[0] + 0.5])


def test_dense_delayed_fan_in_across_bitmap_words():
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    net = nb.Network()
    net.add_layer(nb.NeuronLayer.lif_double(
        65, dense_name="delayed", dense_steps_to_keep=8,
        V_rest=nb.float32(-60.0), V_reset=nb.float32(-60.0),
        V_th=nb.float32(-50.0), tau=nb.float32(20.0), t_ref=nb.int32(10),
        random_sigma=nb.float32_array4([0.0, 0.0, 0.0, 0.0]),
    ))
    net.add_layer(nb.NeuronLayer.input_current(1))
    net.connect(nb.Connection(source=65, target=[0, 1], synapse_type=3, weight=1.0, delay=1))
    net.connect(nb.Connection(source=[0, 1, 0, 1], target=[31, 31, 32, 64],
                              weight=[0.25, 0.5, 0.25, 0.5], delay=[1, 1, 2, 3]))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=8, timestep=1.0))
    sim.init()
    sim.add_external_currents([0], [65], [1000.0])
    sim.run(1)
    assert sum(sim.dense_subnetwork_snapshot(0)["fired"]) == 2
    for target, expected in [(31, 0.75), (32, 0.25), (64, 0.5)]:
        sim.run(1)
        gexc = sim.dense_subnetwork_snapshot(0)["gexc"]
        assert gexc[target] == pytest.approx(expected)
        assert not any(gexc[target + 1:])
    sim.run(1)
    assert 0 < sim.dense_subnetwork_snapshot(0)["gexc"][64] < 0.5


@pytest.mark.parametrize("threads", [64, 128, 256])
@pytest.mark.parametrize("count", [65, 255, 256, 257, 4097])
def test_dense_history_propagates_entire_synchronous_burst(monkeypatch, threads, count):
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    # Exercise the warp grid stride, the shared path boundary and a partial final chunk.
    monkeypatch.setenv("NEURONBRIDGE_MARK_THREADS", str(threads))
    ids = list(range(count))
    net = nb.Network()
    net.add_layer(nb.NeuronLayer.lif_double(
        count, dense_name="burst", dense_steps_to_keep=8,
        random_sigma=nb.float32_array4([0.0, 0.0, 0.0, 0.0]),
        V_rest=nb.float32(-60.0), V_th=nb.float32(-50.0),
        V_reset=nb.float32(-60.0), tau=nb.float32(20.0), t_ref=nb.int32(5),
    ))
    net.add_layer(nb.NeuronLayer.input_current(1))
    net.connect(nb.Connection(source=count, target=ids, weight=1.0, synapse_type=3, delay=1))
    net.connect(nb.Connection(source=ids, target=ids[1:] + [0], weight=1.0, delay=1))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=8, timestep=1.0))
    sim.init()
    sim.add_external_currents([0], [count], [1000.0])
    for _ in range(5):
        sim.run(1)
        if all(sim.dense_subnetwork_snapshot(0)["fired"]):
            break
    else:
        pytest.fail("synchronous burst did not occur")
    sim.run(1)
    gexc = sim.dense_subnetwork_snapshot(0)["gexc"]
    assert len(gexc) == count
    assert list(gexc) == pytest.approx([1.0] * count)


def test_dense_drain_packed_rows_preserve_boundaries():
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    # End on bit 31, span complete words, and share words with empty neighbours.
    counts = [1, 31, 0, 32, 33, 0, 65, 2]
    count = max(counts)
    net = nb.Network()
    net.add_layer(nb.NeuronLayer.lif_double(
        count, dense_name="packed", dense_steps_to_keep=8,
        random_sigma=nb.float32_array4([0.0, 0.0, 0.0, 0.0]),
        V_rest=nb.float32(-60.0), V_th=nb.float32(-50.0),
        V_reset=nb.float32(-60.0), tau=nb.float32(20.0), t_ref=nb.int32(5),
    ))
    net.add_layer(nb.NeuronLayer.input_current(1))
    net.connect(nb.Connection(source=count, target=list(range(count)), weight=1.0, synapse_type=3, delay=1))
    for post, degree in enumerate(counts):
        if degree:
            net.connect(nb.Connection(source=list(range(degree)), target=post,
                                      weight=0.25, delay=1))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=8, timestep=1.0))
    sim.init()
    sim.add_external_currents([0], [count], [1000.0])
    for _ in range(5):
        sim.run(1)
        if all(sim.dense_subnetwork_snapshot(0)["fired"]):
            break
    else:
        pytest.fail("synchronous burst did not occur")
    sim.run(1)
    expected = [0.25 * n for n in counts] + [0.0] * (count - len(counts))
    assert list(sim.dense_subnetwork_snapshot(0)["gexc"]) == pytest.approx(expected)


def test_dense_firing_export_uses_step_flag_and_resets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "python"))
    from _dense_baseline_builders import build_dense_mixed_current_network

    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    sim = nb.Simulation(build_dense_mixed_current_network(), nb.SimulationConfig(steps=8, timestep=1.0))
    sim.enable_debug_monitor(nb.DebugMonitorConfig(
        output_dir=tmp_path, sample_interval_steps=1, flush_interval_steps=1,
        record_spikes=True, record_state=False, all_neurons=True,
    ))
    sim.init()
    sim.set_dense_subnetwork_full_firing_export_enabled(0, True)
    sim.add_external_spikes([0, 1], [0, 0])
    sim.add_external_currents([0], [1], [22.0])
    # The boundary spike is committed after the delivery step has completed.
    sim.run(1)
    assert not any(sim.dense_subnetwork_snapshot(0)["fired"])
    sim.run(1)
    sim.set_dense_subnetwork_full_firing_export_enabled(0, False)
    for _ in range(2):
        assert sorted(sim.dense_subnetwork_snapshot(0)["full_firing_ids"]) == [0, 1, 2, 3]
    sim.flush()
    assert "mixed_current_dense_demo" in (tmp_path / "spikes.csv").read_text()
    sim.run(1)
    sim.set_dense_subnetwork_full_firing_export_enabled(0, True)
    state = sim.dense_subnetwork_snapshot(0)
    assert any(state["fired"])
    assert state["full_firing_ids"] == []
    sim.reset_dense_subnetwork(0)
    assert sim.dense_subnetwork_snapshot(0)["full_firing_ids"] == []


@pytest.mark.parametrize("overwrite,queues", [(False, 1), (True, 1), (False, 2)])
def test_dense_inputconv_with_external_spikes_and_local_reset(overwrite, queues):
    targets = list(range(1, 33))
    net = nb.Network()
    net.add_layer(nb.NeuronLayer.input_spike(1))
    net.add_layer(nb.NeuronLayer.poisson_rate(
        32, dense_name="mixed", rate_bias_hz=1.0, rate_gain_hz_per_current=1.0,
        dense_steps_to_keep=8,
    ))
    net.connect(nb.Connection(source=0, target=targets, weight=5.0, max_weight=8.0, delay=1))
    net.add_input_conv(nb.InputConv.v1_bar(
        width=2, height=2, channels=1, speed=1.5, bar_width=1, motion_period_steps=16,
        output_target="dense_subnetwork", target_dense_subnetwork_name="mixed",
        output_source_indices=list(range(32)), output_target_neuron_ids=targets,
        output_pending_channel=2, output_overwrite=overwrite,
    ))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=16, timestep=1.0, queues=queues))
    sim.init()
    spikes = [0, 3, 4, 10]
    sim.add_external_spikes(spikes, [0] * len(spikes))
    samples = []
    for step in range(16):
        if step == 8:
            sim.reset_dense_subnetwork(0)
        sim.run(1)
        snapshot = sim.dense_subnetwork_snapshot(0)
        ids = snapshot["local_to_original_neuron_ids"]
        rates = snapshot["model_debug_states"][0]["float_state_vectors"]["rate_hz"]
        current = sim.input_conv_output(0)
        samples.append(([rates[ids.index(i)] for i in targets], list(current)))

    for step, (actual, current) in enumerate(samples):
        assert max(current) > 0
        delta = 5.0 if step - 1 in spikes else 0.0
        expected = [1.0 + value + delta for value in current]
        assert actual == pytest.approx(expected, rel=0, abs=1e-6), f"step {step}"


@pytest.mark.parametrize("first,second", [(1, 2), (2, 1)])
def test_queue_count_survives_retained_exception(first, second):
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    # A retained traceback keeps the first simulation alive past the next init.
    # Isolate native heap failures so pytest can report the failing queue order.
    probe = """
import gc
import sys
import traceback
sys.path.insert(0, sys.argv[1])
import neuronbridge as nb
assert nb.backend_info()["native_extension_loaded"]

def create(queues):
    net = nb.Network()
    net.add_layer(nb.NeuronLayer.input_spike(1))
    net.add_layer(nb.NeuronLayer.lif_double(4))
    net.connect(nb.Connection(source=0, target=[1, 2, 3, 4], weight=1.0, delay=1))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=8, timestep=1.0, queues=queues))
    sim.init()
    sim.add_external_spikes([0], [0])
    sim.run(2)
    return sim

def fail():
    sim = create(int(sys.argv[2]))
    raise AssertionError("retain simulation")

try:
    fail()
except AssertionError as error:
    if str(error) != "retain simulation":
        raise
    retained = error.__traceback__
other = create(int(sys.argv[3]))
retained.tb_next.tb_frame.f_locals["sim"].run(2)
traceback.clear_frames(retained)
gc.collect()
other.run(2)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-X", "faulthandler", "-c", probe,
         str(Path(nb.__file__).resolve().parents[1]), str(first), str(second)],
        capture_output=True, text=True, errors="replace", timeout=90,
    )
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)


def test_dense_current_persists_but_spike_delta_is_consumed_once():
    if not nb.backend_info()["native_extension_loaded"]:
        pytest.skip("native extension is not built")

    net = nb.Network()
    net.add_layer(nb.NeuronLayer.input_current(1))
    net.add_layer(nb.NeuronLayer.input_spike(1))
    net.add_layer(nb.NeuronLayer.lif_double(
        2, dense_name="resident", dense_steps_to_keep=8,
        V_rest=nb.float32(-60.0), V_reset=nb.float32(-60.0),
        V_th=nb.float32(100.0), tau=nb.float32(20.0),
        random_sigma=nb.float32_array4([0.0, 0.0, 0.0, 0.0]),
    ))
    net.connect(nb.Connection(source=0, target=2, synapse_type=3, weight=1.0, delay=1))
    net.connect(nb.Connection(source=1, target=3, weight=1.0, delay=1))
    sim = nb.Simulation(net, nb.SimulationConfig(steps=14, timestep=1.0))
    sim.init()
    sim.add_external_currents([0, 6, 10], [0, 0, 0], [10.0, 0.0, 10.0])
    sim.add_external_spikes([2], [1])
    voltage, conductance = [], []
    for _ in range(14):
        sim.run(1)
        state = sim.dense_subnetwork_snapshot(0)
        voltage.append(state["membrane_v"][0])
        conductance.append(state["gexc"][1])

    assert voltage[5] > voltage[3] > voltage[1]
    assert voltage[9] < voltage[7]
    assert voltage[13] > voltage[11]
    assert conductance[3] > conductance[4] > conductance[5] > 0
