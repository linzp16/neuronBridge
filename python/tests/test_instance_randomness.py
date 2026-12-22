import pytest

import neuronbridge as nb


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_simulation_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        nb.SimulationConfig(steps=8, timestep=1.0, seed=seed)


native = pytest.mark.skipif(
    not nb.backend_info()["native_extension_loaded"], reason="native extension is not built"
)


@native
@pytest.mark.parametrize("suffix", ["", "_GPU"])
def test_sampled_initial_states_survive_reset(suffix):
    net = nb.Network()
    net.add_layer(nb.NeuronLayer(
        "TimeDrivenLIF_Exponential_triple" + suffix, 8, monitored=True,
        parameters={"random_sigma": nb.float32_array5([1.0, 0.0, 0.0, 0.0, 0.0])},
    ))

    def create(seed):
        return nb.Simulation(net, nb.SimulationConfig(steps=8, timestep=1.0, seed=seed)).init()

    def state(sim):
        return [sim.neuron_state(i)["state_variables"][0] for i in range(8)]

    first = create(0)
    initial = state(first)
    assert len(set(initial)) > 1
    first.run(3)
    assert state(create(0xFFFFFFFF)) != initial
    assert state(create(0)) == initial
    first.reset()
    assert state(first) == initial


@native
@pytest.mark.parametrize("backend", ["PoissonRate", "PoissonRate_GPU", "dense"])
def test_poisson_interleaved_replay(backend):
    net = nb.Network()
    if backend == "dense":
        net.add_layer(nb.NeuronLayer.poisson_rate(16, dense_name="rng", rate_bias_hz=500.0))
    else:
        net.add_layer(nb.NeuronLayer(backend, 16, output=True,
                      parameters={"rate_bias_hz": nb.float32(500.0)}))

    def create(seed):
        return nb.Simulation(net, nb.SimulationConfig(steps=16, timestep=1.0, seed=seed)).init()

    def sample(sim):
        sim.run(1)
        if backend == "dense":
            return tuple(sim.dense_subnetwork_snapshot(0)["fired"])
        return sorted((s["time"], s["neuron_id"]) for s in sim.output_spikes())

    a, b, other = create(17), create(17), create(29)
    reference = []
    different = []
    for _ in range(16):
        reference.append(sample(a))
        different.append(sample(other))
        assert sample(b) == reference[-1]
    assert reference != different
    a.reset()
    assert [sample(a) for _ in range(16)] == reference


@native
def test_streaming_poisson_seed(tmp_path):
    path = tmp_path / "seed.nbnet"
    with nb.NbnetDescriptionBuilder(path) as builder:
        builder.add_layer(nb.NeuronLayer.poisson_rate(16, rate_bias_hz=500.0, output=True))
        builder.finalize()

    def run(seed):
        config = nb.SimulationConfig(steps=16, timestep=1.0, seed=seed)
        sim = nb.Simulation(path, config, build_options=nb.StreamingBuildOptions(memory_budget_mb=8))
        sim.init().run()
        return sorted((s["time"], s["neuron_id"]) for s in sim.output_spikes())

    assert run(0) == run(None)
    assert run(17) == run(17) != run(29)


@native
@pytest.mark.parametrize("graph", ["0", "1"])
def test_inputconv_streams_keep_separate_frame_history(monkeypatch, graph):
    monkeypatch.setenv("NEURONBRIDGE_CUDA_GRAPH", graph)

    def create(width):
        net = nb.Network()
        ids = list(range(width * 4 * 8))
        net.add_layer(nb.NeuronLayer.poisson_rate(len(ids), dense_name="vision"))
        net.add_input_conv(nb.InputConv.v1_bar(
            width=width, height=4, channels=1, speed=1.5, bar_width=1, motion_period_steps=16,
            output_target="dense_subnetwork", target_dense_subnetwork_name="vision",
            output_source_indices=ids, output_target_neuron_ids=ids, output_pending_channel=2,
        ))
        return nb.Simulation(net, nb.SimulationConfig(steps=12, timestep=1.0, seed=5)).init()

    def step(sim):
        sim.run(1)
        rates = sim.dense_subnetwork_snapshot(0)["model_debug_states"][0]["float_state_vectors"]["rate_hz"]
        return list(sim.input_conv_output(0)), list(rates)

    def standalone(width):
        sim = create(width)
        return [step(sim) for _ in range(12)]

    expected = standalone(4), standalone(8)
    a, b = create(4), create(8)
    for i in range(12):
        assert step(a) == expected[0][i]
        assert step(b) == expected[1][i]
