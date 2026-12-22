#include "dense_subnetwork/DenseSubnetworkEvent.h"
#include "dense_subnetwork/DenseSubnetworkRuntimeGpu.h"
#include "dense_subnetwork/model/DenseNeuronModelFactory.h"
#include "simulation_dense/DenseBuildShared.h"
#include "simulation_dense/DenseInterfaceSpikeNeuronModel.h"
#include "simulation_dense/DenseSubnetworkModel.h"
#include "source_file_realtime_v1_async/EventQueue/inc/EventQueue.h"
#include <cuda_runtime_api.h>

#include <cstdint>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void CUDART_CB DelayStream(void*) {
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
}

// Diagnostic only: the same marker should wait on a blocking stream in
// legacy default-stream mode. Driver scheduling varies, so do not gate on ms.
bool ProbeDefaultStream(unsigned flags) {
    cudaStream_t busy{};
    cudaEvent_t marker{};
    if (cudaStreamCreateWithFlags(&busy, flags) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&marker, cudaEventDisableTiming) != cudaSuccess) {
        cudaStreamDestroy(busy);
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    const bool ok = cudaLaunchHostFunc(busy, DelayStream, nullptr) == cudaSuccess &&
                    cudaEventRecord(marker, nullptr) == cudaSuccess &&
                    cudaEventSynchronize(marker) == cudaSuccess;
    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "stream_flags=" << flags << " default_marker_ms="
              << std::chrono::duration<double, std::milli>(elapsed).count() << '\n';
    cudaEventDestroy(marker);
    const bool drained = cudaStreamSynchronize(busy) == cudaSuccess;
    cudaStreamDestroy(busy);
    return ok && drained;
}

npgr::sim_support::DenseSubnetworkBuildSpec BuildDescription() {
    npgr::sim_support::DenseSubnetworkBuildSpec description;
    description.name = "stage3_dense_cuda_smoke";
    description.layout.stats.neuron_count = 3;
    description.layout.stats.delay_slot_count = 2;
    description.layout.stats.model_count = 1;
    description.layout.stats.synapse_count = 2;

    description.layout.synapses.post_neuron = {1, 2};
    description.layout.synapses.post_model = {0, 0};
    description.layout.synapses.weight = {12.0f, 8.0f};
    description.layout.synapses.type = {0, 0};
    description.layout.synapses.effect_channel = {
        static_cast<std::uint8_t>(npgr::PendingChannel::ExcitatoryConductance),
        static_cast<std::uint8_t>(npgr::PendingChannel::ExcitatoryConductance)};
    description.layout.synapses.effect_scale = {1.0f, 1.0f};
    description.layout.synapses.plastic_rule_id = {-1, -1};
    description.layout.synapses.plastic_model_id = {-1, -1};
    description.layout.synapses.plastic_flags = {0, 0};
    description.layout.synapses.plastic_state_index = {-1, -1};
    description.layout.synapses.trigger_rule_id = {-1, -1};
    description.layout.synapses.trigger_model_id = {-1, -1};
    description.layout.synapses.trigger_flags = {0, 0};

    description.layout.pre_delay_slices.neuron_count = 3;
    description.layout.pre_delay_slices.delay_slot_count = 2;
    description.layout.pre_delay_slices.start.assign(6, 0);
    description.layout.pre_delay_slices.count.assign(6, 0);
    description.layout.pre_delay_slices.synapse_ids = {0, 1};
    description.layout.pre_delay_slices.start[0] = 0;
    description.layout.pre_delay_slices.count[0] = 1;
    description.layout.pre_delay_slices.start[3] = 1;
    description.layout.pre_delay_slices.count[3] = 1;

    description.internal_model_ids = {0};
    npgr::DenseNeuronModelSpec model;
    model.factory_model_id =
        npgr::DenseNeuronModelFactory::kLifExponentialDoubleModelId;
    model.legacy_model_name = "TimeDrivenLIF_Exponential_double";
    model.model_id = 0;
    model.range = npgr::DenseNeuronRange{0, 3};
    model.per_neuron_params["V_th"] = std::vector<float>(3, -64.8f);
    description.neuron_models.push_back(model);
    description.neuron_model_id_by_neuron = {0, 0, 0};

    description.input_source_main_ids = {-1};
    description.input_interface_main_ids = {-1};
    description.input_target_local_ids = {0};
    description.input_uses_current = {0};
    description.input_pending_channels = {
        static_cast<std::uint8_t>(npgr::PendingChannel::ExcitatoryConductance)};
    description.input_scales = {1.0f};
    description.input_representative_source_main_ids = {-1};
    description.output_source_local_ids = {1};
    description.output_target_main_ids = {101};
    description.output_delays = {0};
    description.output_weights = {1.0f};
    description.output_types = {0};
    description.output_neuron_mask = {0, 1, 0};
    return description;
}

bool CheckMixedFlush(const float* device_value, std::string* reason) {
    auto spec = BuildDescription();
    auto& neuron = spec.neuron_models.front();
    neuron.factory_model_id = npgr::DenseNeuronModelFactory::kPoissonRateModelId;
    neuron.legacy_model_name = "PoissonRate";
    neuron.per_neuron_params.clear();
    npgr::RuntimeConfig config;
    config.steps_to_keep = 4;
    npgr::DenseSubnetworkModel model;
    EventQueue queue(1);
    npgr::DeviceToDeviceInterfaceCopySpec route;
    route.source_index = 0;
    route.target_neuron = 0;
    if (!model.InitializeBlackBox(nullptr, spec, {}, config, 0, 1, reason) ||
        !model.BindInterfaceDeviceSource(device_value, 1, {route}, reason) ||
        !model.interface_spike_model()->AccumulateInterfaceSpikeDelta(0, 5.0f, false, 0, reason)) {
        return false;
    }
    // Legacy callbacks may flush more than once before the dense event runs.
    for (int step = 1; step <= 2; ++step) {
        model.interface_spike_model()->UpdateState(0, step, nullptr);
        if (!model.FlushInterfaceStateBuffers(step, reason) ||
            !model.AdvanceStep(step, &queue, reason)) return false;
        const auto snapshot = model.BuildDebugSnapshot(reason);
        const float expected = step == 1 ? 7.0f : 2.0f;
        if (snapshot.membrane_v.empty() || snapshot.membrane_v[0] != expected) {
            *reason = "mixed input step " + std::to_string(step) + " expected " +
                      std::to_string(expected) + " got " +
                      (snapshot.membrane_v.empty() ? "empty" : std::to_string(snapshot.membrane_v[0]));
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!ProbeDefaultStream(cudaStreamDefault) || !ProbeDefaultStream(cudaStreamNonBlocking))
        return EXIT_FAILURE;
    std::string reason;
    auto description = BuildDescription();
    if (!description.IsValid(&reason)) {
        std::cerr << "result=FAIL reason=" << reason << '\n';
        return EXIT_FAILURE;
    }

    npgr::RuntimeConfig config;
    config.steps_to_keep = 4;
    npgr::DenseSubnetworkRuntimeGpu runtime;
    if (!runtime.Initialize(description, config, &reason)) {
        std::cerr << "result=FAIL reason=" << reason << '\n';
        return EXIT_FAILURE;
    }
    if (!runtime.QueueInterfaceSpike({0, 0, 12.0f, false}, &reason)) {
        std::cerr << "result=FAIL reason=" << reason << '\n';
        return EXIT_FAILURE;
    }

    int output_spikes = 0;
    for (int step = 0; step < 2; ++step) {
        npgr::DenseSubnetworkEventResult result;
        npgr::DenseSubnetworkEvent event(step);
        if (!event.Execute(&runtime, &result, &reason)) {
            std::cerr << "result=FAIL step=" << step << " reason=" << reason << '\n';
            return EXIT_FAILURE;
        }
        output_spikes += static_cast<int>(result.output_spikes.size());
    }

    const auto* history0 = runtime.firing_table().HistoryAtTime(0);
    const auto* history1 = runtime.firing_table().HistoryAtTime(1);
    if (history0 == nullptr || !history0->firing_ids.empty()) {
        std::cerr << "result=FAIL reason=t0 must preserve the interface-neuron delay\n";
        return EXIT_FAILURE;
    }
    if (history1 == nullptr || history1->firing_ids != std::vector<int>{0}) {
        std::cerr << "result=FAIL reason=t1 firing baseline mismatch\n";
        return EXIT_FAILURE;
    }
    const float input = 2.0f;
    float* device_value = nullptr;
    if (cudaMalloc(&device_value, sizeof(input)) != cudaSuccess) return EXIT_FAILURE;
    const bool mixed_ok = cudaMemcpy(device_value, &input, sizeof(input), cudaMemcpyHostToDevice) == cudaSuccess &&
                          CheckMixedFlush(device_value, &reason);
    cudaFree(device_value);
    if (!mixed_ok) {
        std::cerr << "result=FAIL reason=" << reason << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "backend=DenseGpu steps=2 firing_events="
              << history1->firing_ids.size()
              << " output_spikes=" << output_spikes << "\nresult=PASS\n";
    return EXIT_SUCCESS;
}
