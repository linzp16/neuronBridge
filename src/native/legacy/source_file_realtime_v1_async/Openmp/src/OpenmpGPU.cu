#include "../source_file_realtime_v1_async/Openmp/inc/Openmp.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <random>

namespace npgr {
namespace {
thread_local ExecutionEnvironment standalone;
thread_local const ExecutionEnvironment* constructing = nullptr;
}

ExecutionEnvironment DiscoverEnvironment(int requested) {
    if (requested < 1) throw std::invalid_argument("Queue count must be positive");
    ExecutionEnvironment result;
    result.queues = std::min(requested, std::max(1, omp_get_num_procs()));
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return result;
    }
    for (int id = 0; id < count && static_cast<int>(result.devices.size()) < result.queues; ++id) {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, id) == cudaSuccess && properties.major >= 2)
            result.devices.push_back(id);
    }
    return result;
}

std::uint32_t ExecutionEnvironment::NextStateSeed() const {
    if (!seed) return std::random_device{}();
    std::seed_seq sequence{*seed, state_index++};
    std::uint32_t result;
    sequence.generate(&result, &result + 1);
    return result;
}

int ExecutionEnvironment::DeviceForQueue(int queue) const {
    if (queue < 0) throw std::invalid_argument("Negative GPU queue index");
    if (devices.empty()) throw std::runtime_error("No usable CUDA device for GPU model");
    return devices[static_cast<std::size_t>(queue) % devices.size()];
}

const ExecutionEnvironment& ConstructionEnvironment() {
    return constructing ? *constructing : standalone;
}

ConstructionScope::ConstructionScope(const ExecutionEnvironment& environment)
    : previous_(constructing) { constructing = &environment; }
ConstructionScope::~ConstructionScope() { constructing = previous_; }

DeviceScope::DeviceScope(int device, bool cleanup) {
    if (device < 0) return;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) {
        if (cleanup) return;
        throw std::runtime_error("Cannot query current CUDA device");
    }
    if (current != device) {
        if (cudaSetDevice(device) != cudaSuccess) {
            if (cleanup) return;
            throw std::runtime_error("Cannot select simulation CUDA device");
        }
        previous_ = current;
    }
}

DeviceScope::~DeviceScope() {
    if (previous_ >= 0) cudaSetDevice(previous_);
}
}

void setNumberOfOpenMPQueues(int n) {
    npgr::standalone = npgr::DiscoverEnvironment(n);
}
