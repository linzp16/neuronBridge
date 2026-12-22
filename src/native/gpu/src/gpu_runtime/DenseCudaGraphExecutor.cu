#include "gpu_runtime/DenseCudaGraphExecutor.h"
#include "dense_subnetwork/DenseSubnetworkRuntimeGpu.h"
#include <cuda_runtime.h>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace npgr {
namespace {
__global__ void AdvanceDeviceTime(int* time) {
    if (*time < INT_MAX) ++*time;
}
}  // namespace

DenseCudaGraphExecutor::~DenseCudaGraphExecutor() { Reset(); }

void DenseCudaGraphExecutor::Reset() {
    Synchronize(nullptr);
    if (exec_) cudaGraphExecDestroy(exec_);
    if (time_) cudaFree(time_);
    if (stream_) cudaStreamDestroy(stream_);
    exec_ = nullptr;
    time_ = nullptr;
    stream_ = nullptr;
    expected_ = -1;
    disabled_ = failed_ = false;
    window_ = 1;
    pending_ = 0;
}

void DenseCudaGraphExecutor::BeginBatch() {
    const char* value = std::getenv("NEURONBRIDGE_CUDA_SYNC_WINDOW");
    char* end = nullptr;
    const long requested = value ? std::strtol(value, &end, 10) : 32;
    window_ = requested >= 1 && requested <= 256 && (!end || !*end)
        ? static_cast<unsigned short>(requested) : 1;
}

bool DenseCudaGraphExecutor::EndBatch(std::string* reason) {
    window_ = 1;
    return Synchronize(reason);
}

bool DenseCudaGraphExecutor::Synchronize(std::string* reason) {
    if (pending_) {
        const cudaError_t status = cudaStreamSynchronize(stream_);
        pending_ = 0;
        if (status != cudaSuccess) {
            failed_ = true;
            if (reason) *reason = std::string("dense graph completion: ") + cudaGetErrorString(status);
            return false;
        }
    }
    if (failed_ && reason) *reason = "dense graph execution failed; reset required";
    return !failed_;
}

bool DenseCudaGraphExecutor::Capture(DenseSubnetworkRuntimeGpu& runtime) {
    // Blocking stream preserves ordering with legacy default-stream input copies.
    if (cudaStreamCreate(&stream_) != cudaSuccess ||
        cudaMalloc(&time_, sizeof(int)) != cudaSuccess ||
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return false;
    }
    const auto direct = runtime.propagation_runtime_.launch_;
    runtime.propagation_runtime_.launch_ = {stream_, time_};
    const bool recorded = runtime.SubmitGpuStep(nullptr);
    runtime.propagation_runtime_.launch_ = direct;
    if (recorded) AdvanceDeviceTime<<<1, 1, 0, stream_>>>(time_);
    cudaGraph_t graph = nullptr;
    const auto end = cudaStreamEndCapture(stream_, &graph);
    const bool ok = recorded && end == cudaSuccess && graph &&
                    cudaGraphInstantiate(&exec_, graph, nullptr, nullptr, 0) == cudaSuccess;
    if (graph) cudaGraphDestroy(graph);
    return ok;
}

bool DenseCudaGraphExecutor::Run(DenseSubnetworkRuntimeGpu& runtime, int time,
                                 bool& used, std::string* reason) {
    used = false;
    if (disabled_) return true;
    if (failed_) {
        if (reason) *reason = "dense graph execution failed; reset required";
        return false;
    }
    if (!exec_) {
        const char* mode = std::getenv("NEURONBRIDGE_CUDA_GRAPH");
        if (mode && std::strcmp(mode, "0") == 0) {
            disabled_ = true;
            return true;
        }
        if (!Capture(runtime)) {
            Reset();
            cudaGetLastError();
            disabled_ = true;
            return true;
        }
    }
    // The event scheduler owns logical time. Rebase on gaps or non-unit strides.
    cudaError_t status = cudaSuccess;
    if (expected_ != time) {
        // Keep the host source alive and immutable through asynchronous replay.
        if (!Synchronize(reason)) return false;
        time_seed_ = time;
        status = cudaMemcpyAsync(time_, &time_seed_, sizeof(time_seed_), cudaMemcpyHostToDevice, stream_);
    }
    if (status == cudaSuccess) status = cudaGraphLaunch(exec_, stream_);
    if (status != cudaSuccess) {
        cudaStreamSynchronize(stream_);
        pending_ = 0;
        failed_ = true;
        if (reason) *reason = std::string("dense graph step: ") + cudaGetErrorString(status);
        return false;
    }
    expected_ = static_cast<long long>(time) + 1;
    used = true;
    return ++pending_ < window_ || Synchronize(reason);
}
}  // namespace npgr
