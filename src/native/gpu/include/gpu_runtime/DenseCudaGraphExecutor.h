#pragma once

#include <string>

struct CUstream_st;
struct CUgraphExec_st;

namespace npgr {

struct DenseStepLaunch {
    CUstream_st* stream = nullptr;
    const int* device_time = nullptr;
};

class DenseSubnetworkRuntimeGpu;

class DenseCudaGraphExecutor {
public:
    DenseCudaGraphExecutor() = default;
    ~DenseCudaGraphExecutor();
    DenseCudaGraphExecutor(const DenseCudaGraphExecutor&) = delete;
    DenseCudaGraphExecutor& operator=(const DenseCudaGraphExecutor&) = delete;

    void Reset();
    void BeginBatch();
    bool EndBatch(std::string* reason);
    bool Synchronize(std::string* reason);
    bool Run(DenseSubnetworkRuntimeGpu& runtime, int time, bool& used, std::string* reason);

private:
    bool Capture(DenseSubnetworkRuntimeGpu& runtime);
    CUstream_st* stream_ = nullptr;
    CUgraphExec_st* exec_ = nullptr;
    int* time_ = nullptr;
    long long expected_ = -1;
    bool disabled_ = false;
    bool failed_ = false;
    unsigned short window_ = 1;
    unsigned short pending_ = 0;
    int time_seed_ = 0;
};

}  // namespace npgr
