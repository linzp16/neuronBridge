/*
* 文件名：Openmp.h
* 用于定义Openmp相关的多线程相关宏
*/
#ifndef OPENMP_H_
#define OPENMP_H_


#include <omp.h>
#include <vector>
#include <optional>
#include <cstdint>

namespace npgr {
struct ExecutionEnvironment {
    int queues = 1;
    std::vector<int> devices;
    std::optional<std::uint32_t> seed;
    mutable std::uint32_t state_index = 0;
    std::uint32_t NextStateSeed() const;
    int PrimaryDevice() const { return devices.empty() ? -1 : devices.front(); }
    int DeviceForQueue(int queue) const;
};

ExecutionEnvironment DiscoverEnvironment(int requested);
const ExecutionEnvironment& ConstructionEnvironment();

// Legacy factories construct queue-sized objects without a Simulation parameter.
class ConstructionScope {
    const ExecutionEnvironment* previous_;
public:
    explicit ConstructionScope(const ExecutionEnvironment& environment);
    ~ConstructionScope();
    ConstructionScope(const ConstructionScope&) = delete;
    ConstructionScope& operator=(const ConstructionScope&) = delete;
};

class DeviceScope {
    int previous_ = -1;
public:
    explicit DeviceScope(int device, bool cleanup = false);
    ~DeviceScope();
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
};
}


void setNumberOfOpenMPQueues(int n);



#endif /*OPENMP_H_*/
