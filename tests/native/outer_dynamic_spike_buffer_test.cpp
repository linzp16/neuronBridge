#include "source_file_realtime_v1_async/OuterDynamic/inc/OuterDynamicSpikeBuffer.h"

#include <stdexcept>

int main() {
    OuterDynamicSpikeBuffer buffer;
    buffer.RecordSpike(0, 7);
    buffer.RegisterWatchedNeurons({});
    buffer.RecordSpike(1, 7);
    if (buffer.CountSpikesInWindow(0, 2, {7}) != 0)
        throw std::runtime_error("empty watch set retained output spikes");

    buffer.RegisterWatchedNeurons({7});
    buffer.RegisterWatchedNeurons({8, 7});
    buffer.RecordSpike(2, 7);
    buffer.RecordSpike(2, 7);
    buffer.RecordSpike(2, 9);
    buffer.RecordSpike(3, 8);
    if (buffer.CountSpikesInWindow(2, 3, {7, 8, 9}) != 2)
        throw std::runtime_error("watch filtering or window boundary mismatch");
    buffer.DiscardOlderThan(3);
    if (buffer.CountSpikesInWindow(0, 4, {7, 8}) != 1)
        throw std::runtime_error("retention cutoff mismatch");
    buffer.Clear();
    if (buffer.CountSpikesInWindow(0, 4, {8}) != 0)
        throw std::runtime_error("clear failed");
}
