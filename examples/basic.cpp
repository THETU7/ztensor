// examples/basic.cpp
//
// Phase-1 smoke example: exercises the logger and the core type headers.
// The Tensor class lands in phase 2.

#include <vector>

#include "ztensor/zt/ArrayRef.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/SmallVector.h"
#include "ztensor/zt/TensorOptions.h"
#include "ztensor/zt/utility/Log.h"

int main() {
    zt::Logger::Init();
    ZT_LOG_INFO("ztensor example starting");

    // ScalarType.
    ZT_LOG_INFO("default dtype = {} ({} bytes)",
                zt::toString(zt::ScalarType::Float),
                zt::elementSize(zt::ScalarType::Float));

    // Device parsing.
    const zt::Device cpu{"cpu"};
    const zt::Device cuda0{"cuda:0"};
    ZT_LOG_INFO("devices: {} | {}", cpu.string(), cuda0.string());

    // TensorOptions builder.
    const zt::TensorOptions opts =
        zt::TensorOptions().dtype(zt::kFloat).device("cuda:0");
    ZT_LOG_INFO("options: dtype={} device={}",
                zt::toString(opts.dtype()),
                opts.device().string());

    // SmallVector + IntArrayRef (the shape/strides representation).
    zt::SmallVector<int64_t, 4> shape{2, 3, 4};
    ZT_CHECK(shape.size() == 3, "shape rank mismatch");

    const std::vector<int64_t> vec{1, 2, 3};
    const zt::IntArrayRef ref(vec);
    ZT_LOG_INFO("shape via ArrayRef: [{},{},{}]", ref[0], ref[1], ref[2]);

    // Logger level can be lowered at runtime.
    zt::Logger::SetLevel(spdlog::level::off);
    ZT_LOG_WARNING("this should NOT appear (level=off)");
    zt::Logger::SetLevel(spdlog::level::info);
    ZT_LOG_WARNING("this SHOULD appear");

    ZT_LOG_INFO("phase-1 example OK");
    return 0;
}
