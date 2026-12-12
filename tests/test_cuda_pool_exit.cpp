#include "ztensor/zt/TensorFactories.h"

int main() {
    // Exercise ordinary process exit as a library consumer. The first GPU
    // allocation initializes the pool and logger, without test_main.cpp.
    const auto device = zt::Device(zt::kCUDA);
    const auto small = zt::ones({32}, zt::dtype(zt::kFloat).device(device));
    const auto large = zt::ones({100000}, zt::dtype(zt::kFloat).device(device));
    return small.cpu().data_ptr<float>()[0] == 1.0F &&
                   large.cpu().data_ptr<float>()[99999] == 1.0F
               ? 0
               : 1;
}
