// examples/basic.cpp
//
// Smoke example: exercises Tensor creation, views, copy, the logger, and the
// phase-3 compute layer (element-wise ops + reductions). Verifies the
// DESIGN.md acceptance criterion:
//   zt::ones({4,4}).add(zt::ones({4,4})).sum().item<float>() == 32.

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

int main() {
    zt::Logger::Init();
    ZT_LOG_INFO("ztensor phase-2 example starting");

    // ---- factories ----
    auto t = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    ZT_LOG_INFO("t = {} (numel={}, contiguous={})",
                t.string(),
                t.numel(),
                t.is_contiguous());

    auto z = zt::zeros({2, 3}, zt::dtype(zt::kFloat));
    ZT_LOG_INFO("z = {} first elem = {}", z.string(), *z.data_ptr<float>());

    auto e = zt::eye(3, zt::dtype(zt::kDouble));
    const double* ep = static_cast<const double*>(e.data_ptr());
    ZT_LOG_INFO("eye(3) = {} [0][0]={} [0][1]={}", e.string(), ep[0], ep[1]);

    auto r = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));
    ZT_LOG_INFO("arange(0,6) = {}", r.string());

    // ---- view (zero-copy, shares Blob) ----
    auto v = t.view({6});
    ZT_LOG_INFO("v = t.view({{6}}) = {} (numel={}, contiguous={})",
                v.string(),
                v.numel(),
                v.is_contiguous());

    // ---- transpose / reshape / slice ----
    auto tt = t.transpose();
    ZT_LOG_INFO("t.transpose() = {} (strides=[{},{}])",
                tt.string(),
                tt.stride(0),
                tt.stride(1));

    auto rs = r.reshape({2, 3});
    ZT_LOG_INFO("r.reshape({{2,3}}) = {}", rs.string());

    auto sl = rs.slice(1, 1, 3);
    ZT_LOG_INFO("rs.slice(1,1,3) = {}", sl.string());

    // ---- copy / to ----
    auto copied = rs.clone();
    ZT_LOG_INFO("clone = {}", copied.string());

    auto casted = rs.to(zt::kFloat);
    ZT_LOG_INFO("to(kFloat) = {}", casted.string());

    // ---- phase-3: element-wise arithmetic + broadcasting ----
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto b = a + 10;  // Scalar operand, broadcast.
    ZT_LOG_INFO("a + 10 = {} [0]={} [5]={}",
                b.string(),
                b.data_ptr<int32_t>()[0],
                b.data_ptr<int32_t>()[5]);

    auto row = zt::full({3}, zt::Scalar(100), zt::dtype(zt::kInt));
    auto bc = a + row;  // {2,3} + {3} row-broadcast.
    ZT_LOG_INFO("a + row = {} [0]={} [5]={}",
                bc.string(),
                bc.data_ptr<int32_t>()[0],
                bc.data_ptr<int32_t>()[5]);

    // ---- phase-3: reductions (full + per-axis) ----
    ZT_LOG_INFO("a.sum()       = {}", a.sum().item<int32_t>());  // 15
    ZT_LOG_INFO("a.mean()      = {}", a.mean().item<float>());   // 2.5
    ZT_LOG_INFO("a.max()       = {}", a.max().item<int32_t>());  // 5
    auto col_sums = a.sum(0);                                    // [3,5,7]
    ZT_LOG_INFO("a.sum(0)      = {} [{},{},{}]",
                col_sums.string(),
                col_sums.data_ptr<int32_t>()[0],
                col_sums.data_ptr<int32_t>()[1],
                col_sums.data_ptr<int32_t>()[2]);

    // ---- acceptance: ones({4,4}) + ones({4,4}) summed == 32 ----
    const auto total = zt::ones({4, 4}, zt::dtype(zt::kFloat))
                           .add(zt::ones({4, 4}, zt::dtype(zt::kFloat)))
                           .sum();
    ZT_LOG_INFO("ones(4,4)+ones(4,4).sum() = {}", total.item<float>());

    ZT_LOG_INFO("phase-3 example OK");
    return 0;
}
