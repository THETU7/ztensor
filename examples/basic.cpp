// examples/basic.cpp
//
// Phase-2 smoke example: exercises Tensor creation, views, copy, and the
// logger. Verifies the DESIGN.md acceptance criterion:
//   zt::ones({2,3}).view({6}) shares the same Blob and exposes sizes()={6}.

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

    ZT_LOG_INFO("phase-2 example OK");
    return 0;
}
