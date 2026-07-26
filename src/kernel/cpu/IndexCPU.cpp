// ztensor/kernel/IndexCPU.cpp
//
// CPU IndexGet/IndexSet. Each is a ParallelFor over the AdvancedIndexer's
// workloads: GET copies src[i_advanced] -> dst[i], SET copies src[i] ->
// dst[i_advanced]. The dtype dispatch matches Copy (single-dispatch on src
// dtype, then a typed element copy). The AdvancedIndexer's mode-conditional
// pointer arithmetic handles the gather/scatter offset, so the element
// kernel body is identical to a plain copy.

#include <cstdint>

#include "ztensor/zt/utility/Log.h"

#include "core/AdvancedIndexing.h"
#include "core/Dispatch.h"
#include "core/ParallelFor.h"
#include "kernel/Index.h"

namespace zt::kernel {
namespace {

template<typename scalar_t>
void index_get_typed(const core::AdvancedIndexer& ai) {
    core::ParallelFor(ai.GetDevice(), ai.NumWorkloads(), [&](int64_t i) {
        const scalar_t v =
            *reinterpret_cast<const scalar_t*>(ai.GetInputPtr(i));
        *reinterpret_cast<scalar_t*>(ai.GetOutputPtr(i)) = v;
    });
}

template<typename scalar_t>
void index_set_typed(const core::AdvancedIndexer& ai) {
    core::ParallelFor(ai.GetDevice(), ai.NumWorkloads(), [&](int64_t i) {
        const scalar_t v =
            *reinterpret_cast<const scalar_t*>(ai.GetInputPtr(i));
        *reinterpret_cast<scalar_t*>(ai.GetOutputPtr(i)) = v;
    });
}

}  // namespace

void IndexGetCPU(const Tensor& src,
                 const Tensor& dst,
                 const std::vector<Tensor>& index_tensors,
                 const std::vector<int64_t>& indexed_shape,
                 const std::vector<int64_t>& indexed_strides) {
    core::AdvancedIndexer ai(src,
                             dst,
                             index_tensors,
                             indexed_shape,
                             indexed_strides,
                             core::AdvancedIndexer::Mode::GET);
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(
        src.scalar_type(), [&] { index_get_typed<scalar_t>(ai); });
}

void IndexSetCPU(const Tensor& src,
                 const Tensor& dst,
                 const std::vector<Tensor>& index_tensors,
                 const std::vector<int64_t>& indexed_shape,
                 const std::vector<int64_t>& indexed_strides) {
    core::AdvancedIndexer ai(src,
                             dst,
                             index_tensors,
                             indexed_shape,
                             indexed_strides,
                             core::AdvancedIndexer::Mode::SET);
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(
        src.scalar_type(), [&] { index_set_typed<scalar_t>(ai); });
}

}  // namespace zt::kernel
