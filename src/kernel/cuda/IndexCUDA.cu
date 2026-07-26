// ztensor/kernel/IndexCUDA.cu
//
// CUDA IndexGet/IndexSet. Structurally identical to IndexCPU: build an
// AdvancedIndexer, run a grid-stride ParallelFor with a typed element copy.
// The only CUDA-specific pieces are the __device__ lambda annotation and the
// CUDAScopedDevice guard. The AdvancedIndexer's mode-conditional pointer
// arithmetic (gather for GET, scatter for SET) is ZT_HOST_DEVICE, so the same
// indexer drives both backends.
//
// Non-atomic: duplicate indices in IndexSet give last-writer-wins (matches
// PyTorch index_put_). See DESIGN.md phase-5 notes.

#include "ztensor/zt/utility/Log.h"

#include "core/AdvancedIndexing.h"
#include "core/cuda/CUDAUtils.h"
#include "core/Dispatch.h"
#include "core/ParallelFor.h"
#include "kernel/Index.h"

namespace zt {
namespace kernel {
namespace {

template<typename scalar_t>
void index_get_typed(const core::AdvancedIndexer& ai) {
    core::ParallelFor(
        ai.GetDevice(), ai.NumWorkloads(), [=] __device__(int64_t i) {
            const scalar_t v =
                *reinterpret_cast<const scalar_t*>(ai.GetInputPtr(i));
            *reinterpret_cast<scalar_t*>(ai.GetOutputPtr(i)) = v;
        });
}

template<typename scalar_t>
void index_set_typed(const core::AdvancedIndexer& ai) {
    core::ParallelFor(
        ai.GetDevice(), ai.NumWorkloads(), [=] __device__(int64_t i) {
            const scalar_t v =
                *reinterpret_cast<const scalar_t*>(ai.GetInputPtr(i));
            *reinterpret_cast<scalar_t*>(ai.GetOutputPtr(i)) = v;
        });
}

}  // namespace

void IndexGetCUDA(const Tensor& src,
                  const Tensor& dst,
                  const std::vector<Tensor>& index_tensors,
                  const std::vector<int64_t>& indexed_shape,
                  const std::vector<int64_t>& indexed_strides) {
    CUDAScopedDevice scoped(dst.device());
    core::AdvancedIndexer ai(src,
                             dst,
                             index_tensors,
                             indexed_shape,
                             indexed_strides,
                             core::AdvancedIndexer::Mode::GET);
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(
        src.scalar_type(), [&] { index_get_typed<scalar_t>(ai); });
}

void IndexSetCUDA(const Tensor& src,
                  const Tensor& dst,
                  const std::vector<Tensor>& index_tensors,
                  const std::vector<int64_t>& indexed_shape,
                  const std::vector<int64_t>& indexed_strides) {
    CUDAScopedDevice scoped(dst.device());
    core::AdvancedIndexer ai(src,
                             dst,
                             index_tensors,
                             indexed_shape,
                             indexed_strides,
                             core::AdvancedIndexer::Mode::SET);
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(
        src.scalar_type(), [&] { index_set_typed<scalar_t>(ai); });
}

}  // namespace kernel
}  // namespace zt
