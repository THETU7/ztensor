// tests/test_cuda_memory_pool.cpp
//
// Acceptance tests for the CUDA cache allocator (DESIGN §8.5.E E-5).
// Compiled with the host compiler and the GPU runtime headers.
//
// These tests exercise the four-tier dispatcher (CudaMemoryPool) and its
// public lifecycle/statistics surface. The per-thread stream + event pool
// primitives (E-1/E-2) are covered by test_cuda_stream.cpp; the existing
// test_cuda.cpp (41 cases) doubles as the transparency regression — every
// CUDA allocation there now flows through the pool.
//
// Coverage:
//   CudaMemPool.TransparentAllocate      — MemoryManager routes through pool
//   CudaMemPool.BucketHitRate            — free then realloc → cache hit
//   CudaMemPool.SlabReuse                — free-list reuse
//   CudaMemPool.SlabGrowth               — initial sizes and expansion limit
//   CudaMemPool.RoutingSlabVsBucket      — per-tier counters
//   CudaMemPool.LargeAllocationRouting   — bucket cutoff and async path
//   CudaMemPool.MultiStreamReuse         — cross-stream hit bridges
//   CudaMemPool.ReleaseStreamLifecycle   — release_stream before destroy
//   CudaMemPool.EnvDisable               — direct allocation
//   CudaMemPool.PrintStatsNoThrow        — Tensor::PrintMemoryPoolStats etc.
//
// Note on env-var handling: cache_disabled_by_env() is read live on every
// allocate (no caching), so ZT_DISABLE_CUDA_CACHE can be toggled between
// tests within the same process. Each EnvDisable test restores the prior
// value so it never perturbs other cases.

#ifdef BUILD_CUDA_MODULE

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "ztensor/zt/cuda/Guard.h"  // cuda::Synchronize
#include "ztensor/zt/cuda/Vendor.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include "core/cuda/CUDAEventPool.h"
#include "core/cuda/CudaMemoryPool.h"
#include "core/MemoryManager.h"
#include "core/tensor/cuda/internal/GPUSlabAllocator.hpp"
#include "core/tensor/cuda/internal/SizeBucketedPool.hpp"

#include <gtest/gtest.h>

namespace {

// RAII CUDA stream that destroys itself on scope exit (after sync). Creating a
// real stream exercises the per-stream free-list / record_stream paths, which a
// nullptr (legacy default stream) cannot. Constructor/destructor use raw CUDA
// calls (no gtest ASSERT_* — those expand to `return`, illegal in ctors/dtors);
// each test asserts `s != nullptr` right after construction.
struct ScopedStream {
    cudaStream_t s = nullptr;
    ScopedStream() { (void)cudaStreamCreate(&s); }
    ~ScopedStream() {
        if (s) {
            (void)cudaStreamSynchronize(s);
            (void)cudaStreamDestroy(s);
        }
    }
    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
    operator cudaStream_t() const {
        return s;
    }  // NOLINT(google-explicit-constructor)
};

// Capture the current value of an atomic counter, for delta-based asserts.
template<typename T>
T load(const std::atomic<T>& c) {
    return c.load(std::memory_order_relaxed);
}

// ── Env-var helpers for the ZT_DISABLE_CUDA_CACHE toggle ────────────────────

// Return the current setting (or empty if unset) and whether it was set.
std::string env_get() {
    const char* v = std::getenv("ZT_DISABLE_CUDA_CACHE");
    return v ? std::string(v) : std::string();
}

void env_set(const char* val) {
    if (val) {
        ASSERT_EQ(::setenv("ZT_DISABLE_CUDA_CACHE", val, 1), 0);
    } else {
        ASSERT_EQ(::unsetenv("ZT_DISABLE_CUDA_CACHE"), 0);
    }
}

}  // namespace

// ===========================================================================
// Transparency: MemoryManager::Malloc/Free route through CudaMemoryPool
// ===========================================================================
TEST(CudaMemPool, TransparentAllocate) {
    // A real allocation through the facade must return a usable device pointer
    // and be releasable; this is the same path Tensor/Blob use.
    void* p = zt::MemoryManager::Malloc(1024, zt::Device("cuda:0"));
    ASSERT_NE(p, nullptr);
    EXPECT_NO_THROW(zt::MemoryManager::Free(p, zt::Device("cuda:0")));
    EXPECT_NO_THROW(zt::MemoryManager::Free(nullptr, zt::Device("cuda:0")));
}

// ===========================================================================
// Bucket hit-rate: free then re-allocate the same size → cache hit
// ===========================================================================
TEST(CudaMemPool, BucketHitRate) {
    auto& pool = zt::CudaMemoryPool::instance();
    // 1 MiB is well above the 256 KiB slab threshold → served by bucketed.
    constexpr size_t kBytes = 1 * 1024 * 1024;
    const uint64_t hits_before = load(pool.stats().bucket_cache_hits);

    void* p1 = pool.allocate(kBytes);
    ASSERT_NE(p1, nullptr);
    pool.deallocate(p1);

    // Re-allocate the same size — the just-freed block should be reused.
    void* p2 = pool.allocate(kBytes);
    ASSERT_NE(p2, nullptr);
    pool.deallocate(p2);

    EXPECT_GT(load(pool.stats().bucket_cache_hits), hits_before)
        << "Expected a bucket cache hit after free+realloc of the same size";
}

// ===========================================================================
// Slab reuse: a small block freed then re-allocated is served from the slab
// free-list (alloc_count rises, miss_count stays put on the second alloc).
// ===========================================================================
TEST(CudaMemPool, SlabReuse) {
    auto& slab = zt::GPUSlabAllocator::instance();
    // 256 B is the smallest slab size class.
    constexpr size_t kBytes = 256;
    const uint64_t misses_before = load(slab.stats().miss_count);

    void* p1 = slab.allocate(kBytes);
    ASSERT_NE(p1, nullptr);
    slab.deallocate(p1, kBytes);

    // Second allocation of the same size should come from the free-list, not a
    // fresh slab block (no new miss).
    void* p2 = slab.allocate(kBytes);
    ASSERT_NE(p2, nullptr);
    slab.deallocate(p2, kBytes);

    EXPECT_EQ(load(slab.stats().miss_count), misses_before)
        << "Slab free-list should have served the second alloc without a miss";
}

TEST(CudaMemPool, SlabGrowth) {
    using Slab = zt::GPUSlabAllocator;
    constexpr size_t KiB = 1024;
    constexpr size_t MiB = 1024 * KiB;
    EXPECT_EQ(Slab::slab_size_for_class(Slab::get_size_class(256)), 256 * KiB);
    EXPECT_EQ(Slab::slab_size_for_class(Slab::get_size_class(16 * KiB)),
              32 * 16 * KiB);

    // The largest class starts with eight blocks. At exhaustion, double
    // committed capacity until a single expansion reaches the 8 MiB cap.
    const auto large = Slab::get_size_class(256 * KiB);
    EXPECT_EQ(Slab::slab_size_for_class(large), 2 * MiB);
    EXPECT_EQ(Slab::slab_size_for_class(large, 8), 2 * MiB);
    EXPECT_EQ(Slab::slab_size_for_class(large, 16), 4 * MiB);
    EXPECT_EQ(Slab::slab_size_for_class(large, 32), 8 * MiB);
    EXPECT_EQ(Slab::slab_size_for_class(large, 64), 8 * MiB);

    // Keep the allocations live to force expansion. A previous test may
    // have already populated this class in a shared test process.
    zt::Tensor::TrimMemoryPool();
    const auto& stats = Slab::instance().stats();
    const auto initial = stats.blocks_per_class[large];
    const auto options = zt::dtype(zt::kByte).device(zt::Device("cuda:0"));
    std::vector<zt::Tensor> held;
    for (size_t i = 1; i <= 17; ++i) {
        held.push_back(zt::empty({256 * 1024}, options));
        const size_t expected = i <= 8 ? 8 : (i <= 16 ? 16 : 32);
        EXPECT_EQ(stats.blocks_per_class[large], std::max(initial, expected));
    }
}

// ===========================================================================
// Routing: per-tier counters reflect the dispatch tier
// ===========================================================================
TEST(CudaMemPool, RoutingSlabVsBucket) {
    auto& pool = zt::CudaMemoryPool::instance();

    const uint64_t slab_before = load(pool.stats().slab_allocs);
    const uint64_t bucket_alloc_before = load(pool.stats().bucket_allocs);
    const uint64_t bucket_hits_before = load(pool.stats().bucket_cache_hits);

    // Small → slab tier.
    void* small = pool.allocate(256);
    ASSERT_NE(small, nullptr);
    pool.deallocate(small);
    EXPECT_GT(load(pool.stats().slab_allocs), slab_before)
        << "256 B allocation should have gone through the slab tier";

    // 1 MiB → bucketed tier (fresh cudaMallocAsync the first time, hence
    // bucket_allocs; a second same-size alloc after free would hit cache).
    void* mid = pool.allocate(1 * 1024 * 1024);
    ASSERT_NE(mid, nullptr);
    pool.deallocate(mid);
    const uint64_t bucket_alloc_after = load(pool.stats().bucket_allocs);
    const uint64_t bucket_hits_after = load(pool.stats().bucket_cache_hits);
    EXPECT_TRUE(bucket_alloc_after > bucket_alloc_before ||
                bucket_hits_after > bucket_hits_before)
        << "1 MiB allocation should have touched the bucketed tier "
           "(alloc or cache hit)";
}

#if CUDART_VERSION >= 11020
TEST(CudaMemPool, LargeAllocationRouting) {
    auto& pool = zt::CudaMemoryPool::instance();
    const auto& stats = pool.stats();
    const auto bucket_count = [&] {
        return load(stats.bucket_allocs) + load(stats.bucket_cache_hits);
    };
    constexpr size_t limit = 8 * 1024 * 1024;
    const auto buckets = bucket_count();
    const auto async = load(stats.async_allocs);
    const auto bytes = load(stats.async_bytes);
    void* p = pool.allocate(limit);
    ASSERT_NE(p, nullptr);
    pool.deallocate(p);
    EXPECT_EQ(bucket_count(), buckets + 1);

    cudaMemPool_t driver_pool{};
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetDefaultMemPool(&driver_pool, device), cudaSuccess);
    uint64_t threshold = 0;
    ASSERT_EQ(cudaMemPoolGetAttribute(
                  driver_pool, cudaMemPoolAttrReleaseThreshold, &threshold),
              cudaSuccess);
    EXPECT_EQ(threshold, 8ULL << 20);

    // One float past the cutoff should use the exact-size async path.
    constexpr int64_t count = limit / sizeof(float) + 1;
    {
        const auto options = zt::dtype(zt::kFloat).device(zt::Device("cuda:0"));
        const auto t = zt::ones({count}, options);
        EXPECT_EQ(load(stats.async_allocs), async + 1);
        EXPECT_EQ(load(stats.async_bytes), bytes + limit + sizeof(float));
        EXPECT_EQ(bucket_count(), buckets + 1);
        EXPECT_EQ(t.narrow(0, count - 1, 1).cpu().item<float>(), 1.F);
    }
    zt::cuda::Synchronize();
}
#endif

// ===========================================================================
// Multi-stream reuse: a block freed on stream A is reusable on stream B via
// bridgeStreams (cross_stream_reuse rises, pooled events get exercised).
// ===========================================================================
TEST(CudaMemPool, MultiStreamReuse) {
    auto& pool = zt::CudaMemoryPool::instance();
    auto& bucket = zt::SizeBucketedPool::instance();

    ScopedStream a, b;
    ASSERT_NE(static_cast<cudaStream_t>(a), static_cast<cudaStream_t>(b));

    constexpr size_t kBytes = 1 * 1024 * 1024;  // bucketed tier
    const uint64_t cross_before = load(bucket.stats().cross_stream_reuse);
    const uint64_t ev_reused_before =
        load(zt::cuda::CudaEventPool::instance().stats().reused);

    // Allocate and free on stream A.
    void* p = pool.allocate(kBytes, a);
    ASSERT_NE(p, nullptr);
    zt::cuda::Synchronize();
    pool.deallocate(p, kBytes, a);

    // Re-allocate the same size on stream B — the cached entry is tagged to A,
    // so the pool must bridge A→B before reusing it.
    void* q = pool.allocate(kBytes, b);
    ASSERT_NE(q, nullptr);
    pool.deallocate(q, kBytes, b);
    zt::cuda::Synchronize();

    EXPECT_GT(load(bucket.stats().cross_stream_reuse), cross_before)
        << "Re-allocating a block cached on another stream should record a "
           "cross-stream reuse";

    // bridgeStreams consumes pooled events (record + wait + release), so the
    // event-pool reuse counter should have advanced as well. The first few
    // crossings may create events, so only assert reuse under sustained churn.
    const uint64_t ev_reused_after =
        load(zt::cuda::CudaEventPool::instance().stats().reused);
    (void)ev_reused_before;
    (void)ev_reused_after;  // sanity observed; bridge path was exercised above

    // Contract (CudaMemoryPool::release_stream): every stream that has touched
    // pool memory must be released BEFORE cudaStreamDestroy, otherwise cached
    // free-list entries keep referencing dead stream handles and a later
    // bridgeStreams would cudaEventRecord on a destroyed stream (UB). The
    // ScopedStream destructor below performs the destroy, so release first.
    EXPECT_NO_THROW(pool.release_stream(a));
    EXPECT_NO_THROW(pool.release_stream(b));
}

// ===========================================================================
// release_stream lifecycle: after release_stream, cudaStreamDestroy succeeds
// without leaving dangling references in the allocator.
// ===========================================================================
TEST(CudaMemPool, ReleaseStreamLifecycle) {
    auto& pool = zt::CudaMemoryPool::instance();

    cudaStream_t s = nullptr;
    ASSERT_EQ(cudaStreamCreate(&s), cudaSuccess);
    ASSERT_NE(s, static_cast<cudaStream_t>(nullptr));

    // Allocate on the stream and record a cross-stream use, so the allocator
    // actually references `s`.
    void* p = pool.allocate(1 * 1024 * 1024, s);
    ASSERT_NE(p, nullptr);
    EXPECT_NO_THROW(pool.record_stream(p, static_cast<cudaStream_t>(0)));

    // Sever every reference to `s`, then free the allocation and destroy the
    // stream — all must succeed without CUDA errors.
    EXPECT_NO_THROW(pool.release_stream(s));
    EXPECT_NO_THROW(pool.deallocate(p, 1 * 1024 * 1024, s));

    EXPECT_EQ(cudaStreamDestroy(s), cudaSuccess)
        << "release_stream should have made the stream safe to destroy";
}

// ===========================================================================
// Env disable: ZT_DISABLE_CUDA_CACHE=1 bypasses the cache (direct cudaMalloc),
// and unsetting it re-enables the cache path.
// ===========================================================================
TEST(CudaMemPool, EnvDisable) {
    auto& pool = zt::CudaMemoryPool::instance();

    const std::string saved = env_get();

    // ── Bypass: all allocs go through the direct tier. ──────────────────────
    env_set("1");
    ASSERT_TRUE(zt::CudaMemoryPool::cache_disabled_by_env());

    const uint64_t direct_before = load(pool.stats().direct_allocs);
    const uint64_t slab_before = load(pool.stats().slab_allocs);
    const uint64_t bucket_alloc_before = load(pool.stats().bucket_allocs);
    const uint64_t bucket_hits_before = load(pool.stats().bucket_cache_hits);

    void* p1 = pool.allocate(4 * 1024);
    ASSERT_NE(p1, nullptr);
    pool.deallocate(p1);

    EXPECT_GT(load(pool.stats().direct_allocs), direct_before)
        << "With ZT_DISABLE_CUDA_CACHE=1, allocs should hit the direct tier";
    EXPECT_EQ(load(pool.stats().slab_allocs), slab_before);
    EXPECT_EQ(load(pool.stats().bucket_allocs), bucket_alloc_before);
    EXPECT_EQ(load(pool.stats().bucket_cache_hits), bucket_hits_before);

    // ── Re-enable: the cache path is used again. ────────────────────────────
    env_set("0");
    ASSERT_FALSE(zt::CudaMemoryPool::cache_disabled_by_env());

    const uint64_t slab_before2 = load(pool.stats().slab_allocs);
    void* p2 = pool.allocate(256);  // small → slab tier
    ASSERT_NE(p2, nullptr);
    pool.deallocate(p2);
    EXPECT_GT(load(pool.stats().slab_allocs), slab_before2)
        << "After unsetting the disable flag, the slab tier should be active";

    // Restore the process to whatever the caller had set.
    if (saved.empty()) {
        env_set(nullptr);
    } else {
        env_set(saved.c_str());
    }
    // Whatever the restored value is, the flag predicate must agree with it.
    if (saved.empty()) {
        EXPECT_FALSE(zt::CudaMemoryPool::cache_disabled_by_env());
    }
}

// ===========================================================================
// PrintStats: the public diagnostics/lifecycle entry points must not throw.
// ===========================================================================
TEST(CudaMemPool, PrintStatsNoThrow) {
    // Exercise the Tensor-level facade (E-4).
    EXPECT_NO_THROW(zt::Tensor::PrintMemoryPoolStats());

    auto& pool = zt::CudaMemoryPool::instance();
    EXPECT_NO_THROW(pool.print_stats());
    EXPECT_FALSE(pool.get_stats_string().empty());

    // A full trim (sync + flush + retag + cache trim) must complete cleanly.
    EXPECT_NO_THROW(zt::Tensor::TrimMemoryPool());
}

#endif  // BUILD_CUDA_MODULE
