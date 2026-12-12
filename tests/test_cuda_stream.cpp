// tests/test_cuda_stream.cu
//
// Unit tests for the CUDA per-thread stream infrastructure (§8.5.E E-1).
// Compiled with NVCC (BUILD_CUDA_MODULE) so cudaStream_t is visible.
//
// Coverage:
//   CudaStream.DefaultIsNullptr  — GetCurrentStream() == nullptr (stream 0)
//   CudaStream.GuardSwitchesAndRestores — CUDAStreamGuard RAII
//   CudaStream.NestedGuard       — nested guards restore correctly

#ifdef BUILD_CUDA_MODULE

#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/cuda/Vendor.h"
#include "ztensor/zt/TensorFactories.h"

#include "core/cuda/CUDAEventPool.h"
#include "core/cuda/CudaMemoryPool.h"

#include <gtest/gtest.h>

// ===========================================================================
// CudaStream: default stream
// ===========================================================================
TEST(CudaStream, DefaultIsNullptr) {
    // The thread-local stream must default to nullptr (== legacy default
    // stream 0), so existing code sees zero behaviour change.
    EXPECT_EQ(zt::cuda::GetCurrentStream(), static_cast<cudaStream_t>(0));
    EXPECT_EQ(zt::cuda::GetDefaultStream(), static_cast<cudaStream_t>(0));
}

// ===========================================================================
// CudaStream: CUDAStreamGuard switches and restores
// ===========================================================================
TEST(CudaStream, GuardSwitchesAndRestores) {
    cudaStream_t original = zt::cuda::GetCurrentStream();
    ASSERT_EQ(original, static_cast<cudaStream_t>(0));

    cudaStream_t s1 = nullptr;
    ASSERT_EQ(cudaStreamCreate(&s1), cudaSuccess);
    ASSERT_NE(s1, static_cast<cudaStream_t>(0));

    {
        zt::cuda::CUDAStreamGuard guard(s1);
        EXPECT_EQ(zt::cuda::GetCurrentStream(), s1);
    }
    // After the guard goes out of scope the original stream is restored.
    EXPECT_EQ(zt::cuda::GetCurrentStream(), original);

    ASSERT_EQ(cudaStreamDestroy(s1), cudaSuccess);
}

// ===========================================================================
// CudaStream: nested guards
// ===========================================================================
TEST(CudaStream, NestedGuard) {
    cudaStream_t original = zt::cuda::GetCurrentStream();
    ASSERT_EQ(original, static_cast<cudaStream_t>(0));

    cudaStream_t s1 = nullptr, s2 = nullptr;
    ASSERT_EQ(cudaStreamCreate(&s1), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&s2), cudaSuccess);

    {
        zt::cuda::CUDAStreamGuard guard1(s1);
        EXPECT_EQ(zt::cuda::GetCurrentStream(), s1);

        {
            zt::cuda::CUDAStreamGuard guard2(s2);
            EXPECT_EQ(zt::cuda::GetCurrentStream(), s2);
        }
        // Inner guard destroyed — outer stream restored.
        EXPECT_EQ(zt::cuda::GetCurrentStream(), s1);
    }
    // Outer guard destroyed — original stream restored.
    EXPECT_EQ(zt::cuda::GetCurrentStream(), original);

    ASSERT_EQ(cudaStreamDestroy(s1), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(s2), cudaSuccess);
}

TEST(CudaStream, ScanAndReadScalarOnNonDefaultStream) {
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);

    {
        zt::cuda::CUDAStreamGuard guard(stream);
        constexpr int64_t count = 8193;
        constexpr int64_t value = int64_t{1} << 33;
        const auto options = zt::dtype(zt::kLong).device(zt::Device(zt::kCUDA));
        auto input = zt::full({count}, zt::Scalar(value), options);
        auto offsets = input.cumsum(0);
        EXPECT_EQ(offsets.narrow(0, 0, 1).item<int64_t>(), value);
        EXPECT_EQ(offsets.narrow(0, count - 2, 1).item<int64_t>(),
                  (count - 1) * value);
        EXPECT_EQ(offsets.narrow(0, count - 1, 1).item<int64_t>(),
                  count * value);
    }
    zt::CudaMemoryPool::instance().release_stream(stream);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// ===========================================================================
// CudaEventPool: high-frequency acquire/release reuses events (§8.5.E E-2)
// ===========================================================================
TEST(CudaEventPool, HighFrequencyAcquireRelease) {
    auto& pool = zt::cuda::CudaEventPool::instance();
    const uint64_t created_before = pool.stats().created.load();

    // Acquire and release enough events to fill the pool at least twice.
    constexpr int kRounds =
        static_cast<int>(zt::cuda::CudaEventPool::MAX_POOL_SIZE * 2 + 100);
    for (int i = 0; i < kRounds; ++i) {
        cudaEvent_t e = pool.acquire();
        ASSERT_NE(e, static_cast<cudaEvent_t>(nullptr));
        pool.release(e);
    }

    // After cycling through the pool, some events must have been reused.
    const uint64_t reused = pool.stats().reused.load();
    const uint64_t created = pool.stats().created.load();
    EXPECT_GT(reused, static_cast<uint64_t>(0))
        << "Expected at least one reused event after " << kRounds
        << " acquire/release cycles (created=" << created << ")";
    EXPECT_LT(created - created_before, static_cast<uint64_t>(kRounds))
        << "Created events should be fewer than total cycles thanks to reuse";
}

// ===========================================================================
// CudaEventPool: bridgeStreams does not throw (§8.5.E E-2)
// ===========================================================================
TEST(CudaEventPool, BridgeStreamsNoThrow) {
    // Case 1: same stream (from == to) — no-op.
    EXPECT_NO_THROW(zt::cuda::bridgeStreams(static_cast<cudaStream_t>(0),
                                            static_cast<cudaStream_t>(0)));

    // Case 2: nullptr from (legacy default stream) — still bridged.
    EXPECT_NO_THROW(zt::cuda::bridgeStreams(static_cast<cudaStream_t>(0),
                                            static_cast<cudaStream_t>(0)));

    // Case 3: genuine cross-stream bridge.
    cudaStream_t s1 = nullptr, s2 = nullptr;
    ASSERT_EQ(cudaStreamCreate(&s1), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&s2), cudaSuccess);
    ASSERT_NE(s1, s2);

    EXPECT_NO_THROW(zt::cuda::bridgeStreams(s1, s2));
    EXPECT_NO_THROW(zt::cuda::bridgeStreams(s2, s1));

    // Clean up.
    ASSERT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(s1), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(s2), cudaSuccess);
}

// ===========================================================================
// CudaEventPool: shutdown is idempotent (§8.5.E E-2)
// ===========================================================================
TEST(CudaEventPool, ShutdownIdempotent) {
    auto& pool = zt::cuda::CudaEventPool::instance();

    // Pre-populate the pool with a few events.
    cudaEvent_t events[4] = {};
    for (auto& e : events) {
        e = pool.acquire();
        ASSERT_NE(e, static_cast<cudaEvent_t>(nullptr));
    }
    for (auto& e : events) {
        pool.release(e);
    }
    EXPECT_GT(pool.pooled_count(), static_cast<size_t>(0));

    // First shutdown: drains the pool.
    pool.shutdown();
    EXPECT_EQ(pool.pooled_count(), static_cast<size_t>(0));

    // Second shutdown: no-op, must not crash.
    EXPECT_NO_THROW(pool.shutdown());
    EXPECT_EQ(pool.pooled_count(), static_cast<size_t>(0));
}

#endif  // BUILD_CUDA_MODULE
