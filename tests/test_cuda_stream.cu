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

#include <cuda_runtime.h>

#include "core/CUDAStreamContext.h"
#include "core/CUDAUtils.h"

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

#endif  // BUILD_CUDA_MODULE
