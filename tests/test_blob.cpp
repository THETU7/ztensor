// tests/test_blob.cpp
//
// Direct unit tests for zt::Blob — the sole memory owner. Blob is otherwise
// exercised only transitively via Tensor; this file tests the three ownership
// modes distinguished by `deleter_` (AGENTS.md invariant #3):
//   1) internally-allocated  (deleter_ == nullptr, freed via MemoryManager)
//   2) external no-op        (deleter_ is a no-op lambda, NOT freed)
//   3) external with cleanup (deleter_ is a real function, invoked on dtor)
//
// Pattern borrowed from LichtFeld-Studio's counted-deleter tests: a capture-
// bearing deleter increments a counter we assert against, so we can prove the
// deleter fires exactly once on the last shared_ptr drop and zero times while
// a reference is alive.

#include <cstddef>
#include <memory>

#include "ztensor/zt/Blob.h"
#include "ztensor/zt/Device.h"

#include <gtest/gtest.h>

// ===========================================================================
// Internally-allocated Blob: byte_size ctor on CPU.
// ===========================================================================
TEST(BlobTest, InternalAllocCpu) {
    zt::Blob b(/*byte_size=*/128, zt::Device(zt::kCPU));
    EXPECT_NE(b.GetDataPtr(), nullptr);
    EXPECT_TRUE(b.GetDevice().is_cpu());
    // The allocation is writable.
    auto* p = static_cast<char*>(b.GetDataPtr());
    p[0] = 'z';
    p[127] = 'Z';
    EXPECT_EQ(p[0], 'z');
    EXPECT_EQ(p[127], 'Z');
}

// Zero-byte allocation must still hand back a (possibly null) pointer without
// crashing — many callers rely on a valid Blob even when numel == 0.
TEST(BlobTest, InternalAllocZeroBytes) {
    zt::Blob b(/*byte_size=*/0, zt::Device(zt::kCPU));
    EXPECT_NO_THROW(b.GetDataPtr());
    EXPECT_TRUE(b.GetDevice().is_cpu());
}

// ===========================================================================
// External memory with a COUNTING deleter: the deleter fires exactly once on
// the last shared_ptr drop, and zero times while a reference is alive.
// ===========================================================================
TEST(BlobTest, CountingDeleterFiresOnceOnLastDrop) {
    int deleter_calls = 0;
    int payload = 42;
    {
        // Blob takes the deleter by std::function; the capture references our
        // counter.
        auto deleter = [&deleter_calls](void* p) {
            ++deleter_calls;
            (void)p;  // the Blob owns the pointer; we don't free it here
        };
        auto shared_blob =
            std::make_shared<zt::Blob>(zt::Device(zt::kCPU),
                                       &payload,
                                       std::function<void(void*)>(deleter));
        EXPECT_EQ(shared_blob->GetDataPtr(), &payload);
        EXPECT_EQ(deleter_calls, 0);  // still alive
    }
    // The make_shared Blob went out of scope -> deleter invoked exactly once.
    EXPECT_EQ(deleter_calls, 1);
}

TEST(BlobTest, SharedBlobKeepsMemoryAliveAcrossHolders) {
    int deleter_calls = 0;
    int payload = 7;
    std::shared_ptr<zt::Blob> holder_b;
    {
        auto deleter = [&deleter_calls](void*) { ++deleter_calls; };
        auto a =
            std::make_shared<zt::Blob>(zt::Device(zt::kCPU),
                                       &payload,
                                       std::function<void(void*)>(deleter));
        holder_b = a;  // second holder
        EXPECT_EQ(deleter_calls, 0);
    }
    // `a` dropped, but `holder_b` still holds the Blob -> deleter NOT called.
    EXPECT_EQ(deleter_calls, 0);
    EXPECT_EQ(holder_b->GetDataPtr(), &payload);
    holder_b.reset();
    EXPECT_EQ(deleter_calls, 1);  // now the last holder is gone
}

// ===========================================================================
// External memory with a NULL deleter: the Blob must NOT attempt to free it
// (e.g. from_blob with no cleanup). We verify by passing memory we still own
// and reading it after the Blob is destroyed.
// ===========================================================================
TEST(BlobTest, NullDeleterDoesNotFree) {
    int payload = 99;
    {
        zt::Blob b(zt::Device(zt::kCPU),
                   &payload,
                   /*deleter=*/nullptr);
        EXPECT_EQ(b.GetDataPtr(), &payload);
        EXPECT_EQ(*static_cast<int*>(b.GetDataPtr()), 99);
    }
    // Blob destroyed; payload is untouched (we still own it).
    EXPECT_EQ(payload, 99);
}

// ===========================================================================
// GetDevice is preserved for both construction modes.
// ===========================================================================
TEST(BlobTest, ExternalMemoryPreservesDevice) {
    int payload = 0;
    zt::Blob b(zt::Device(zt::kCPU), &payload);
    EXPECT_TRUE(b.GetDevice().is_cpu());
    EXPECT_EQ(b.GetDevice().type(), zt::kCPU);
}

// ===========================================================================
// Non-copyable contract (AGENTS.md invariant #3): Blob is shared via
// shared_ptr, never copied. The deletions below are static assertions.
// ===========================================================================
static_assert(!std::is_copy_constructible<zt::Blob>::value,
              "Blob must not be copy-constructible");
static_assert(!std::is_copy_assignable<zt::Blob>::value,
              "Blob must not be copy-assignable");
static_assert(!std::is_move_constructible<zt::Blob>::value,
              "Blob must not be move-constructible (ownership is shared)");
static_assert(!std::is_move_assignable<zt::Blob>::value,
              "Blob must not be move-assignable (ownership is shared)");
