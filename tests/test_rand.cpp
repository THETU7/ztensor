// tests/test_rand.cpp
//
// Unit tests for random number generation (DESIGN §8.5.C):
//   Philox engine, rand (uniform), randn (normal), randint,
//   reproducibility, mean/variance sanity, seed management

#include <cmath>
#include <cstdint>

#include "ztensor/zt/Generator.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ── Philox engine determinism ────────────────────────────────────────────

TEST(RandTest, PhiloxDeterministic) {
    zt::PhiloxEngine e1(42);
    zt::PhiloxEngine e2(42);
    zt::PhiloxEngine::Output o1, o2;
    e1(o1);
    e2(o2);
    EXPECT_EQ(o1[0], o2[0]);
    EXPECT_EQ(o1[1], o2[1]);
    EXPECT_EQ(o1[2], o2[2]);
    EXPECT_EQ(o1[3], o2[3]);
}

TEST(RandTest, PhiloxDifferentSeeds) {
    zt::PhiloxEngine e1(42);
    zt::PhiloxEngine e2(99);
    zt::PhiloxEngine::Output o1, o2;
    e1(o1);
    e2(o2);
    // Extremely unlikely to collide.
    bool same = (o1[0] == o2[0] && o1[1] == o2[1] &&
                 o1[2] == o2[2] && o1[3] == o2[3]);
    EXPECT_FALSE(same);
}

TEST(RandTest, PhiloxDifferentCounters) {
    zt::PhiloxEngine e1(42, 0);
    zt::PhiloxEngine e2(42, 1);
    zt::PhiloxEngine::Output o1, o2;
    e1(o1);
    e2(o2);
    bool same = (o1[0] == o2[0] && o1[1] == o2[1] &&
                 o1[2] == o2[2] && o1[3] == o2[3]);
    EXPECT_FALSE(same);
}

// ── rand (uniform [0, 1)) ────────────────────────────────────────────────

TEST(RandTest, RandShape) {
    auto t = zt::rand({3, 4});
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 4);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
}

TEST(RandTest, RandDtype) {
    auto t = zt::rand({10}, zt::TensorOptions().dtype(zt::kDouble));
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
}

TEST(RandTest, RandRange) {
    // Check that all values are in [0, 1) for a modest sample.
    auto t = zt::rand({1000});
    auto* data = t.data_ptr<float>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (data[i] < 0.0F || data[i] >= 1.0F) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

TEST(RandTest, RandMeanVariance) {
    // Mean ~ 0.5, variance ~ 1/12 ≈ 0.0833 for uniform [0,1).
    auto t = zt::rand({10000});
    auto mean = t.mean();
    float m = mean.item<float>();
    EXPECT_GT(m, 0.45F);
    EXPECT_LT(m, 0.55F);

    // variance check: mean of (x-m)^2
    auto diff = t - m;
    auto var = diff.mul(diff).mean();
    float v = var.item<float>();
    EXPECT_GT(v, 0.07F);
    EXPECT_LT(v, 0.10F);
}

// ── rand reproducibility ─────────────────────────────────────────────────

TEST(RandTest, RandReproducible) {
    zt::manual_seed(42);
    auto a = zt::rand({20});
    zt::manual_seed(42);
    auto b = zt::rand({20});
    auto diff = a - b;
    float max_abs = 0.0F;
    auto* d = diff.data_ptr<float>();
    for (int64_t i = 0; i < diff.numel(); ++i) {
        max_abs = std::max(max_abs, std::abs(d[i]));
    }
    EXPECT_FLOAT_EQ(max_abs, 0.0F);
}

TEST(RandTest, RandDifferentSeedsDifferentOutput) {
    zt::manual_seed(42);
    auto a = zt::rand({50});
    zt::manual_seed(123);
    auto b = zt::rand({50});
    auto diff = a - b;
    float max_abs = 0.0F;
    auto* d = diff.data_ptr<float>();
    for (int64_t i = 0; i < diff.numel(); ++i) {
        max_abs = std::max(max_abs, std::abs(d[i]));
    }
    EXPECT_GT(max_abs, 0.0F);
}

// ── randn (normal) ───────────────────────────────────────────────────────

TEST(RandTest, RandNShape) {
    auto t = zt::randn({5, 6});
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 5);
    EXPECT_EQ(t.size(1), 6);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
}

TEST(RandTest, RandNMeanStd) {
    auto t = zt::randn({10000});
    auto mean = t.mean();
    float m = mean.item<float>();
    // Mean should be near 0.
    EXPECT_GT(m, -0.1F);
    EXPECT_LT(m, 0.1F);

    auto diff = t - m;
    auto var = diff.mul(diff).mean();
    float v = var.item<float>();
    // Std should be near 1, so variance near 1.
    EXPECT_GT(v, 0.8F);
    EXPECT_LT(v, 1.2F);
}

TEST(RandTest, RandNReproducible) {
    zt::manual_seed(42);
    auto a = zt::randn({30});
    zt::manual_seed(42);
    auto b = zt::randn({30});
    auto diff = a - b;
    float max_abs = 0.0F;
    auto* d = diff.data_ptr<float>();
    for (int64_t i = 0; i < diff.numel(); ++i) {
        max_abs = std::max(max_abs, std::abs(d[i]));
    }
    EXPECT_FLOAT_EQ(max_abs, 0.0F);
}

// ── randn with double dtype ──────────────────────────────────────────────

TEST(RandTest, RandNDouble) {
    auto t = zt::randn({1000}, zt::TensorOptions().dtype(zt::kDouble));
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    auto mean = t.mean();
    double m = mean.item<double>();
    EXPECT_GT(m, -0.15);
    EXPECT_LT(m, 0.15);
}

// ── randint ──────────────────────────────────────────────────────────────

TEST(RandTest, RandIntShape) {
    auto t = zt::randint(0, 10, {5, 5});
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 5);
    EXPECT_EQ(t.size(1), 5);
    EXPECT_EQ(t.scalar_type(), zt::kLong);
}

TEST(RandTest, RandIntRange) {
    auto t = zt::randint(3, 7, {1000});
    auto* data = t.data_ptr<int64_t>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (data[i] < 3 || data[i] >= 7) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

TEST(RandTest, RandIntReproducible) {
    zt::manual_seed(42);
    auto a = zt::randint(0, 100, {50});
    zt::manual_seed(42);
    auto b = zt::randint(0, 100, {50});
    auto eq = a.eq(b);
    auto* eq_data = eq.data_ptr<bool>();
    int64_t matches = 0;
    for (int64_t i = 0; i < eq.numel(); ++i) {
        if (eq_data[i]) ++matches;
    }
    EXPECT_EQ(matches, a.numel());
}

// ── uniform_ (inplace) ───────────────────────────────────────────────────

TEST(RandTest, UniformInplace) {
    auto t = zt::empty({100});
    t.uniform_(0.0, 1.0);
    auto* data = t.data_ptr<float>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (data[i] < 0.0F || data[i] >= 1.0F) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

TEST(RandTest, UniformInplaceScaled) {
    auto t = zt::empty({500});
    t.uniform_(10.0, 20.0);
    auto* data = t.data_ptr<float>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (data[i] < 10.0F || data[i] >= 20.0F) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

// ── normal_ (inplace) ────────────────────────────────────────────────────

TEST(RandTest, NormalInplace) {
    auto t = zt::empty({2000});
    t.normal_(0.0, 1.0);
    auto mean = t.mean();
    float m = mean.item<float>();
    EXPECT_GT(m, -0.15F);
    EXPECT_LT(m, 0.15F);
}

TEST(RandTest, NormalInplaceShifted) {
    auto t = zt::empty({1000});
    t.normal_(5.0, 2.0);
    auto mean = t.mean();
    float m = mean.item<float>();
    EXPECT_GT(m, 4.5F);
    EXPECT_LT(m, 5.5F);
}

// ── random_ (inplace integer) ────────────────────────────────────────────

TEST(RandTest, RandomInplace) {
    auto t = zt::empty({100}, zt::TensorOptions().dtype(zt::kLong));
    t.random_(0, 50);
    auto* data = t.data_ptr<int64_t>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (data[i] < 0 || data[i] >= 50) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

// ── manual_seed ──────────────────────────────────────────────────────────

TEST(RandTest, ManualSeed) {
    zt::manual_seed(42);
    auto a = zt::rand({10});
    zt::manual_seed(42);
    auto b = zt::rand({10});
    auto eq = a.eq(b);
    auto* eq_data = eq.data_ptr<bool>();
    int64_t matches = 0;
    for (int64_t i = 0; i < eq.numel(); ++i) {
        if (eq_data[i]) ++matches;
    }
    EXPECT_EQ(matches, a.numel());
}

// ── Generator argument ──────────────────────────────────────────────────

TEST(RandTest, ExplicitGenerator) {
    zt::Generator g1(42);
    zt::Generator g2(42);
    auto a = zt::rand({10}, {}, g1);
    auto b = zt::rand({10}, {}, g2);
    auto eq = a.eq(b);
    auto* eq_data = eq.data_ptr<bool>();
    int64_t matches = 0;
    for (int64_t i = 0; i < eq.numel(); ++i) {
        if (eq_data[i]) ++matches;
    }
    EXPECT_EQ(matches, a.numel());
}

// ── Half dtype ───────────────────────────────────────────────────────────

TEST(RandTest, RandHalf) {
    auto t = zt::rand({50}, zt::TensorOptions().dtype(zt::kHalf));
    EXPECT_EQ(t.scalar_type(), zt::kHalf);
    auto* data = t.data_ptr<zt::Half>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        float v = static_cast<float>(data[i]);
        if (v < 0.0F || v >= 1.0F) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

// ── BFloat16 dtype ───────────────────────────────────────────────────────

TEST(RandTest, RandBFloat16) {
    auto t = zt::rand({50}, zt::TensorOptions().dtype(zt::kBFloat16));
    EXPECT_EQ(t.scalar_type(), zt::kBFloat16);
    auto* data = t.data_ptr<zt::BFloat16>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        float v = static_cast<float>(data[i]);
        if (v < 0.0F || v >= 1.0F) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}

// ── Strided output ──────────────────────────────────────────────────────

TEST(RandTest, RandStrided) {
    // Create a strided view via transpose and fill it with rand.
    auto t = zt::rand({4, 6});
    // Should produce valid results even for contiguous case above.
    // For strided: transpose is a view.
    auto t_t = t.transpose(0, 1);  // now strided
    EXPECT_FALSE(t_t.is_contiguous());
    zt::manual_seed(77);
    t_t.uniform_(0.0F, 1.0F);
    // After inplace uniform_, t should have values in [0,1).
    auto* data = t.data_ptr<float>();
    int out_of_range = 0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (data[i] < 0.0F || data[i] >= 1.0F) ++out_of_range;
    }
    EXPECT_EQ(out_of_range, 0);
}
