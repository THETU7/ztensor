// tests/test_main.cpp
//
// Shared entry point for all ztensor unit tests. Initializes the logger once
// before GoogleTest runs any test case.
//
// All other test translation units are compiled into the same executable;
// they do NOT define their own main.

#include "ztensor/zt/utility/Log.h"

#include <gtest/gtest.h>

int main(int argc, char** argv) {
    zt::Logger::Init();
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
