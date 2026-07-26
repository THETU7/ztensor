# ----------------------------------------------------------------------------
# Tests
#
# GoogleTest-driven. The framework is discovered through the system install
# via find_package (CONFIG); we deliberately do NOT FetchContent/vendor gtest.
# `gtest_discover_tests` registers each TEST() as its own ctest entry, so a
# failure is reported at the case granularity.
# ----------------------------------------------------------------------------

find_package(GTest CONFIG REQUIRED)

add_executable(zt_sanity_test sanity_test.cpp)
target_link_libraries(zt_sanity_test PRIVATE zt::ztensor GTest::gtest)
zt_target_set_warnings(zt_sanity_test)

include(GoogleTest)
gtest_discover_tests(zt_sanity_test)

if(ZT_ENABLE_COVERAGE)
    zt_add_coverage_target(zt_sanity_test)
endif()
