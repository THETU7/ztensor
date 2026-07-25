# ----------------------------------------------------------------------------
# Tests
#
# Phase 1 ships a minimal sanity test (no GoogleTest yet). Later phases will
# introduce a proper unit-testing framework.
# ----------------------------------------------------------------------------

add_executable(zt_sanity_test sanity_test.cpp)
target_link_libraries(zt_sanity_test PRIVATE zt::ztensor)
zt_target_set_warnings(zt_sanity_test)

add_test(NAME zt_sanity COMMAND zt_sanity_test)
