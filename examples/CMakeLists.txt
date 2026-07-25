# ----------------------------------------------------------------------------
# Examples
# ----------------------------------------------------------------------------

add_executable(basic basic.cpp)
target_link_libraries(basic PRIVATE zt::ztensor)
zt_target_set_warnings(basic)
