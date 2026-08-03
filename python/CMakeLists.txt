# ----------------------------------------------------------------------------
# ztensor Python bindings (DESIGN §8.6.F)
#
# Built only when BUILD_PYTHON_MODULE=ON (default OFF). pybind11 is found via
# find_package(pybind11 CONFIG) at the top level; the interpreter and dev
# headers come from pybind11's own Python discovery. To target a specific
# interpreter (venv / conda env), pass -DPython3_EXECUTABLE=<path> at
# configure time — ABI must match the interpreter that imports the module.
# ----------------------------------------------------------------------------

# pybind11 may already be found at the top level; this is a no-op if so.
find_package(pybind11 CONFIG REQUIRED)

# Make sure the Python used for the module is the one pybind11 resolved.
# (find_package(pybind11) already pulls in Python3 development; this just
# makes the interpreter visible for the pytest registration below.)
find_package(Python3 COMPONENTS Interpreter QUIET)

# The C++ target is already named "ztensor"; name the module target
# differently and rename the produced artifact to `ztensor.<ext>` so
# `import ztensor` works.
pybind11_add_module(ztensor_py
    ztensor_python.cpp
)
set_target_properties(ztensor_py PROPERTIES OUTPUT_NAME ztensor)

target_link_libraries(ztensor_py PRIVATE zt::ztensor)

zt_target_set_warnings(ztensor_py)

# Register the pytest suite as a ctest entry (only under BUILD_PYTHON_MODULE,
# per DESIGN §8.6.F acceptance). Requires pytest + numpy in the target
# interpreter.
if(Python3_Interpreter_FOUND AND BUILD_TESTS)
    add_test(
        NAME python_basic
        COMMAND ${Python3_EXECUTABLE} -m pytest
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_basic.py -q
    )
    set_tests_properties(python_basic PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        LABELS "python")

    # Edge-case suite (PyTorch-mined: zero-size/0-d, out-of-range indices,
    # division-by-zero, NaN/Inf math, empty reductions, matmul edge shapes).
    add_test(
        NAME python_edge_cases
        COMMAND ${Python3_EXECUTABLE} -m pytest
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_edge_cases.py -q
    )
    set_tests_properties(python_edge_cases PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        LABELS "python")
endif()

# ----------------------------------------------------------------------------
# Wheel packaging (scikit-build-core)
# ----------------------------------------------------------------------------
# Only exercised under `cmake --install` (the wheel build path). Installs the
# extension module to the install-prefix root so `import ztensor` resolves to
# ztensor.<soext> at the wheel root. Harmless to dev/in-tree builds (install
# rules never run unless `cmake --install` is invoked).
install(TARGETS ztensor_py LIBRARY DESTINATION .)
