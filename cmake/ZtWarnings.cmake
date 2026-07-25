# ZtWarnings.cmake
#
# Applies strict warning flags to every ztensor target across CXX and CUDA.
# Mirrors Open3D's "abort on warning" philosophy:
#   - GCC/Clang CXX: -Wall -Wextra (-Wno-unused-parameter) [-Werror]
#   - NVCC: host flags travel via -Xcompiler; treat cross-execution-space-call
#           as an error; enable relaxed-constexpr and extended-lambda so that
#           the ParallelFor CUDA path can capture host-device lambdas.
#
# The flags are exposed through an INTERFACE helper target `zt::warnings` so
# that each ztensor target (and downstream consumers) inherits them via a
# single `target_link_libraries(... PUBLIC zt::warnings)`.
#
# Options (set on the command line / cache):
#   ZT_WARNINGS_AS_ERRORS  (default ON)
#   ZT_ENABLE_SANITIZER    (default OFF; ASan + UBSan, GCC/Clang only)

include_guard(GLOBAL)

if(NOT TARGET zt::warnings)
    add_library(zt_warnings INTERFACE)
    add_library(zt::warnings ALIAS zt_warnings)

    # Treat warnings as errors when the option is on.
    set(_zt_cxx_werror
        "$<$<BOOL:${ZT_WARNINGS_AS_ERRORS}>:-Werror>")

    target_compile_options(zt_warnings INTERFACE
        # ---- GCC / Clang (CXX) ----
        $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:
            -Wall
            -Wextra
            ${_zt_cxx_werror}
            -Wno-unused-parameter
        >
    )

    if(BUILD_CUDA_MODULE)
        # Build the comma-separated -Xcompiler host-flags list once. NVCC
        # expects a single -Xcompiler=a,b,c argument; we cannot rely on
        # generator-expression expansion inside that string, so we resolve
        # Werror at configure time (it is a cache option, not per-config).
        if(ZT_WARNINGS_AS_ERRORS)
            set(_zt_nvcc_xcompiler "-Xcompiler=Wall,-Wextra,-Werror")
        else()
            set(_zt_nvcc_xcompiler "-Xcompiler=Wall,-Wextra")
        endif()

        target_compile_options(zt_warnings INTERFACE
            # ---- NVCC (CUDA) ----
            $<$<COMPILE_LANGUAGE:CUDA>:
                ${_zt_nvcc_xcompiler}
                --expt-relaxed-constexpr
                --expt-extended-lambda
                --Werror=cross-execution-space-call
            >
        )
    endif()

    # Sanitizers (opt-in, GCC/Clang only).
    if(ZT_ENABLE_SANITIZER)
        if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(WARNING
                "ZT_ENABLE_SANITIZER is only supported on GCC/Clang; ignored.")
        else()
            target_compile_options(zt_warnings INTERFACE
                -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(zt_warnings INTERFACE
                -fsanitize=address,undefined)
        endif()
    endif()
endif()

# Convenience function: attach the warning interface to a target.
function(zt_target_set_warnings target)
    target_link_libraries(${target} PUBLIC zt::warnings)
endfunction()
