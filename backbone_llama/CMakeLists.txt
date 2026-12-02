cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

project(backbone_llama LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_BUILD_DIR  "${CMAKE_CURRENT_SOURCE_DIR}/../build" CACHE PATH "llama.cpp build directory (with bin/libllama.so)")
set(LLAMA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.."       CACHE PATH "llama.cpp source directory")

find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

set(PYBIND11_FINDPYTHON ON)
include(FetchContent)
FetchContent_Declare(
    pybind11
    URL https://github.com/pybind/pybind11/archive/refs/tags/v2.13.6.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(pybind11)

set(LLAMA_LIBS
    "${LLAMA_BUILD_DIR}/bin/libllama.so"
    "${LLAMA_BUILD_DIR}/bin/libggml.so"
    "${LLAMA_BUILD_DIR}/bin/libggml-base.so"
    "${LLAMA_BUILD_DIR}/bin/libggml-cuda.so"
)
foreach(lib ${LLAMA_LIBS})
    if(NOT EXISTS "${lib}")
        message(FATAL_ERROR "missing ${lib}, build llama.cpp with -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON first")
    endif()
endforeach()

pybind11_add_module(_backbone_llama NO_EXTRAS
    src/kernels.cu
    src/engine.cpp
    src/bindings.cpp
)

target_include_directories(_backbone_llama PRIVATE
    "${LLAMA_SOURCE_DIR}/include"
    "${LLAMA_SOURCE_DIR}/src"
    "${LLAMA_SOURCE_DIR}/ggml/include"
)

target_link_libraries(_backbone_llama PRIVATE ${LLAMA_LIBS} CUDA::cudart CUDA::cublas)

set(PY_PKG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/python/backbone_llama")
set(BB_RPATH "${LLAMA_BUILD_DIR}/bin;$ORIGIN/../../../build/bin;${CUDAToolkit_LIBRARY_DIR}")

set_target_properties(_backbone_llama PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    BUILD_RPATH "${BB_RPATH}"
    INSTALL_RPATH "${BB_RPATH}"
    LIBRARY_OUTPUT_DIRECTORY "${PY_PKG_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${PY_PKG_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${PY_PKG_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${PY_PKG_DIR}"
)

target_compile_options(_backbone_llama PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
