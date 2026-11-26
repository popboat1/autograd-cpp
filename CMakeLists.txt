cmake_minimum_required(VERSION 3.18)
project(CppMLFramework LANGUAGES CXX)

# allow -DCMAKE_CUDA_ARCHITECTURES=... override for headless ci or multi-arch builds
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "Target CUDA SM architectures")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "75;86" CACHE STRING "Target CUDA SM architectures")
    endif()
endif()

enable_language(CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

# compiler optim flags
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

if(MSVC)
    add_compile_options(/O2 /Oi /Ot /GL)
else()
    # preserve ieee-754 nan semantics while enabling native simd, fma, and cuda host openmp
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
        $<$<COMPILE_LANGUAGE:CXX>:-fno-math-errno>
        $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=fast>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-math-errno>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=fast>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
    )
endif()

# enable link-time optimization
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT error)
if(ipo_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF)
    message(STATUS "Link-Time Optimization (LTO) disabled for Release builds")
endif()

# multi threading with openmp
find_package(OpenMP REQUIRED)

# silence deprecation warnings triggered by third-party libraries
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)


include_directories(${CMAKE_SOURCE_DIR}/src)

# resolve active virtualenv python across windows and posix
if(DEFINED ENV{VIRTUAL_ENV})
    if(WIN32)
        set(Python3_EXECUTABLE "$ENV{VIRTUAL_ENV}/Scripts/python.exe")
    else()
        set(Python3_EXECUTABLE "$ENV{VIRTUAL_ENV}/bin/python")
    endif()
    set(Python3_FIND_VIRTUALENV ONLY)
    message(STATUS "Targeting Virtual Environment Python: ${Python3_EXECUTABLE}")
endif()

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

set(PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" CACHE INTERNAL "")

# fetch pybind 11.0
include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG        v2.13.1
)
FetchContent_MakeAvailable(pybind11)

# compile framework core
add_library(autograd_core STATIC
    src/autograd/Tensor.cu
    src/nn/Linear.cpp
    src/nn/MLP.cpp
    src/optim/SGD.cu
    src/optim/Adam.cu
    src/nn/Loss.cu
    src/nn/Conv2D.cu
    src/nn/MaxPool2D.cu
    src/nn/AvgPool2D.cu
    src/nn/BatchNorm2D.cu
    src/nn/Sequential.cpp
    src/nn/Dropout.cu
)
set_target_properties(autograd_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(autograd_core PUBLIC OpenMP::OpenMP_CXX CUDA::cublas CUDA::cudart)

# main executable
add_executable(autograd_main src/main.cpp)
target_link_libraries(autograd_main PRIVATE autograd_core)

# python module
pybind11_add_module(autograd_cpp src/autograd/bindings.cpp)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_options(autograd_cpp PRIVATE "-static-libgcc" "-static-libstdc++")
endif()
target_link_libraries(autograd_cpp PRIVATE autograd_core)

set_target_properties(autograd_cpp PROPERTIES 
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(WIN32)
    set_target_properties(autograd_cpp PROPERTIES SUFFIX ".pyd")
endif()

enable_testing()
add_subdirectory(tests)