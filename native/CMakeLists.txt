cmake_minimum_required(VERSION 3.28)
set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "SEP-SPLASH targets SM89")
project(splash LANGUAGES C CXX CUDA)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
find_package(CUDAToolkit REQUIRED)
set(SEPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/seppia")
add_subdirectory("${SEPP_DIR}" engine EXCLUDE_FROM_ALL)
get_target_property(protocol_sources seppia_serve SOURCES)
list(FILTER protocol_sources EXCLUDE REGEX "/(chat|http)\\.cpp$")
set_property(TARGET seppia_serve PROPERTY SOURCES "${protocol_sources}")
add_library(splash_cuda SHARED bridge.cpp speaker.cpp "${SEPP_DIR}/src/cli/sampling_defaults.cpp")
add_library(splash_audio_encoder OBJECT audio_encoder.cu)
if(MSVC)
    target_compile_options(splash_audio_encoder PRIVATE -Xcompiler=/utf-8)
    target_compile_definitions(splash_audio_encoder PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_sources(splash_cuda PRIVATE $<TARGET_OBJECTS:splash_audio_encoder>)
target_link_libraries(splash_cuda PRIVATE CUDA::cublasLt)
if(MSVC)
    target_link_options(splash_cuda PRIVATE /MAP /DEBUG:FULL /INCREMENTAL:NO)
    target_compile_options(splash_cuda PRIVATE /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /EHsc)
    target_compile_definitions(splash_cuda PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(splash_cuda PRIVATE seppia_serve seppia_text seppia_image seppia_engine_cuda CUDA::cudart $<$<PLATFORM_ID:Windows>:ws2_32>)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(splash_cuda PRIVATE -Wl,-z,defs)
endif()
add_executable(splash_ple_test EXCLUDE_FROM_ALL test_ple.cpp)
if(MSVC)
    target_compile_options(splash_ple_test PRIVATE /utf-8 /Zc:preprocessor /Zc:__cplusplus /EHsc)
    target_compile_definitions(splash_ple_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(splash_ple_test PRIVATE seppia_model_qwen4 seppia_gpu_cuda CUDA::cudart)
add_executable(splash_video_test EXCLUDE_FROM_ALL test_video.cpp)
if(MSVC)
    target_compile_options(splash_video_test PRIVATE /utf-8 /Zc:preprocessor /Zc:__cplusplus /EHsc)
    target_compile_definitions(splash_video_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(splash_video_test PRIVATE seppia_model_qwen4 seppia_gpu_cuda CUDA::cudart)
add_executable(splash_head_bench EXCLUDE_FROM_ALL head_bench.cpp)
if(MSVC)
    target_compile_options(splash_head_bench PRIVATE /utf-8 /Zc:preprocessor /Zc:__cplusplus /EHsc)
    target_compile_definitions(splash_head_bench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(splash_head_bench PRIVATE seppia_model_qwen4 seppia_gpu_cuda CUDA::cudart)

find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
get_filename_component(ADA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../machine" ABSOLUTE)
set(ADA_OUT "${CMAKE_BINARY_DIR}/native89")
file(GLOB_RECURSE ADA_HEADERS CONFIGURE_DEPENDS "${SEPP_DIR}/src/kernels/*.cuh" "${SEPP_DIR}/src/kernels/*.h")
add_custom_command(OUTPUT "${ADA_OUT}/ada89_blob.inc"
    BYPRODUCTS "${ADA_OUT}/ada89.cubin" "${ADA_OUT}/ada89.json"
    COMMAND "${Python3_EXECUTABLE}" -X utf8 "${ADA_SRC}/assemble.py" "${ADA_OUT}"
        --nvcc "${CMAKE_CUDA_COMPILER}"
    DEPENDS "${ADA_SRC}/assemble.py" "${ADA_SRC}/convert.sass" "${ADA_SRC}/stream.sass" "${ADA_SRC}/dot.sass"
        "${ADA_SRC}/dense.cuh" "${ADA_SRC}/hc.cuh" "${ADA_SRC}/qsa.cuh" "${ADA_SRC}/query.sass"
        "${ADA_SRC}/gate.cuh"
        "${ADA_SRC}/iq4.cuh"
        "${ADA_SRC}/e4m3.cuh"
        "${ADA_SRC}/e4m3.sass"
        "${ADA_SRC}/scan.cuh"
        "${ADA_SRC}/scan_top.cuh"
        "${ADA_SRC}/attention.cuh"
        "${ADA_SRC}/attention.sass"
        "${ADA_SRC}/route.cuh"
        "${ADA_SRC}/route.sass"
        "${ADA_SRC}/tree_top.cuh"
        "${ADA_SRC}/recurrent.cuh"
        "${ADA_SRC}/bounds.cuh"
        "${ADA_SRC}/bounds.hpp"
        "${ADA_SRC}/fold.cuh"
        "${ADA_SRC}/prefill.cuh" "${ADA_SRC}/tiles.cu" ${ADA_HEADERS}
    COMMENT "Assembling SM89 tiles and validating physical register bindings"
    VERBATIM)
add_custom_target(assemble_native89 DEPENDS "${ADA_OUT}/ada89_blob.inc")
add_library(splash_sass STATIC "${ADA_SRC}/native89.cpp")
add_dependencies(splash_sass assemble_native89)
target_include_directories(splash_sass PRIVATE "${ADA_OUT}" "${SEPP_DIR}/src" "${SEPP_DIR}/include")
if(MSVC)
    target_compile_options(splash_sass PRIVATE /utf-8 /EHsc /Zc:__cplusplus /Zc:preprocessor)
    target_compile_definitions(splash_sass PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(splash_sass PUBLIC CUDA::cuda_driver)
foreach(t seppia_kernels_moe seppia_kernels_dense seppia_kernels_attn seppia_kernels_gdn)
    target_include_directories(${t} PRIVATE "${ADA_SRC}")
    target_link_libraries(${t} PUBLIC splash_sass)
endforeach()
target_include_directories(seppia_model_qwen4 PRIVATE "${ADA_SRC}")
target_include_directories(splash_cuda PRIVATE "${ADA_SRC}")
function(ada_test name)
    add_executable(${name} EXCLUDE_FROM_ALL "${ADA_SRC}/${name}.cpp")
    if(MSVC)
        target_compile_options(${name} PRIVATE /utf-8 /Zc:preprocessor /Zc:__cplusplus /EHsc)
        target_compile_definitions(${name} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    target_link_libraries(${name} PRIVATE seppia_kernels_moe seppia_kernels_dense seppia_core_cuda CUDA::cudart)
endfunction()
ada_test(check_tiles)
ada_test(check_layer)
ada_test(check_dense)
ada_test(check_hc)
ada_test(check_quant)
ada_test(check_qsa)
ada_test(check_iq)
ada_test(check_gate)
ada_test(check_fp8)
ada_test(check_scan)
ada_test(check_gqa)
ada_test(check_route)
ada_test(check_gdn)
target_link_libraries(check_gdn PRIVATE seppia_kernels_gdn)
ada_test(check_head)
ada_test(check_fold)
target_link_libraries(check_fold PRIVATE seppia_model_qwen4)
target_link_libraries(check_fp8 PRIVATE seppia_kernels_norm)
target_link_libraries(check_scan PRIVATE seppia_kernels_attn)
target_link_libraries(check_gqa PRIVATE seppia_kernels_attn)
target_link_libraries(check_qsa PRIVATE seppia_kernels_attn)
