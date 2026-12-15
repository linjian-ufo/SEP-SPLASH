# SEP-SPLASH adapter: library only. Token ranks are constants in shortlist.cpp.
cmake_minimum_required(VERSION 3.28)

project(seppia LANGUAGES C CXX)

option(SEPPIA_ENABLE_CUDA "Build CUDA backend, kernels, and GPU tests" ON)
option(SEPPIA_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on Seppia targets" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(SEPPIA_HAS_SM120A_ENABLED OFF)
if(SEPPIA_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
  endif()
  find_package(CUDAToolkit REQUIRED)

  set(_seppia_120a_archs)
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_arch MATCHES "^(12[01])(a|f)?(-(real|virtual))?$")
      list(APPEND _seppia_120a_archs ${CMAKE_MATCH_1})
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _seppia_120a_archs)
  if(_seppia_120a_archs AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(SEPPIA_HAS_SM120A_ENABLED ON)
  endif()
endif()

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(Threads REQUIRED)
add_subdirectory(third_party)

function(seppia_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324)
    if(SEPPIA_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
  else()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
    endif()
    if(SEPPIA_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
  endif()
  if(SEPPIA_ENABLE_CUDA)
    target_compile_options(${target} PRIVATE
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
    )
    if(MSVC)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj>"
      )
    endif()
  endif()
endfunction()

function(seppia_link target vis)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries(${target} INTERFACE ${ARGN})
  else()
    target_link_libraries(${target} ${vis} ${ARGN})
  endif()
endfunction()

macro(seppia_static_library name)
  set(_seppia_sources ${ARGN})
  set(_seppia_120a_sources ${_seppia_sources})
  list(FILTER _seppia_sources EXCLUDE REGEX "_120a\\.cu$")
  list(FILTER _seppia_120a_sources INCLUDE REGEX "_120a\\.cu$")

  add_library(${name} STATIC ${_seppia_sources})
  target_include_directories(${name} PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )
  seppia_apply_warnings(${name})
  if(_seppia_120a_sources AND SEPPIA_HAS_SM120A_ENABLED)
    add_library(${name}_120a OBJECT ${_seppia_120a_sources})
    target_include_directories(${name}_120a PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    set_target_properties(${name}_120a PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      if((CMAKE_VERSION VERSION_GREATER_EQUAL "3.31.8" AND CMAKE_VERSION VERSION_LESS "4.0") OR
         CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.2")
        set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES "120f-real")
      else()
        set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES OFF)
        target_compile_options(${name}_120a PRIVATE
          "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120f,code=sm_120f>"
        )
      endif()
    elseif(CMAKE_VERSION VERSION_LESS "3.31")
      set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES OFF)
      foreach(_a IN LISTS _seppia_120a_archs)
        target_compile_options(${name}_120a PRIVATE
          "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
        )
      endforeach()
    else()
      set(_seppia_120_real_archs)
      foreach(_a IN LISTS _seppia_120a_archs)
        list(APPEND _seppia_120_real_archs "${_a}a-real")
      endforeach()
      set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES "${_seppia_120_real_archs}")
    endif()
    if(TARGET seppia_core_cuda)
      target_link_libraries(${name}_120a PRIVATE seppia_core_cuda)
    endif()
    seppia_apply_warnings(${name}_120a)
    target_sources(${name} PRIVATE $<TARGET_OBJECTS:${name}_120a>)
  endif()
endmacro()

macro(seppia_library name dir)
  set(_seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cpp")
  if(SEPPIA_ENABLE_CUDA)
    list(APPEND _seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cu")
  endif()
  file(GLOB _seppia_glob_sources CONFIGURE_DEPENDS ${_seppia_patterns})
  if(_seppia_glob_sources)
    seppia_static_library(${name} ${_seppia_glob_sources})
  else()
    add_library(${name} INTERFACE)
    target_include_directories(${name} INTERFACE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
  endif()
endmacro()

seppia_static_library(seppia_core_host
  src/core/checkpoint.cpp
  src/core/gguf.cpp
  src/core/layout.cpp
  src/core/log.cpp
  src/core/os/fs.cpp
  src/core/os/mem.cpp
  src/core/os/proc.cpp
  src/core/os/term.cpp
  src/core/perf.cpp
  src/core/safetensors.cpp
)
seppia_link(seppia_core_host PUBLIC Threads::Threads)
seppia_link(seppia_core_host PRIVATE spdlog::spdlog nlohmann_json::nlohmann_json)
if(UNIX AND NOT APPLE)
  seppia_link(seppia_core_host PRIVATE ${CMAKE_DL_LIBS})
endif()

seppia_static_library(seppia_edit_host
  src/edit/parse.cpp
)
seppia_link(seppia_edit_host PUBLIC seppia_core_host)

seppia_library(seppia_weights src/weights)
seppia_link(seppia_weights PUBLIC seppia_core_host)

seppia_static_library(seppia_gpu_host
  src/gpu/profile.cpp
)
seppia_link(seppia_gpu_host PUBLIC seppia_core_host)

seppia_static_library(seppia_tier_host
  src/tier/disk.cpp
  src/tier/slab.cpp
)
seppia_link(seppia_tier_host PUBLIC seppia_core_host)

seppia_library(seppia_text src/text)
seppia_link(seppia_text PUBLIC seppia_core_host nlohmann_json::nlohmann_json)
seppia_link(seppia_text PRIVATE seppia_utf8proc seppia_jinja seppia_xgrammar)

seppia_static_library(seppia_lora_host
  src/lora/keys.cpp
  src/lora/stack.cpp
)
target_link_libraries(seppia_lora_host PUBLIC seppia_core_host)
target_link_libraries(seppia_lora_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_inkling2_host
  src/models/inkling2/name_map.cpp
  src/models/inkling2/probe.cpp
  src/models/inkling2/prompt_format.cpp
)
target_link_libraries(seppia_model_inkling2_host PUBLIC seppia_core_host seppia_text seppia_lora_host)
target_link_libraries(seppia_model_inkling2_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_qwen4_host
  src/models/qwen4/placement.cpp
  src/models/qwen4/ple.cpp
  src/models/qwen4/probe.cpp
  src/models/qwen4/prompt_format.cpp
)
target_link_libraries(seppia_model_qwen4_host PUBLIC seppia_core_host seppia_text)
target_link_libraries(seppia_model_qwen4_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_models_common_host
  src/models/common/dflash2_config.cpp
  src/models/common/nvfp4_reorder.cpp
  src/models/common/qcache.cpp
  src/models/common/registry.cpp
  src/models/common/suffix.cpp
)
target_link_libraries(seppia_models_common_host PUBLIC seppia_core_host seppia_edit_host seppia_weights seppia_text)
target_link_libraries(seppia_models_common_host PRIVATE seppia_model_inkling2_host seppia_model_qwen4_host nlohmann_json::nlohmann_json)

seppia_library(seppia_image src/image)
seppia_link(seppia_image PUBLIC seppia_core_host)
seppia_link(seppia_image PRIVATE seppia_stb seppia_webp)

seppia_static_library(seppia_engine_host
  src/engine/fake.cpp
  src/engine/options.cpp
  src/engine/scheduler.cpp
  src/engine/session.cpp
)
seppia_link(seppia_engine_host PUBLIC
  seppia_core_host
  seppia_gpu_host
  seppia_tier_host
  seppia_models_common_host
  seppia_model_inkling2_host
  seppia_model_qwen4_host
  seppia_weights
)

seppia_library(seppia_serve src/serve)
seppia_link(seppia_serve PUBLIC seppia_engine_host seppia_text seppia_image nlohmann_json::nlohmann_json)
seppia_link(seppia_serve PRIVATE httplib::httplib)

set(WEB_UI_H "${CMAKE_BINARY_DIR}/generated/serve/web_ui.h")
get_target_property(_seppia_serve_type seppia_serve TYPE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html" AND NOT _seppia_serve_type STREQUAL "INTERFACE_LIBRARY")
  add_custom_command(
    OUTPUT "${WEB_UI_H}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/web/index.html
      -DOUTPUT=${WEB_UI_H}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/web_ui.h from web/index.html"
    VERBATIM
  )
  target_sources(seppia_serve PRIVATE "${WEB_UI_H}")
  target_include_directories(seppia_serve PRIVATE "${CMAKE_BINARY_DIR}/generated")
endif()

if(SEPPIA_ENABLE_CUDA)
  seppia_static_library(seppia_core_cuda
    src/core/arena.cpp
    src/core/graph.cpp
    src/core/heap.cpp
    src/core/memory.cpp
    src/core/uploader.cpp
  )
  seppia_link(seppia_core_cuda PUBLIC seppia_core_host CUDA::cudart)
  if(SEPPIA_HAS_SM120A_ENABLED)
    set(_seppia_120_defs SEPPIA_HAS_SM120A=1)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      list(APPEND _seppia_120_defs SEPPIA_HAS_SM120F=1)
    else()
      foreach(_a IN LISTS _seppia_120a_archs)
        list(APPEND _seppia_120_defs SEPPIA_HAS_SM${_a}A_ARCH=1)
      endforeach()
    endif()
    get_target_property(_core_cuda_type seppia_core_cuda TYPE)
    if(_core_cuda_type STREQUAL "INTERFACE_LIBRARY")
      target_compile_definitions(seppia_core_cuda INTERFACE ${_seppia_120_defs})
    else()
      target_compile_definitions(seppia_core_cuda PUBLIC ${_seppia_120_defs})
    endif()
  endif()

  seppia_static_library(seppia_kernels_common
    src/kernels/common/l2.cu
  )
  target_link_libraries(seppia_kernels_common PUBLIC seppia_core_cuda)

  seppia_library(seppia_kernels_blas src/kernels/blas)
  seppia_link(seppia_kernels_blas PUBLIC seppia_core_cuda CUDA::cublasLt)

  foreach(_klib dense moe control)
    seppia_library(seppia_kernels_${_klib} src/kernels/${_klib})
    seppia_link(seppia_kernels_${_klib} PUBLIC seppia_kernels_common seppia_core_cuda)
  endforeach()

  seppia_static_library(seppia_kernels_head
    src/kernels/head/bitmask.cu
    src/kernels/head/penalties.cu
    src/kernels/head/pruned_unembed.cu
    src/kernels/head/radix.cu
    src/kernels/head/select.cu
  )
  target_link_libraries(seppia_kernels_head PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_attn
    src/kernels/attn/decode_lb.cu
    src/kernels/attn/decode_m1.cu
    src/kernels/attn/decode_seal.cu
    src/kernels/attn/decode_seal_low.cu
    src/kernels/attn/decode_tc.cu
    src/kernels/attn/dispatch.cpp
    src/kernels/attn/gqa_decode.cu
    src/kernels/attn/gqa_prefill.cu
    src/kernels/attn/prefill.cu
    src/kernels/attn/prefill_lb.cu
    src/kernels/attn/prefill_seal.cu
    src/kernels/attn/qsa_indexer.cu
    src/kernels/attn/seal_pack.cu
  )
  target_link_libraries(seppia_kernels_attn PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_norm
    src/kernels/norm/norm.cu
  )
  target_link_libraries(seppia_kernels_norm PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_rope
    src/kernels/rope/rope.cu
  )
  target_link_libraries(seppia_kernels_rope PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_gdn
    src/kernels/gdn/conv1d.cu
    src/kernels/gdn/norm_gated.cu
    src/kernels/gdn/prefill.cu
    src/kernels/gdn/recurrent.cu
  )
  target_link_libraries(seppia_kernels_gdn PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_lora
    src/lora/fold.cu
  )
  target_link_libraries(seppia_lora PUBLIC
    seppia_lora_host
    seppia_kernels_blas
    seppia_kernels_common
    seppia_core_cuda
  )

  seppia_static_library(seppia_nn
    src/nn/attn.cpp
    src/nn/embedding.cpp
    src/nn/head.cpp
    src/nn/linear.cpp
    src/nn/mlp.cpp
    src/nn/moe.cpp
    src/nn/norm.cpp
  )
  target_link_libraries(seppia_nn PUBLIC
    seppia_kernels_norm
    seppia_kernels_rope
    seppia_kernels_dense
    seppia_kernels_blas
    seppia_kernels_attn
    seppia_kernels_moe
    seppia_kernels_head
    seppia_core_cuda
  )

  seppia_static_library(seppia_edit
    src/edit/upload.cpp
  )
  seppia_link(seppia_edit PUBLIC seppia_edit_host seppia_core_cuda)

  seppia_static_library(seppia_models_common
    src/models/common/dflash2.cpp
    src/models/common/dflash2_kernels.cu
    src/models/common/vision.cpp
  )
  target_compile_definitions(seppia_models_common PUBLIC SEPPIA_HAS_CUDA=1)
  target_link_libraries(seppia_models_common PUBLIC
    seppia_models_common_host
    seppia_edit
    seppia_nn
  )

  seppia_static_library(seppia_model_inkling2
    src/models/inkling2/decode.cpp
    src/models/inkling2/dspark.cpp
    src/models/inkling2/inkling2.cpp
    src/models/inkling2/prefill.cpp
    src/models/inkling2/spec.cpp
    src/models/inkling2/state.cpp
    src/models/inkling2/vision.cpp
    src/models/inkling2/weights.cpp
    src/models/inkling2/kernels/draft/accept.cu
    src/models/inkling2/kernels/draft/attention.cu
    src/models/inkling2/kernels/draft/block.cu
    src/models/inkling2/kernels/draft/fold.cu
    src/models/inkling2/kernels/draft/markov.cu
    src/models/inkling2/kernels/draft/shortlist.cpp
    src/models/inkling2/kernels/vision/vision.cu
  )
  target_link_libraries(seppia_model_inkling2 PUBLIC
    seppia_model_inkling2_host
    seppia_models_common
    seppia_kernels_control
    seppia_lora
  )

  seppia_static_library(seppia_gpu_cuda
    src/gpu/cluster_probe.cu
    src/gpu/device.cpp
  )
  seppia_link(seppia_gpu_cuda PUBLIC seppia_gpu_host seppia_core_cuda)
  seppia_link(seppia_gpu_cuda PRIVATE seppia_kernels_common)

  seppia_static_library(seppia_tier_cuda
    src/tier/host_ram.cpp
    src/tier/make.cpp
  )
  seppia_link(seppia_tier_cuda PUBLIC seppia_tier_host seppia_core_cuda)

  seppia_static_library(seppia_model_qwen4
    src/models/qwen4/forward.cpp
    src/models/qwen4/kernels.cu
    src/models/qwen4/load.cpp
    src/models/qwen4/mtp.cpp
    src/models/qwen4/qwen4.cpp
    src/models/qwen4/spec.cpp
    src/models/qwen4/vision.cpp
    src/models/qwen4/kernels/vision/vision.cu
  )
  target_link_libraries(seppia_model_qwen4 PUBLIC
    seppia_model_qwen4_host
    seppia_models_common
    seppia_lora
    seppia_kernels_gdn
    seppia_kernels_control
  )

  seppia_static_library(seppia_engine_cuda
    src/engine/live.cpp
    src/engine/validate.cpp
  )
  seppia_link(seppia_engine_cuda PUBLIC
    seppia_engine_host
    seppia_edit
    seppia_tier_cuda
    seppia_gpu_cuda
    seppia_models_common
    seppia_model_inkling2
    seppia_model_qwen4
  )

endif()

install(FILES LICENSE THIRD_PARTY_NOTICES.txt DESTINATION .)
