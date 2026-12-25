# Copyright (c) 2026 CamThink. All rights reserved.
# Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
# Commercial use on non-CamThink hardware requires written authorization from CamThink.
cmake_minimum_required(VERSION 3.16)
project(neomind_rkllm_server CXX)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_SERVER "Build neomind-rkllm-server RKNN3 binary" ON)
option(BUILD_TESTS "Build host component unit tests" ON)

set(RKNN3_MODEL_ZOO "" CACHE PATH "Path to Apache-2.0 rknn3-model-zoo checkout")
set(JSON_INCLUDE_DIR "" CACHE PATH "Path containing nlohmann/json.hpp")
set(RKNN3_INCLUDE_DIR "" CACHE PATH "Path containing rknn3_api.h and float16.h")
set(RKNN3_API_LIB "" CACHE FILEPATH "Path to librknn3_api.so")
set(TOKENIZER_INCLUDE_DIR "" CACHE PATH "Path containing Tokenizer.h")
set(TOKENIZER_LIB "" CACHE FILEPATH "Path to libtokenizer.a")
set(TOKENIZERS_C_INCLUDE_DIR "" CACHE PATH "Path containing tokenizers_c.h")
set(TOKENIZERS_C_LIB "" CACHE FILEPATH "Path to libtokenizers_c.a")
set(STB_INCLUDE_DIR "" CACHE PATH "Path containing stb_image.h")

if(RKNN3_MODEL_ZOO)
  if(NOT JSON_INCLUDE_DIR)
    set(JSON_INCLUDE_DIR "${RKNN3_MODEL_ZOO}/3rdparty/json")
  endif()
  if(NOT STB_INCLUDE_DIR)
    set(STB_INCLUDE_DIR "${RKNN3_MODEL_ZOO}/3rdparty/stb_image")
  endif()
  if(NOT RKNN3_INCLUDE_DIR)
    set(RKNN3_INCLUDE_DIR "${RKNN3_MODEL_ZOO}/3rdparty/rknpu3/include")
  endif()
  if(NOT TOKENIZER_INCLUDE_DIR)
    set(TOKENIZER_INCLUDE_DIR "${RKNN3_MODEL_ZOO}/3rdparty/tokenizer/include")
  endif()
  if(NOT TOKENIZER_LIB)
    set(TOKENIZER_LIB "${RKNN3_MODEL_ZOO}/3rdparty/tokenizer/lib/Linux/aarch64/libtokenizer.a")
  endif()
  if(NOT TOKENIZERS_C_INCLUDE_DIR AND EXISTS "${RKNN3_MODEL_ZOO}/3rdparty/tokenizers-cpp/include/tokenizers_c.h")
    set(TOKENIZERS_C_INCLUDE_DIR "${RKNN3_MODEL_ZOO}/3rdparty/tokenizers-cpp/include")
  endif()
  if(NOT TOKENIZERS_C_LIB AND EXISTS "${RKNN3_MODEL_ZOO}/3rdparty/tokenizers-cpp/Linux/aarch64/libtokenizers_c.a")
    set(TOKENIZERS_C_LIB "${RKNN3_MODEL_ZOO}/3rdparty/tokenizers-cpp/Linux/aarch64/libtokenizers_c.a")
  endif()
  # Link only librknn3_api.so: it dlopen()s librknn3_api_rkcp.so (PCIe RK1828)
  # or librknn3_api_native.so (on-chip RK3572) at runtime, avoiding a hard
  # DT_NEEDED dependency on librknn3_api_rkcp.so on pure RK3572 systems.
  if(NOT RKNN3_API_LIB)
    set(RKNN3_API_LIB "${RKNN3_MODEL_ZOO}/3rdparty/rknpu3/Linux/aarch64/librknn3_api.so")
  endif()
endif()

if(NOT JSON_INCLUDE_DIR)
  message(FATAL_ERROR "JSON_INCLUDE_DIR (or RKNN3_MODEL_ZOO) is required")
endif()

add_library(neomind_rkllm_core STATIC
  src/chat_prompt.cpp
  src/decision_prompt.cpp
  src/d1_decision.cpp
  src/stream_parser.cpp
)
target_include_directories(neomind_rkllm_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${JSON_INCLUDE_DIR}
)
target_link_libraries(neomind_rkllm_core PUBLIC
  Threads::Threads
  $<$<PLATFORM_ID:Linux>:pthread>
)
target_compile_options(neomind_rkllm_core PUBLIC
  $<$<PLATFORM_ID:Linux>:-pthread>
)
target_link_options(neomind_rkllm_core PUBLIC
  $<$<PLATFORM_ID:Linux>:-pthread>
)
target_compile_options(neomind_rkllm_core PRIVATE
  -O3 -Wall -Wextra
  $<$<AND:$<PLATFORM_ID:Linux>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},aarch64>>:-mtune=cortex-a73.cortex-a53>
  $<$<AND:$<PLATFORM_ID:Linux>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},arm64>>:-mtune=cortex-a73.cortex-a53>
)

if(BUILD_SERVER)
  if(NOT RKNN3_INCLUDE_DIR OR NOT RKNN3_API_LIB OR NOT TOKENIZER_INCLUDE_DIR OR NOT TOKENIZER_LIB OR NOT STB_INCLUDE_DIR)
    message(FATAL_ERROR "Building neomind-rkllm-server requires RKNN3_MODEL_ZOO or explicit RKNN3/Tokenizer/STB paths")
  endif()

  add_executable(neomind-rkllm-server
    src/main.cpp
    src/rknn_engine.cpp
    src/sampler.cpp
    src/http_server.cpp
  )
  target_include_directories(neomind-rkllm-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${JSON_INCLUDE_DIR}
    ${STB_INCLUDE_DIR}
    ${RKNN3_INCLUDE_DIR}
    ${TOKENIZER_INCLUDE_DIR}
  )
  target_link_libraries(neomind-rkllm-server PRIVATE
    neomind_rkllm_core
    ${TOKENIZER_LIB}
    ${RKNN3_API_LIB}
    pthread
    dl
    m
  )
  if(TOKENIZERS_C_INCLUDE_DIR AND TOKENIZERS_C_LIB)
    target_include_directories(neomind-rkllm-server PRIVATE ${TOKENIZERS_C_INCLUDE_DIR})
    target_link_libraries(neomind-rkllm-server PRIVATE ${TOKENIZERS_C_LIB})
    target_compile_definitions(neomind-rkllm-server PRIVATE NEOMIND_HAS_HF_TOKENIZER=1)
    message(STATUS "HF tokenizer enabled via ${TOKENIZERS_C_LIB}")
  endif()
  target_compile_options(neomind-rkllm-server PRIVATE
    -O3 -Wall -Wextra
    $<$<AND:$<PLATFORM_ID:Linux>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},aarch64>>:-mtune=cortex-a73.cortex-a53>
    $<$<AND:$<PLATFORM_ID:Linux>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},arm64>>:-mtune=cortex-a73.cortex-a53>
  )
  set_target_properties(neomind-rkllm-server PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/lib:/userdata/v120/api:/usr/lib"
  )
endif()

if(BUILD_TESTS)
  enable_testing()
  add_executable(test_prompt_and_parser
    tests/test_prompt_and_parser.cpp
  )
  target_include_directories(test_prompt_and_parser PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${JSON_INCLUDE_DIR}
  )
  target_link_libraries(test_prompt_and_parser PRIVATE neomind_rkllm_core)
  target_compile_options(test_prompt_and_parser PRIVATE -O3 -Wall -Wextra)
  add_test(NAME test_prompt_and_parser COMMAND test_prompt_and_parser)

  add_executable(test_decision_prompt
    tests/test_decision_prompt.cpp
  )
  target_include_directories(test_decision_prompt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${JSON_INCLUDE_DIR}
  )
  target_link_libraries(test_decision_prompt PRIVATE neomind_rkllm_core)
  target_compile_options(test_decision_prompt PRIVATE -O3 -Wall -Wextra)
  add_test(NAME test_decision_prompt COMMAND test_decision_prompt)

  add_executable(test_d1_decision
    tests/test_d1_decision.cpp
  )
  target_include_directories(test_d1_decision PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${JSON_INCLUDE_DIR}
  )
  target_link_libraries(test_d1_decision PRIVATE neomind_rkllm_core)
  target_compile_options(test_d1_decision PRIVATE -O3 -Wall -Wextra)
  add_test(NAME test_d1_decision COMMAND test_d1_decision)

  if(RKNN3_INCLUDE_DIR)
    add_executable(test_components
      tests/test_components.cpp
      src/sampler.cpp
    )
    target_include_directories(test_components PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${JSON_INCLUDE_DIR}
      ${RKNN3_INCLUDE_DIR}
    )
    target_link_libraries(test_components PRIVATE neomind_rkllm_core)
    target_compile_options(test_components PRIVATE -O3 -Wall -Wextra)
    add_test(NAME test_components COMMAND test_components)
  endif()
endif()
