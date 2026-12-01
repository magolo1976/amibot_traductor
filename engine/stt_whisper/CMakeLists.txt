cmake_minimum_required(VERSION 3.14...3.28)
project(stt_whisper C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Compilar ggml + whisper estaticamente dentro de stt_whisper.dll (sin colisionar con llm_comms.dll)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(WHISPER_SDL2 OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)

if (MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_options(/utf-8)
endif()

add_subdirectory(whisper_src)

add_library(stt_whisper SHARED
    include/stt_whisper.h
    src/stt_whisper.cpp
)

target_include_directories(stt_whisper PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/whisper_src/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/whisper_src/ggml/include"
)

target_compile_definitions(stt_whisper PRIVATE STT_WHISPER_BUILD_SHARED)
target_compile_definitions(stt_whisper INTERFACE STT_WHISPER_USE_SHARED)

target_link_libraries(stt_whisper PRIVATE whisper)

set(BIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../bin")
add_custom_command(TARGET stt_whisper POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:stt_whisper>" "${BIN_DIR}/stt_whisper.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_LINKER_FILE:stt_whisper>" "${BIN_DIR}/stt_whisper.lib"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/include/stt_whisper.h" "${BIN_DIR}/stt_whisper.h"
    COMMENT "Exportando stt_whisper a engine/bin..."
)
