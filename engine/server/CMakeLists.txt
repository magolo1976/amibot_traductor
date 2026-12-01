cmake_minimum_required(VERSION 3.14...3.28)
project(traductor_server CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(BIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../bin")

if (MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    add_compile_options(/utf-8 /W3)
else()
    add_compile_options(-Wall -Wextra -O3)
endif()

include_directories("${BIN_DIR}")
add_compile_definitions(LLM_COMMS_USE_SHARED STT_WHISPER_USE_SHARED)

add_executable(traductor-server
    src/main.cpp
)

if (WIN32)
    target_link_libraries(traductor-server PRIVATE
        "${BIN_DIR}/llm_comms.lib"
        "${BIN_DIR}/stt_whisper.lib"
        ws2_32
        ole32
    )
else()
    find_package(Threads REQUIRED)
    target_link_libraries(traductor-server PRIVATE
        "${BIN_DIR}/libllm_comms.so"
        Threads::Threads
    )
endif()

add_custom_command(TARGET traductor-server POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:traductor-server>" "${BIN_DIR}/$<TARGET_FILE_NAME:traductor-server>"
    COMMENT "Copiando traductor-server a engine/bin..."
)
