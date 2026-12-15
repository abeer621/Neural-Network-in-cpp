cmake_minimum_required(VERSION 3.16)
project(tensor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TENSOR_SANITIZE "Build with AddressSanitizer and UBSan" ON)

add_library(tensor tensor.cpp)
target_include_directories(tensor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(tensor_tests tests.cpp)
target_link_libraries(tensor_tests PRIVATE tensor)

if(NOT MSVC)
  foreach(target tensor tensor_tests)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    if(TENSOR_SANITIZE)
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
  endforeach()
endif()

enable_testing()
add_test(NAME tensor_tests COMMAND tensor_tests)
