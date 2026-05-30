cmake_minimum_required(VERSION 3.15)
project(vector_topk_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(vector_topk src/main.cpp)

if (MSVC)
    target_compile_options(vector_topk PRIVATE /O2)
else()
    target_compile_options(vector_topk PRIVATE -O2)
endif()
