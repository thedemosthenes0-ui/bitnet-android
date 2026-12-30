cmake_minimum_required(VERSION 3.22.1)
project(bitnet_probe CXX)

add_library(npu_probe SHARED npu_probe.cpp)
target_compile_options(npu_probe PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(npu_probe log dl)
