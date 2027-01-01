cmake_minimum_required(VERSION 3.22.1)
project(bitnet CXX)

# The engine is a program, started as a child process. The name makes Android extract it next to the app's libraries,
# the one place an app may execute files from.
add_executable(bitnet_engine bitnet_engine.cpp)
target_compile_features(bitnet_engine PRIVATE cxx_std_17)
target_compile_options(bitnet_engine PRIVATE -O3 -march=armv8.2-a+fp16+fp16fml+dotprod -Wall)
target_link_libraries(bitnet_engine PRIVATE log dl android)
set_target_properties(bitnet_engine PROPERTIES OUTPUT_NAME libbitnet_engine.so
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
