cmake_minimum_required(VERSION 3.16)
project(lightfeather_math VERSION 1.1.0 LANGUAGES CXX)
add_library(lightfeather_math INTERFACE)
target_include_directories(lightfeather_math INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
