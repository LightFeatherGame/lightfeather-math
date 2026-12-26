cmake_minimum_required(VERSION 3.16)

project(lightfeather_math VERSION 1.3.0 LANGUAGES CXX)

add_library(lightfeather_math INTERFACE)
target_include_directories(lightfeather_math INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

option(LIGHTFEATHER_MATH_BUILD_TESTS "Build LightFeather Math tests" OFF)
if(LIGHTFEATHER_MATH_BUILD_TESTS)
    enable_testing()
    add_executable(lightfeather_math_test tests/math_test.cpp)
    target_link_libraries(lightfeather_math_test PRIVATE lightfeather_math)
    target_compile_features(lightfeather_math_test PRIVATE cxx_std_17)
    add_test(NAME lightfeather_math COMMAND lightfeather_math_test)

    add_executable(lightfeather_math_bench tests/math_bench.cpp)
    target_link_libraries(lightfeather_math_bench PRIVATE lightfeather_math)
    target_compile_features(lightfeather_math_bench PRIVATE cxx_std_17)
endif()
