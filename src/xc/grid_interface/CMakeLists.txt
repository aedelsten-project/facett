# SPDX-FileCopyrightText: 2026 Ernst D. Larsson
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.14)
project(grid_interface CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Not meant to be run by hand: build.rs (build_support/integratorxx.rs) unpacks the pinned IntegratorXX source and
# passes its include directory in. IntegratorXX is used header-only, so nothing is found or fetched here.
if(NOT INTEGRATORXX_INCLUDE_DIR)
  message(FATAL_ERROR "INTEGRATORXX_INCLUDE_DIR is not set -- this project is configured by build.rs")
endif()

add_library(grid_interface STATIC grid_interface.cpp)
set_target_properties(grid_interface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(grid_interface PRIVATE ${INTEGRATORXX_INCLUDE_DIR})
target_compile_definitions(grid_interface PRIVATE INTEGRATORXX_HEADER_ONLY)
