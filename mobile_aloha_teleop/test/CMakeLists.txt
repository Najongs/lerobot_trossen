# --- Set minimum required version of cmake, project name and compile options
cmake_minimum_required(VERSION 3.10)
project(ik_geo_test)

# Suppress CMake policy warnings from dependencies
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 OLD)
endif()

# --- Set module path and include common project configuration
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../../cmake)
include(ProjectConfig)

# --- set C++ Standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- set compile options
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wpedantic)
endif()

# --- Find and load build settings from external packages
find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)

# --- Create executable file of node
# file(GLOB_RECURSE SOURCES
#   ${CMAKE_CURRENT_SOURCE_DIR}/src/${PROJECT_NAME}/*.cpp
#   ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
#   ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
# )

set(IK_GEO_PATH "$ENV{HOME}/third-party/ik-geo-cpp")
add_subdirectory(${IK_GEO_PATH} ${CMAKE_BINARY_DIR}/ik_geo_build)

add_executable(${PROJECT_NAME} ik_geo_test.cpp)

target_include_directories(${PROJECT_NAME}
PRIVATE
  # ${CMAKE_CURRENT_SOURCE_DIR}/include/${PROJECT_NAME}
  # ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${PROJECT_COMMON_DIR}
  ${EIGEN3_INCLUDE_DIR}
)

target_link_libraries(${PROJECT_NAME}
  pinocchio::pinocchio
  ik_geo
)