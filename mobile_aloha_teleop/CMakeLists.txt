# --- Set minimum required version of cmake, project name and compile options
cmake_minimum_required(VERSION 3.10)
project(mobile_aloha_teleop)

# Suppress CMake policy warnings from dependencies
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 OLD)
endif()

# --- Set module path and include common project configuration
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../cmake)
include(ProjectConfig)

# --- set C++ Standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- set compile options
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wpedantic)
endif()

# --- Find and load build settings from external packages
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(joy REQUIRED)
# find_package(key_teleop REQUIRED)
# find_package(keyboard_handler REQUIRED)

find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
# find_package(ik_geo REQUIRED)

# --- Create executable file of node
file(GLOB_RECURSE SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/${PROJECT_NAME}/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
)

set(IK_GEO_PATH "$ENV{HOME}/third-party/ik-geo-cpp")
add_subdirectory(${IK_GEO_PATH} ${CMAKE_BINARY_DIR}/ik_geo_build)

add_executable(${PROJECT_NAME} ${SOURCES})

ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  joy
  # key_teleop
  # keyboard_handler
)

target_include_directories(${PROJECT_NAME}
PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include/${PROJECT_NAME}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${PROJECT_COMMON_DIR}
  ${EIGEN3_INCLUDE_DIR}
)

target_link_libraries(${PROJECT_NAME}
  # urdfdom_headers::urdfdom_headers
  pinocchio::pinocchio
  ik_geo
)

# Set RPATH to find Rust library at runtime
# set_target_properties(${PROJECT_NAME} PROPERTIES
#   INSTALL_RPATH "${IK_GEO_PATH}/rust-wrapper/target/release"
#   BUILD_WITH_INSTALL_RPATH TRUE
# )

ament_package()