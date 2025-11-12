#!/bin/bash

# Build and run script
# Usage: ./scripts/run_mujoco.sh [clean]

set -e  # Exit on any error

# Get the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_ROOT/build"

echo "=== Mobile ALOHA MuJoCo Simulation Node Build and Run ==="
echo "Project root: $PROJECT_ROOT"
echo "Build directory: $BUILD_DIR"

# Check if clean build is requested
if [[ "$1" == "clean" ]]; then
    echo "Cleaning build directory..."
    rm -rf "$BUILD_DIR"
    mkdir -p "$BUILD_DIR"
fi

# Create build directory if it doesn't exist
if [[ ! -d "$BUILD_DIR" ]]; then
    echo "Creating build directory..."
    mkdir -p "$BUILD_DIR"
fi

# Change to build directory
cd "$BUILD_DIR"

# Smart rebuild detection
NEED_RECONFIGURE=false

# Check if CMakeFiles directory exists and is recent
if [[ ! -d "CMakeFiles" ]] || [[ ! -f "Makefile" ]]; then
    NEED_RECONFIGURE=true
fi

# Check if CMakeLists.txt is newer than CMakeCache.txt
if [[ -f "$PROJECT_ROOT/CMakeLists.txt" ]] && [[ -f "CMakeCache.txt" ]]; then
    if [[ "$PROJECT_ROOT/CMakeLists.txt" -nt "CMakeCache.txt" ]]; then
        echo "CMakeLists.txt has been modified, reconfiguring..."
        NEED_RECONFIGURE=true
    fi
fi

# Check if any header files have been modified recently (last 5 minutes)
RECENT_HEADER_CHANGES=$(find "$PROJECT_ROOT" -name "*.hpp" -o -name "*.h" -newermt "5 minutes ago" 2>/dev/null | wc -l)
if [[ $RECENT_HEADER_CHANGES -gt 0 ]] && [[ -f "CMakeCache.txt" ]]; then
    echo "Recent header file changes detected, cleaning build cache..."
    rm -f CMakeCache.txt
    NEED_RECONFIGURE=true
fi

# Configure with CMake if needed
if [[ "$NEED_RECONFIGURE" == "true" ]]; then
    echo "Configuring with CMake..."
    cmake ..
fi

# Build the project
echo "Building project with make -j$(nproc)..."
make -j$(nproc)

# Check if build was successful
if [[ $? -ne 0 ]]; then
    echo "Build failed!"
    exit 1
fi

echo "Build completed successfully!"

echo "Starting mujoco simulation node..."
echo "Press Ctrl+C to stop the mujoco simulation node"

# Run the mujoco simulation node
nixGLIntel ./mobile_aloha_mujoco