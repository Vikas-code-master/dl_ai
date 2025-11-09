#!/bin/bash
# Build script for LLaMA inference engine

set -e

echo "Building LLaMA Inference Engine..."

# Check for CUDA
if ! command -v nvcc &> /dev/null; then
    echo "Error: nvcc not found. Please install CUDA."
    exit 1
fi

# Check for CMake
if ! command -v cmake &> /dev/null; then
    echo "Error: cmake not found. Please install CMake 3.20+."
    exit 1
fi

# Create build directory
mkdir -p build
cd build

# Configure with CMake
echo "Configuring with CMake..."
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build
echo "Building..."
make -j$(nproc)

echo "Build complete!"
echo "Python module location: $(pwd)/llama_inference*.so"

