# Simple Makefile for quick compilation test
CXX = g++
NVCC = nvcc
CUDA_PATH ?= /usr/local/cuda
CUDA_INC = $(CUDA_PATH)/include
CUDA_LIB = $(CUDA_PATH)/lib64

CXXFLAGS = -std=c++17 -O3 -Wall -I./include -I$(CUDA_INC)
NVCCFLAGS = -std=c++17 -O3 -arch=sm_90 -I./include -I$(CUDA_INC)

# Test compilation
test_compile:
	@echo "Testing header compilation..."
	$(CXX) $(CXXFLAGS) -c test_build.cpp -o /dev/null
	@echo "Headers compile successfully!"

.PHONY: test_compile

