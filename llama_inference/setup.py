from pybind11.setup_helpers import Pybind11Extension, build_ext
from pybind11 import get_cmake_dir
import pybind11
from setuptools import setup, Extension
import os
import subprocess
import sys

# Find CUDA
def find_cuda():
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if not cuda_home:
        # Try to find CUDA
        try:
            result = subprocess.run(['which', 'nvcc'], capture_output=True, text=True)
            if result.returncode == 0:
                nvcc_path = result.stdout.strip()
                cuda_home = os.path.dirname(os.path.dirname(nvcc_path))
        except:
            pass
    
    if not cuda_home:
        raise RuntimeError("CUDA not found. Please set CUDA_HOME or CUDA_PATH")
    
    return cuda_home

cuda_home = find_cuda()
cuda_include = os.path.join(cuda_home, 'include')
cuda_lib = os.path.join(cuda_home, 'lib64')

# Extension module
ext_modules = [
    Pybind11Extension(
        "llama_inference",
        [
            "src/python_bindings.cpp",
        ],
        include_dirs=[
            "include",
            cuda_include,
            pybind11.get_include(),
        ],
        libraries=['cudart', 'cublas'],
        library_dirs=[cuda_lib],
        language='c++',
        cxx_std=17,
        extra_compile_args=[
            '-O3',
            '-Wall',
            '-Wextra',
        ],
    ),
]

# For CUDA files, we need to use CMake
# This is a simplified setup - in production, use CMake for full CUDA support
setup(
    name="llama_inference",
    version="0.1.0",
    author="LLaMA Inference Engine",
    description="LLaMA-7B C++/CUDA Inference Engine with Python bindings",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.8",
)

