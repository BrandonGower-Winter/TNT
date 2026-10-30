import numpy as np
from setuptools import setup, Extension
from Cython.Build import cythonize
import os
import sys

# Default flags
compile_args = ['-O3']
link_args = []
include_dirs = [np.get_include()]
library_dirs = []

if sys.platform == "win32":
    compile_args += ['/openmp']
elif sys.platform == "darwin":  # macOS logic
    # Check for Homebrew libomp paths
    # Apple Silicon (default)
    omp_path = "/opt/homebrew/opt/libomp"
    if not os.path.exists(omp_path):
        # Intel Mac / alternative path
        omp_path = "/usr/local/opt/libomp"

    if os.path.exists(omp_path):
        compile_args += ['-Xpreprocessor', '-fopenmp']
        link_args += ['-lomp']
        include_dirs += [os.path.join(omp_path, "include")]
        library_dirs += [os.path.join(omp_path, "lib")]
    else:
        print("Warning: libomp not found. Compiling without OpenMP.")
else:  # Linux
    compile_args += ['-fopenmp']
    link_args += ['-fopenmp']

ext_modules = [
    Extension(
        "_tree",
        ["_tree.pyx"],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )
]

setup(
    name="Cython Fast Stable Tree",
    ext_modules=cythonize(ext_modules, compiler_directives={'language_level': "3"}),
)