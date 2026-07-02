from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

extensions = [
    Extension(
        "simulaciones_cython",
        ["simulaciones_cython.pyx"],
        extra_compile_args=["-fopenmp", "-O3"],
        extra_link_args=["-fopenmp"],
    )
]

setup(
    ext_modules=cythonize(extensions, language_level="3"),
    include_dirs=[numpy.get_include()],
)