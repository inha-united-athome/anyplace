import os
from setuptools import find_packages, setup
from setuptools.extension import Extension

# Try to import and use Cython, fallback to setuptools if not available
try:
    from Cython.Build import cythonize
    use_cython = True
except ImportError:
    use_cython = False
    print("Warning: Cython not found. Building without Cython extensions.")

try:
    import numpy
    numpy_include_dir = numpy.get_include()
except ImportError:
    print("Warning: NumPy not found. Cannot build Cython extensions.")
    numpy_include_dir = None

dir_path = os.path.dirname(os.path.realpath(__file__))

def read_requirements_file(filename):
    req_file_path = os.path.join(dir_path, filename)
    with open(req_file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

packages = find_packages()
for p in packages:
    assert p == 'anyplace' or p.startswith('anyplace.')

# Only build extensions if Cython and NumPy are available
ext_modules = []
if use_cython and numpy_include_dir:
    triangle_hash_module = Extension(
        'anyplace.utils.mesh_util.triangle_hash',
        sources=[
            os.path.join('anyplace', 'utils', 'mesh_util', 'triangle_hash.pyx'),
        ],
        libraries=['m'],  # Unix-like specific
        include_dirs=[numpy_include_dir],
        language='c++'
    )
    ext_modules = cythonize([triangle_hash_module])

# Setup
setup(
    name='anyplace',
    author='Yuchi (Allan) Zhao',
    license='MIT',
    packages=packages,
    install_requires=read_requirements_file('requirements.txt'),
    ext_modules=ext_modules,
)

