"""Build configuration for the SymNMF C extension module.
Defines the `symnmfmodule` extension built from C sources.
"""

from setuptools import setup, Extension

module = Extension(
    'symnmfmodule',
    sources=['symnmfmodule.c', 'symnmf_utils.c']
)

setup(
    name='symnmfmodule',
    version='1.0',
    description='C extension for Symmetric NMF algorithm and matrix computations',
    ext_modules=[module]
)
