"""Builds the compiled kernel (src/lynxteds/_kernel.pyx). Everything else is in pyproject.toml.

LYNXTEDS_CHECKED=1 builds with Cython's bounds and initialisation checks ON (for testing; slower).
"""
import os

from Cython.Build import cythonize
from setuptools import Extension, setup

CHECKED = os.environ.get("LYNXTEDS_CHECKED") == "1"

if __name__ == "__main__":
    setup(ext_modules=cythonize(
        [Extension("lynxteds._kernel", ["src/lynxteds/_kernel.pyx"])],
        compiler_directives={"language_level": 3, "boundscheck": CHECKED, "initializedcheck": CHECKED, "wraparound": False,
                             "cdivision": True},
        force=True,                                             # always regenerate the C: a checked build must never leak into a release build
    ))
