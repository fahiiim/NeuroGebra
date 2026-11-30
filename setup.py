"""
Legacy setup.py for backward compatibility.

The primary build configuration is in pyproject.toml.
"""

from setuptools import setup

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

if __name__ == "__main__":
    setup()
