"""Golem -- an expandable agentic harness for local LLMs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("golem")
except PackageNotFoundError:  # not installed (e.g. running from source without install)
    __version__ = "0.0.0+unknown"
