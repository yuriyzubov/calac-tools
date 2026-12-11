"""calac: tools to measure calcium activity in fluorescence traces."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("calac-tools")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"
