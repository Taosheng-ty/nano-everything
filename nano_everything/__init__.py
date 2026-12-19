import importlib.metadata

try:
    __version__ = importlib.metadata.version("nano_everything")
except importlib.metadata.PackageNotFoundError:
    pass
