from importlib.metadata import version

from . import pp, tl
from .parameters import RectangleAdvancedParameters
from .rectangle import load_tutorial_data, rectangle
from .result_file import read_result, write_result

__all__ = ["pp", "tl", "RectangleAdvancedParameters", "load_tutorial_data", "rectangle", "read_result", "write_result"]

__version__ = version("rectanglepy")
