"""Daily climate downscaling and bias correction."""
from .core import Corrector
from .pipeline import run
from .spatial import bilinear
__version__="0.1.0"
__all__=["Corrector","run","bilinear"]
