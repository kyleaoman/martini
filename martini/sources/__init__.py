"""Provide classes to load many simulation data formats and create an HI source."""

# generic source class:
from .sph_source import SPHSource, EmptySourceWarning

# toolkit-specific source classes:
from .so_source import SOSource
from .swiftgalaxy_source import SWIFTGalaxySource

# simulation-specific source classes:
from .colibre_source import ColibreSource
from .eagle_source import EAGLESource
from .magneticum_source import MagneticumSource
from .simba_source import SimbaSource
from .tng_source import TNGSource
from .fire_source import FIRESource
from .combined_source import CombinedSource

__all__ = [
    "SPHSource",
    "EmptySourceWarning",
    "SOSource",
    "SWIFTGalaxySource",
    "ColibreSource",
    "EAGLESource",
    "MagneticumSource",
    "SimbaSource",
    "TNGSource",
    "FIRESource",
    "CombinedSource",
]
