"""Offshore multi-turbine SCADA wake power batch reduction package."""

from .coordinator import FarmCoordinator, load_defaults_config

__all__ = ["FarmCoordinator", "load_defaults_config"]
__version__ = "0.1.0"
