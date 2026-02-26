"""
intelligent_scene_analysis_system
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Computer vision pipeline: preprocessing, filtering, feature extraction,
edge detection, geometry, frequency analysis, motion, 3-D reconstruction,
binary ops, detection, and deep learning inference.
"""
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # Package has not been installed yet (e.g., running from source tree).
    __version__ = "0.0.0.dev0"

__all__: list[str] = []
