"""State-space estimation: separate the true spread from observation noise."""
from .elliott import ElliottKalman

__all__ = ["ElliottKalman"]
