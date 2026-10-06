"""Point-estimate baselines (the thing to beat)."""
from .plugin import PluginMLE, PluginMLEBiasCorrected

__all__ = ["PluginMLE", "PluginMLEBiasCorrected"]
