# Overwrite where to preserve native Python types
import numpy as _np

from autograd.tracer import Box

from . import fft, linalg, numpy_boxes, numpy_jvps, numpy_vjps, numpy_vspaces, numpy_wrapper, random
from .numpy_wrapper import *
from .numpy_wrapper import numpy_version as __version__


def _namespace_extension(module, wrapped):
    """Expose differentiated operations and keep NumPy's other public helpers."""
    from types import ModuleType

    from autograd.core import primitive_jvps, primitive_vjps
    from autograd.tracer import trace_primitives_map

    extension = ModuleType(wrapped.__name__, module.__doc__)
    for name in module.__all__:
        original = getattr(module, name)
        primitive = trace_primitives_map.get(original)
        # Wrapping an entire module would turn composites like matrix_power
        # into primitives without derivative rules. They can operate on boxes.
        if primitive in primitive_vjps or primitive in primitive_jvps:
            setattr(extension, name, getattr(wrapped, name))
        else:
            setattr(extension, name, original)
    return extension


# ArrayBox.__array_namespace__ returns numpy_wrapper. Without these bindings
# its copy of NumPy's lazy __getattr__ returns the unwrapped submodules.
numpy_wrapper.linalg = _namespace_extension(_np.linalg, linalg)
numpy_wrapper.fft = _namespace_extension(_np.fft, fft)

_original_where = numpy_wrapper.where


def _is_np_or_autograd(x):
    if isinstance(x, (Box, _np.ndarray, _np.generic)):
        return True
    if isinstance(x, (list, tuple)):
        for item in x:
            if _is_np_or_autograd(item):
                return True
    return False


def custom_where(condition, *args, **kwargs):
    if not args and not kwargs:
        return _original_where(condition)
    if len(args) + len(kwargs.keys()) != 2:
        raise ValueError("either both or neither of x and y should be given")
    x = args[0] if len(args) > 0 else kwargs.get("x")
    y = args[1] if len(args) > 1 else kwargs.get("y")
    if _is_np_or_autograd(condition) or _is_np_or_autograd(x) or _is_np_or_autograd(y):
        return _original_where(condition, x, y)
    res = _original_where(condition, x, y)
    if isinstance(res, _np.ndarray):
        return res.tolist()
    return res


where = custom_where
numpy_wrapper.where = where
