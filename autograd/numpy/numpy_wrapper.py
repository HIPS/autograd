import warnings

import numpy as _np
from numpy._core.einsumfunc import _parse_einsum_input

from autograd import builtins
from autograd.extend import notrace_primitive, primitive
from autograd.tracer import getval as _getval

numpy_version = _np.__version__

notrace_functions = [_np.ndim, _np.shape, _np.iscomplexobj, _np.result_type]


def wrap_intdtype(cls):
    class IntdtypeSubclass(cls):
        __new__ = notrace_primitive(cls.__new__)

    return IntdtypeSubclass


def wrap_namespace(old, new):
    unchanged_types = {float, int, type(None), type}
    # Concrete integer dtypes need a notrace __new__. Leave abstract
    # bases such as integer alone so issubdtype(np.int32, np.integer)
    # keeps working (see #551); type(obj) is type then copies them through
    # unchanged_types.
    int_types = {_np.int8, _np.int16, _np.int32, _np.int64}
    obj_to_wrapped = []
    for name, obj in old.items():
        # Map multiple names of the same object (e.g. conj/conjugate)
        # to the same wrapped object
        for mapped_obj, wrapped in obj_to_wrapped:
            if mapped_obj is obj:
                new[name] = wrapped
                break
        else:
            if obj in notrace_functions:
                wrapped = notrace_primitive(obj)
            elif callable(obj) and type(obj) is not type:
                wrapped = primitive(obj)
            elif type(obj) is type and obj in int_types:
                wrapped = wrap_intdtype(obj)
            elif type(obj) in unchanged_types:
                new[name] = obj
                continue
            else:
                continue
            new[name] = wrapped
            obj_to_wrapped.append((obj, wrapped))


wrap_namespace(_np.__dict__, globals())

# ----- Special treatment of list-input functions -----


@primitive
def concatenate_args(axis, *args):
    return _np.concatenate(args, axis).view(ndarray)


concatenate = lambda arr_list, axis=0: concatenate_args(axis, *arr_list)
vstack = row_stack = lambda tup: concatenate([atleast_2d(_m) for _m in tup], axis=0)


def hstack(tup):
    arrs = [atleast_1d(_m) for _m in tup]
    if arrs[0].ndim == 1:
        return concatenate(arrs, 0)
    return concatenate(arrs, 1)


def block(arrays):
    has_boxes = False

    def unbox(part):
        nonlocal has_boxes
        if isinstance(part, list):
            return [unbox(item) for item in part]
        value = _getval(part)
        if value is not part:
            has_boxes = True
        return value

    values = unbox(arrays)
    if not has_boxes:
        return _np.block(arrays)

    # Use unboxed values only for layout, then concatenate the original traced parts.
    from numpy._core.shape_base import _block_setup

    _, list_ndim, result_ndim, _ = _block_setup(values)

    def assemble(parts, depth):
        if depth == 0:
            return array(parts, ndmin=result_ndim, copy=None if list_ndim else True)
        return concatenate([assemble(part, depth - 1) for part in parts], axis=-depth)

    return assemble(arrays, list_ndim)


def column_stack(tup):
    arrays = []
    for v in tup:
        arr = array(v)
        if arr.ndim < 2:
            arr = array(arr, ndmin=2).T
        arrays.append(arr)
    return concatenate(arrays, 1)


def array(A, *args, **kwargs):
    t = builtins.type(A)
    if t in (list, tuple):
        return array_from_args(args, kwargs, *map(array, A))
    else:
        return _array_from_scalar_or_array(args, kwargs, A)


def wrap_if_boxes_inside(raw_array, slow_op_name=None):
    if raw_array.dtype is _np.dtype("O"):
        if slow_op_name:
            warnings.warn(f"{slow_op_name} is slow for array inputs. np.concatenate() is faster.")
        return array_from_args((), {}, *raw_array.ravel()).reshape(raw_array.shape)
    else:
        return raw_array


@primitive
def _array_from_scalar_or_array(array_args, array_kwargs, scalar):
    return _np.array(scalar, *array_args, **array_kwargs)


@primitive
def array_from_args(array_args, array_kwargs, *args):
    return _np.array(args, *array_args, **array_kwargs)


def select(condlist, choicelist, default=0):
    raw_array = _np.select(list(condlist), list(choicelist), default=default)
    return array(list(raw_array.ravel())).reshape(raw_array.shape)


def stack(arrays, axis=0):
    # this code is basically copied from numpy/core/shape_base.py's stack
    # we need it here because we want to re-implement stack in terms of the
    # primitives defined in this file

    arrays = [array(arr) for arr in arrays]
    if not arrays:
        raise ValueError("need at least one array to stack")

    shapes = {arr.shape for arr in arrays}
    if len(shapes) != 1:
        raise ValueError("all input arrays must have the same shape")

    result_ndim = arrays[0].ndim + 1
    if not -result_ndim <= axis < result_ndim:
        raise IndexError(f"axis {axis} out of bounds [-{result_ndim}, {result_ndim})")
    if axis < 0:
        axis += result_ndim

    sl = (slice(None),) * axis + (None,)
    return concatenate([arr[sl] for arr in arrays], axis=axis)


def append(arr, values, axis=None):
    # this code is basically copied from numpy/lib/function_base.py's append
    arr = array(arr)
    if axis is None:
        if ndim(arr) != 1:
            arr = ravel(arr)
        values = ravel(array(values))
        axis = ndim(arr) - 1
    return concatenate((arr, values), axis=axis)


# ----- Enable functions called using [] ----


class r_class:
    def __getitem__(self, args):
        raw_array = _np.r_[args]
        return wrap_if_boxes_inside(raw_array, slow_op_name="r_")


r_ = r_class()


class c_class:
    def __getitem__(self, args):
        raw_array = _np.c_[args]
        return wrap_if_boxes_inside(raw_array, slow_op_name="c_")


c_ = c_class()


# ----- misc -----
@primitive
def make_diagonal(D, offset=0, axis1=0, axis2=1):
    # Numpy doesn't offer a complement to np.diagonal: a function to create new
    # diagonal arrays with extra dimensions. We need such a function for the
    # gradient of np.diagonal and it's also quite handy to have. So here it is.
    if not (offset == 0 and axis1 == -1 and axis2 == -2):
        raise NotImplementedError("Currently make_diagonal only supports offset=0, axis1=-1, axis2=-2")

    # We use a trick: calling np.diagonal returns a view on the original array,
    # so we can modify it in-place. (only valid for numpy version >= 1.10.)
    new_array = _np.zeros(D.shape + (D.shape[-1],))
    new_array_diag = _np.diagonal(new_array, offset=0, axis1=-1, axis2=-2)
    new_array_diag.flags.writeable = True
    new_array_diag[:] = D
    return new_array


@notrace_primitive
def metadata(A):
    return _np.shape(A), _np.ndim(A), _np.result_type(A), _np.iscomplexobj(A)


@notrace_primitive
def parse_einsum_input(*args):
    return _parse_einsum_input(args)


# Wrapped above
_astype = astype


# Store the primitive-wrapped mean for internal use
_primitive_mean = mean


def mean(a, *args, **kwargs):
    """Wrapper that converts list/tuple to array before computing mean.

    This is needed because numpy's internal mean implementation calls
    float() on the result, which fails for ArrayBox objects.
    """
    if builtins.type(a) in (list, tuple):
        a = array(a)
    return _primitive_mean(a, *args, **kwargs)


_primitive_std = std
_primitive_var = var


def std(a, *args, **kwargs):
    if builtins.type(a) in (list, tuple):
        a = array(a)
    return _primitive_std(a, *args, **kwargs)


def var(a, *args, **kwargs):
    if builtins.type(a) in (list, tuple):
        a = array(a)
    return _primitive_var(a, *args, **kwargs)
