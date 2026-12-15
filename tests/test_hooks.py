import gc
import weakref

import pytest

import autograd.numpy as np
from autograd import grad, make_jvp, make_vjp, register_hook
from autograd.tracer import getval


def test_intermediate_hook_receives_accumulated_gradient():
    seen = []

    def fun(x):
        y = x * x
        register_hook(y, seen.append)
        return np.sum(y * 3 + y**2)

    x = np.array([1.0, 2.0, 3.0])
    expected = 3 + 2 * x**2
    assert np.allclose(grad(fun)(x), 2 * x * expected)
    assert len(seen) == 1
    assert np.allclose(seen[0], expected)


def test_hooks_on_root_and_output_in_registration_order():
    seen = []

    def fun(x):
        register_hook(x, lambda g: seen.append(("root", g)))
        y = x**2
        register_hook(y, lambda g: seen.append(("first", g)))
        register_hook(y, lambda g: seen.append(("second", g)))
        return y

    assert grad(fun)(3.0) == 6.0
    assert seen == [("first", 1.0), ("second", 1.0), ("root", 6.0)]


def test_hook_runs_on_each_vjp_and_ignores_return_value():
    seen = []

    def fun(x):
        y = x**2

        def observe(g):
            seen.append(g)
            return 0.0

        register_hook(y, observe)
        return y

    vjp, value = make_vjp(fun)(3.0)
    assert value == 9.0
    assert seen == []
    assert vjp(2.0) == 12.0
    assert vjp(4.0) == 24.0
    assert seen == [2.0, 4.0]


def test_hook_ignores_unused_values_and_forward_mode():
    seen = []

    def fun(x):
        unused = x**2
        register_hook(unused, seen.append)
        return x + 1

    register_hook(3.0, seen.append)
    assert grad(fun)(3.0) == 1.0
    value, tangent = make_jvp(fun)(3.0)(2.0)
    assert (value, tangent) == (4.0, 2.0)
    assert seen == []


def test_hook_preserves_higher_order_derivatives():
    seen = []

    def fun(x):
        y = x**2
        register_hook(y, lambda g: seen.append(getval(g)))
        return y**2

    assert grad(grad(fun))(3.0) == 108.0
    assert seen
    assert all(np.isfinite(g) for g in seen)


def test_hook_callback_is_released_with_graph():
    class Observer:
        def __call__(self, g):
            pass

    observer = Observer()
    reference = weakref.ref(observer)

    def fun(x):
        register_hook(x, observer)
        return x**2

    vjp, _ = make_vjp(fun)(2.0)
    del observer
    assert reference() is not None
    assert vjp(1.0) == 4.0
    del vjp
    gc.collect()
    assert reference() is None


def test_hook_requires_callable():
    with pytest.raises(TypeError, match="callable"):
        register_hook(2.0, None)
