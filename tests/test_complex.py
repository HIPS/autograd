import pytest

import autograd.numpy as np
import autograd.numpy.random as npr
from autograd import grad, make_jvp, make_vjp
from autograd.test_util import check_grads

npr.seed(1)


def test_real_type():
    fun = lambda x: np.sum(np.real(x))
    df = grad(fun)
    assert np.isrealobj(df(2.0))
    assert np.iscomplexobj(df(1.0j))


def test_real_if_close_type():
    fun = lambda x: np.sum(np.real(x))
    df = grad(fun)
    assert np.isrealobj(df(1.0))
    assert np.iscomplexobj(df(1.0j))


def test_angle_real():
    fun = lambda x: np.angle(x)
    d_fun = lambda x: grad(fun)(x)
    check_grads(fun)(npr.rand())
    check_grads(d_fun)(npr.rand())


def test_angle_complex():
    fun = lambda x: np.angle(x)
    d_fun = lambda x: grad(fun)(x)
    check_grads(fun)(npr.rand() + 1j * npr.rand())
    check_grads(d_fun)(npr.rand() + 1j * npr.rand())


@pytest.mark.parametrize(
    "call_angle",
    [
        lambda x: np.angle(x, False),
        lambda x: np.angle(x, True),
        lambda x: np.angle(x, deg=False),
        lambda x: np.angle(x, deg=True),
    ],
)
@pytest.mark.parametrize(
    "x",
    [
        0.7,
        -0.7,
        1.0 + 2.0j,
        np.array([0.5, -1.2]),
        np.array([1.0 + 2.0j, -0.5 + 0.8j]),
    ],
)
def test_angle_deg(call_angle, x):
    d_fun = lambda z: grad(lambda w: np.sum(call_angle(w)))(z)
    check_grads(call_angle)(x)
    check_grads(d_fun)(x)


def test_angle_deg_values():
    z = 1.0 + 2.0j
    scale = 180.0 / np.pi
    vjp_rad = make_vjp(lambda x: np.angle(x, deg=False))(z)[0](1.0)
    vjp_deg = make_vjp(lambda x: np.angle(x, deg=True))(z)[0](1.0)
    jvp_rad = make_jvp(lambda x: np.angle(x, deg=False))(z)(1.0j)[1]
    jvp_deg = make_jvp(lambda x: np.angle(x, deg=True))(z)(1.0j)[1]

    assert np.allclose(vjp_rad, (-2.0 - 1.0j) / 5.0)
    assert np.allclose(vjp_deg, (-2.0 - 1.0j) * scale / 5.0)
    assert np.allclose(jvp_rad, 1.0 / 5.0)
    assert np.allclose(jvp_deg, scale / 5.0)


def test_abs_real():
    fun = lambda x: np.abs(x)
    d_fun = lambda x: grad(fun)(x)
    check_grads(fun)(1.1)
    check_grads(d_fun)(2.1)


def test_abs_complex():
    fun = lambda x: np.abs(x)
    d_fun = lambda x: grad(fun)(x)
    check_grads(fun)(1.1 + 1.2j)
    check_grads(d_fun)(1.1 + 1.3j)
