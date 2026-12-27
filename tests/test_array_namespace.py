"""Array API consumers obtain the namespace from their input, including while tracing."""

import numpy as np
import pytest

from autograd import grad
from autograd.test_util import check_grads


@pytest.mark.parametrize("operation", ["inv", "solve", "det", "slogdet"])
def test_namespace_linalg(operation):
    def f(x):
        xp = x.__array_namespace__()
        if operation == "solve":
            return xp.sum(xp.linalg.solve(x, xp.ones(2)))
        if operation == "slogdet":
            return xp.linalg.slogdet(x)[1]
        return xp.sum(getattr(xp.linalg, operation)(x))

    check_grads(f, modes=["rev"])(np.array([[3.0, 1.0], [1.0, 2.0]]))


def test_namespace_fft():
    def energy(x):
        xp = x.__array_namespace__()
        y = xp.fft.fft(x, axis=0, norm="ortho")
        return xp.sum(xp.abs(y) ** 2)

    x = np.array([[2.0, 3.0], [4.0, 1.0]])
    np.testing.assert_allclose(grad(energy)(x), 2 * x)
    check_grads(energy, modes=["rev"])(x)


def test_namespace_fft_round_trip():
    def f(x):
        xp = x.__array_namespace__()
        return xp.fft.irfft(xp.fft.rfft(x))

    check_grads(f, modes=["rev"])(np.array([1.0, 2.0, -1.0, 3.0]))


@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 4)])
def test_namespace_matrix_product(shape):
    def f(x):
        xp = x.__array_namespace__()
        return xp.linalg.matmul(x, xp.linalg.matrix_transpose(x))

    check_grads(f)(np.arange(np.prod(shape), dtype=float).reshape(shape) / 10)


def test_namespace_keeps_composite_linalg_operations():
    # NumPy can compose operations on boxes even when the corresponding
    # linalg primitive has no registered derivative.
    def f(x):
        xp = x.__array_namespace__()
        return xp.sum(xp.linalg.matrix_power(x, 2))

    x = np.array([[3.0, 1.0], [1.0, 2.0]])
    np.testing.assert_allclose(grad(f)(x), [[8.0, 7.0], [7.0, 6.0]])


def test_namespace_keeps_fft_helpers():
    def f(x):
        xp = x.__array_namespace__()
        return xp.sum(x * xp.fft.fftfreq(x.shape[0]))

    x = np.arange(4.0)
    np.testing.assert_allclose(grad(f)(x), np.fft.fftfreq(4))
