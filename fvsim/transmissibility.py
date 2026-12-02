"""Two-point flux transmissibilities and the assembled flow matrix."""

import numpy as np
import scipy.sparse as sp

from .grid import Reservoir


def harmonic_mean(a, b):
    """Harmonic mean of two permeabilities. Zero if either is zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 2.0 * a * b / (a + b)
    return np.nan_to_num(out)


def face_transmissibilities(res: Reservoir):
    """Transmissibilities of the x-faces, shape (ny, nx-1), and y-faces, shape (ny-1, nx) [m^3/(Pa.s)].

    For two cells of equal size sharing a face of area A, the two-point flux is
        q = T (p_left - p_right),   T = A * k_face / (d * mu),
    where k_face is the harmonic mean of the two cell permeabilities. The harmonic mean is the
    series resistance of the two half-cells, so a low-permeability cell controls the flux.
    """
    g = res.grid
    kx_face = harmonic_mean(res.kx[:, :-1], res.kx[:, 1:])
    ky_face = harmonic_mean(res.ky[:-1, :], res.ky[1:, :])
    tx = kx_face * g.dy * g.h / (g.dx * res.mu)
    ty = ky_face * g.dx * g.h / (g.dy * res.mu)
    return tx, ty


def flow_matrix(res: Reservoir) -> sp.csr_matrix:
    """Sparse matrix T such that (T p)_i is the net outflow from cell i to its neighbours.

    Boundaries are no-flow, so every row of T sums to zero: a uniform pressure gives no flow.
    """
    g = res.grid
    tx, ty = face_transmissibilities(res)
    idx = np.arange(g.n).reshape(g.ny, g.nx)
    a = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    b = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    t = np.concatenate([tx.ravel(), ty.ravel()])
    rows = np.concatenate([a, b, a, b])
    cols = np.concatenate([a, b, b, a])
    vals = np.concatenate([t, t, -t, -t])
    return sp.csr_matrix((vals, (rows, cols)), shape=(g.n, g.n))
