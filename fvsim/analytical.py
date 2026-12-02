"""Analytical solutions used to verify the simulator."""

import numpy as np
from scipy.special import exp1


def line_source_pressure(r, t, q, k, h, mu, phi, ct, p_i):
    """Pressure around a vertical well producing at constant rate q in an infinite reservoir.

    Theis / line-source solution of the radial diffusivity equation:
        p(r, t) = p_i - q mu / (4 pi k h) * E1( phi mu ct r^2 / (4 k t) ),
    where E1 is the exponential integral. Valid while the pressure transient has not reached
    any boundary.
    """
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    x = phi * mu * ct * r**2 / (4.0 * k * t)
    return p_i - q * mu / (4.0 * np.pi * k * h) * exp1(x)


def radius_of_investigation(t, k, mu, phi, ct):
    """Distance the pressure transient has travelled, r ~ sqrt(4 k t / (phi mu ct))."""
    return np.sqrt(4.0 * k * t / (phi * mu * ct))
