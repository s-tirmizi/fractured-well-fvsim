"""Peaceman well model.

A grid cell is much larger than the wellbore, so the cell pressure is not the wellbore pressure.
Peaceman (1978, 1983) showed that the pressure of a cell containing a well equals the steady
radial-flow pressure at an equivalent radius r_eq (about 0.2 dx for a square cell). The well rate
is then
    q = J (p_cell - p_wf),   J = 2 pi k L / (mu (ln(r_eq / r_w) + s)).
"""

from dataclasses import dataclass, field

import numpy as np


def peaceman_radius(d1, d2, k1, k2):
    """Equivalent radius for a well perpendicular to the plane of cell sides d1, d2.

    k1 is the permeability along d1, k2 along d2. Anisotropic form of Peaceman (1983):
        r_eq = 0.28 sqrt( sqrt(k2/k1) d1^2 + sqrt(k1/k2) d2^2 ) / ( (k2/k1)^0.25 + (k1/k2)^0.25 ).
    For a square isotropic cell this reduces to 0.198 d.
    """
    r = k2 / k1
    return 0.28 * np.sqrt(np.sqrt(r) * d1**2 + np.sqrt(1.0 / r) * d2**2) / (r**0.25 + r**-0.25)


def well_index(d1, d2, k1, k2, length, mu, rw, skin=0.0):
    """Productivity index J [m^3/(Pa.s)] of one perforated cell."""
    req = peaceman_radius(d1, d2, k1, k2)
    k = np.sqrt(k1 * k2)
    return 2.0 * np.pi * k * length / (mu * (np.log(req / rw) + skin))


def vertical_well_index(res, i, j, rw, skin=0.0):
    """J for a vertical well fully penetrating cell (i, j)."""
    g = res.grid
    return well_index(g.dx, g.dy, res.kx[j, i], res.ky[j, i], g.h, res.mu, rw, skin)


def horizontal_well_index(res, i, j, rw, skin=0.0):
    """J for a horizontal well running along x through cell (i, j), centred in the layer.

    The well axis is x, so the cross-section that matters is (dy, h) with permeabilities (ky, kz),
    and the perforated length is dx.
    """
    g = res.grid
    return well_index(g.dy, g.h, res.ky[j, i], res.kz[j, i], g.dx, res.mu, rw, skin)


@dataclass
class Well:
    """A well connected to one or more cells.

    control = "bhp":  target is the bottomhole pressure [Pa]; any number of perforations.
    control = "rate": target is the production rate [m^3/s, positive = production];
                      one perforation only (the rate is applied as a source in that cell).
    """

    name: str
    cells: list
    J: np.ndarray
    control: str
    target: float
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.cells = np.atleast_1d(np.asarray(self.cells, dtype=int))
        self.J = np.atleast_1d(np.asarray(self.J, dtype=float))
        if self.control not in ("bhp", "rate"):
            raise ValueError("control must be 'bhp' or 'rate'")
        if self.control == "rate" and self.cells.size != 1:
            raise ValueError("rate-controlled wells must have exactly one perforation")
        if self.J.size != self.cells.size:
            raise ValueError("one J per perforated cell")
