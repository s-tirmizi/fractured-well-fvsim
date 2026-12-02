"""Multi-fractured horizontal well in a 2D plan-view model.

The horizontal well runs along x through the middle row of the grid. Each hydraulic fracture is a
vertical plane perpendicular to the well, fully penetrating the layer, represented as a one-cell-
wide column of high-permeability cells. A fracture of width w and permeability k_f has
conductivity F_c = k_f w; spreading it over a cell of width dx gives an equivalent permeability

    k_eff = F_c / dx,

which keeps the flow capacity along the fracture correct. The well is cased and perforated only
where it crosses a fracture, so it produces only through the fractures.
"""

from dataclasses import dataclass

import numpy as np

from .grid import Grid2D, Reservoir
from .wells import Well, horizontal_well_index


@dataclass
class FractureDesign:
    n_fractures: int          # number of fractures along the lateral
    half_length: float        # fracture half-length x_f [m]
    lateral_length: float     # completed lateral length [m]
    conductivity: float       # fracture conductivity F_c = k_f * w [m^3]


def fracture_cells(grid: Grid2D, design: FractureDesign):
    """Column index of each fracture, well row, and the rows each fracture covers."""
    if design.lateral_length / design.n_fractures < grid.dx:
        raise ValueError("fracture spacing is smaller than one cell")
    j_well = grid.ny // 2
    x_mid = 0.5 * grid.nx * grid.dx
    x0 = x_mid - 0.5 * design.lateral_length
    spacing = design.lateral_length / design.n_fractures
    x_frac = x0 + (np.arange(design.n_fractures) + 0.5) * spacing
    cols = np.floor(x_frac / grid.dx).astype(int)
    if np.unique(cols).size != cols.size:
        raise ValueError("two fractures fall in the same column; refine the grid")
    m = int(round(design.half_length / grid.dy))
    rows = np.arange(j_well - m, j_well + m + 1)
    if rows.min() < 0 or rows.max() >= grid.ny:
        raise ValueError("fractures extend past the grid")
    return cols, j_well, rows


def build_fractured_well(grid, k_matrix, phi, ct, mu, design, p_bhp, rw=0.1, kz_ratio=1.0):
    """Reservoir with fractures embedded in the permeability field, and the producing well.

    Returns (reservoir, well, fracture_mask).
    """
    cols, j_well, rows = fracture_cells(grid, design)
    k_eff = design.conductivity / grid.dx
    kx = np.full((grid.ny, grid.nx), k_matrix)
    mask = np.zeros((grid.ny, grid.nx), dtype=bool)
    for c in cols:
        mask[rows, c] = True
    kx[mask] = k_eff
    ky = kx.copy()
    kz = np.where(mask, k_eff, k_matrix * kz_ratio)
    res = Reservoir(grid, kx, ky, phi, ct, mu, kz=kz)

    cells = [grid.index(c, j_well) for c in cols]
    J = [horizontal_well_index(res, c, j_well, rw) for c in cols]
    well = Well("producer", cells, J, control="bhp", target=p_bhp,
                meta={"cols": cols, "row": j_well, "design": design})
    return res, well, mask
