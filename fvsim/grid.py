"""Uniform 2D Cartesian grid and rock/fluid properties for a single-layer reservoir."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid2D:
    """Uniform areal grid of nx * ny cells, each dx * dy in plan and h thick.

    Cells are numbered row by row: n = j * nx + i, with i along x and j along y.
    Arrays of cell properties have shape (ny, nx).
    """

    nx: int
    ny: int
    dx: float
    dy: float
    h: float

    @property
    def n(self) -> int:
        return self.nx * self.ny

    @property
    def cell_volume(self) -> float:
        return self.dx * self.dy * self.h

    def index(self, i: int, j: int) -> int:
        """Global cell number of cell (i, j)."""
        return j * self.nx + i

    def centers(self):
        """Cell-center coordinates X, Y, each of shape (ny, nx)."""
        x = (np.arange(self.nx) + 0.5) * self.dx
        y = (np.arange(self.ny) + 0.5) * self.dy
        return np.meshgrid(x, y)

    def extent(self):
        """(xmin, xmax, ymin, ymax) for matplotlib imshow."""
        return (0.0, self.nx * self.dx, 0.0, self.ny * self.dy)


@dataclass
class Reservoir:
    """Rock and fluid properties on a grid.

    kx, ky : permeability arrays, shape (ny, nx) [m^2]
    phi    : porosity (scalar or (ny, nx) array) [-]
    ct     : total compressibility [1/Pa]
    mu     : fluid viscosity [Pa.s]
    kz     : vertical permeability, used only in the horizontal-well index [m^2]
    """

    grid: Grid2D
    kx: np.ndarray
    ky: np.ndarray
    phi: float | np.ndarray
    ct: float
    mu: float
    kz: np.ndarray | None = None

    def __post_init__(self):
        shape = (self.grid.ny, self.grid.nx)
        self.kx = np.broadcast_to(np.asarray(self.kx, dtype=float), shape).copy()
        self.ky = np.broadcast_to(np.asarray(self.ky, dtype=float), shape).copy()
        if self.kz is None:
            self.kz = self.kx.copy()
        else:
            self.kz = np.broadcast_to(np.asarray(self.kz, dtype=float), shape).copy()
        self.phi = np.broadcast_to(np.asarray(self.phi, dtype=float), shape).copy()

    @property
    def pore_volume(self) -> np.ndarray:
        """Pore volume of each cell, flattened to length n [m^3]."""
        return (self.phi * self.grid.cell_volume).ravel()

    @property
    def storage(self) -> np.ndarray:
        """Storage coefficient phi * ct * V of each cell, flattened [m^3/Pa]."""
        return self.pore_volume * self.ct
