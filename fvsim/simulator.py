"""Fully implicit single-phase, slightly compressible flow.

Mass balance for cell i (fluid of constant viscosity, small constant total compressibility):

    phi ct V_i dp_i/dt + sum_j T_ij (p_i - p_j) + q_i = 0

Backward Euler in time gives one sparse linear system per step:

    (S / dt + T + D_J) p^{n+1} = (S / dt) p^n + J p_bhp - q_rate

S is the diagonal storage, T the flow matrix, D_J the well indices of pressure-controlled wells.
Backward Euler is unconditionally stable, so the time step can grow geometrically as the
pressure transient slows down. Because each row of T sums to zero and boundaries are closed,
the scheme conserves mass exactly: produced volume = sum of S (p_initial - p).
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .transmissibility import flow_matrix


@dataclass
class Results:
    t: np.ndarray                         # report times [s]
    rate: dict                            # well name -> production rate at each time [m^3/s]
    p_wf: dict                            # well name -> bottomhole pressure at each time [Pa]
    cumulative: dict                      # well name -> cumulative production [m^3]
    perf_rates: dict                      # well name -> (n_times, n_perfs) rates [m^3/s]
    snapshots: dict = field(default_factory=dict)  # time [s] -> pressure array (ny, nx) [Pa]
    p_final: np.ndarray | None = None     # pressure at t_end, flattened [Pa]


def _time_steps(t_end, dt0, dt_max, growth, output_times):
    """Step sizes that grow geometrically and land exactly on every output time."""
    marks = sorted({float(t) for t in output_times if 0 < t < t_end} | {float(t_end)})
    steps, t, dt = [], 0.0, dt0
    for mark in marks:
        while t < mark - 1e-9 * max(1.0, mark):
            step = min(dt, mark - t)
            steps.append(step)
            t += step
            if step == dt:
                dt = min(dt * growth, dt_max)
    return np.array(steps)


def simulate(res, wells, p_init, t_end, dt0, dt_max, growth=1.25, output_times=()):
    """Run the simulation and return a Results object.

    res          : Reservoir
    wells        : list of Well
    p_init       : initial pressure, scalar or array [Pa]
    t_end        : end time [s]
    dt0, dt_max  : first and largest time step [s]
    growth       : time-step growth factor per step
    output_times : times [s] at which to store the full pressure field
    """
    g = res.grid
    T = flow_matrix(res)
    S = res.storage
    p = np.broadcast_to(np.asarray(p_init, dtype=float), (g.n,)).copy()
    p0 = p.copy()

    d_J = np.zeros(g.n)
    b_well = np.zeros(g.n)
    for w in wells:
        if w.control == "bhp":
            np.add.at(d_J, w.cells, w.J)
            np.add.at(b_well, w.cells, w.J * w.target)
        else:
            b_well[w.cells[0]] -= w.target

    steps = _time_steps(t_end, dt0, dt_max, growth, output_times)
    want = sorted(float(t) for t in output_times)
    lu_cache = {}

    times = np.empty(steps.size)
    rate = {w.name: np.empty(steps.size) for w in wells}
    p_wf = {w.name: np.empty(steps.size) for w in wells}
    perf = {w.name: np.empty((steps.size, w.cells.size)) for w in wells}
    snapshots = {}

    t = 0.0
    for n, dt in enumerate(steps):
        key = float(dt)
        lu = lu_cache.get(key)
        if lu is None:
            if len(lu_cache) > 4:
                lu_cache.clear()
            A = (T + sp.diags(S / dt + d_J)).tocsc()
            lu = spla.splu(A)
            lu_cache[key] = lu
        p = lu.solve(S / dt * p + b_well)
        t += dt
        times[n] = t

        for w in wells:
            if w.control == "bhp":
                q_perf = w.J * (p[w.cells] - w.target)
                bhp = w.target
            else:
                q_perf = np.array([w.target])
                bhp = p[w.cells[0]] - w.target / w.J[0]
            perf[w.name][n] = q_perf
            rate[w.name][n] = q_perf.sum()
            p_wf[w.name][n] = bhp

        for tw in want:
            if abs(t - tw) <= 1e-6 * max(1.0, tw):
                snapshots[tw] = p.reshape(g.ny, g.nx).copy()

    cumulative = {}
    for name, q in rate.items():
        cumulative[name] = np.cumsum(q * steps)  # backward Euler: rate at end of step times step

    out = Results(times, rate, p_wf, cumulative, perf, snapshots, p.copy())
    out.storage_check = float(np.sum(S * (p0 - p)))  # should equal total cumulative production
    return out
