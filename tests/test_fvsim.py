"""Unit and verification tests. Run with:  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvsim import (FractureDesign, Grid2D, Reservoir, Well, build_fractured_well, flow_matrix,
                   line_source_pressure, peaceman_radius, simulate, vertical_well_index)
from fvsim.units import CP, DAY, FT, MD, PSI


def homogeneous(n=41, dx=10.0, k=10 * MD):
    g = Grid2D(n, n, dx, dx, 10.0)
    return g, Reservoir(g, k, k, 0.2, 1e-9, 1e-3)


def test_peaceman_radius_square_isotropic():
    assert peaceman_radius(10.0, 10.0, 1.0, 1.0) == pytest.approx(1.98, rel=1e-3)


def test_peaceman_radius_symmetric_in_axes():
    assert peaceman_radius(10.0, 20.0, 1.0, 4.0) == pytest.approx(peaceman_radius(20.0, 10.0, 4.0, 1.0))


def test_flow_matrix_rows_sum_to_zero_and_symmetric():
    g, res = homogeneous(n=7)
    rng = np.random.default_rng(0)
    res.kx = rng.lognormal(0, 1, (g.ny, g.nx)) * MD
    res.ky = res.kx.copy()
    T = flow_matrix(res)
    assert np.allclose(np.asarray(T.sum(axis=1)).ravel(), 0.0, atol=1e-25)
    assert abs(T - T.T).max() < 1e-25


def test_no_wells_pressure_stays_uniform():
    g, res = homogeneous(n=11)
    out = simulate(res, [], 20e6, 1 * DAY, 0.1 * DAY, 0.5 * DAY)
    assert np.allclose(out.p_final, 20e6)


def test_mass_balance_rate_well():
    g, res = homogeneous()
    c = g.nx // 2
    w = Well("w", [g.index(c, c)], [vertical_well_index(res, c, c, 0.1)], "rate", 50 / DAY)
    out = simulate(res, [w], 30e6, 5 * DAY, 0.01 * DAY, 0.5 * DAY)
    assert out.cumulative["w"][-1] == pytest.approx(out.storage_check, rel=1e-9)


def test_line_source_match():
    g, res = homogeneous(n=201)
    c = g.nx // 2
    q, p_i = 100 / DAY, 30e6
    w = Well("w", [g.index(c, c)], [vertical_well_index(res, c, c, 0.1)], "rate", q)
    out = simulate(res, [w], p_i, 5 * DAY, 0.001 * DAY, 0.1 * DAY, output_times=[5 * DAY])
    p_num = out.snapshots[5 * DAY][c, c + 10]
    p_an = line_source_pressure(100.0, 5 * DAY, q, 10 * MD, 10.0, 1e-3, 0.2, 1e-9, p_i)
    assert (p_i - p_num) == pytest.approx(p_i - p_an, rel=0.01)
    pw_an = line_source_pressure(0.1, 5 * DAY, q, 10 * MD, 10.0, 1e-3, 0.2, 1e-9, p_i)
    assert (p_i - out.p_wf["w"][-1]) == pytest.approx(p_i - pw_an, rel=0.01)


def test_fractured_well_symmetry_and_mass_balance():
    g = Grid2D(120, 60, 5.0, 5.0, 30.0)
    d = FractureDesign(4, 50.0, 400.0, 50 * MD * FT)
    res, well, mask = build_fractured_well(g, 0.005 * MD, 0.08, 2.2e-9, 0.5 * CP, d, 2000 * PSI)
    out = simulate(res, [well], 5000 * PSI, 200 * DAY, 0.01 * DAY, 10 * DAY)
    q = out.perf_rates["producer"][-1]
    assert q[0] == pytest.approx(q[-1], rel=1e-6)          # mirror symmetry heel/toe
    assert q[0] > q[1]                                      # end fractures drain more rock
    assert out.cumulative["producer"][-1] == pytest.approx(out.storage_check, rel=1e-9)


def test_fracture_spacing_must_exceed_cell():
    g = Grid2D(50, 40, 10.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        build_fractured_well(g, 1 * MD, 0.1, 1e-9, 1e-3, FractureDesign(100, 50.0, 400.0, 1e-14), 1e6)
