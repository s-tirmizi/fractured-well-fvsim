# fractured-well-fvsim

A small finite-volume reservoir simulator in Python for single-phase flow to a multi-fractured
horizontal well, verified against analytical solutions and used to study how fracture spacing
and half-length control production.

![Pressure depletion around a fractured horizontal well](figures/pressure_depletion.gif)

## What it does

- Solves single-phase, slightly compressible flow on a 2D Cartesian grid with a fully implicit
  (backward Euler) finite-volume scheme and two-point fluxes with harmonic-mean transmissibilities.
- Connects wells to the grid with the **Peaceman well model**, for vertical wells and for
  horizontal wells, with anisotropic equivalent radius.
- Represents hydraulic fractures as one-cell-wide columns with equivalent permeability
  $k_{eff} = F_c / \Delta x$, which preserves the fracture conductivity $F_c = k_f w_f$.
- Produces the well at constant bottomhole pressure through perforations at the fractures only.

The code is about 450 lines, including comments, in [`fvsim/`](fvsim), uses only NumPy, SciPy and Matplotlib, and runs
a 31,000-cell, 10-year case in a few seconds.

## Governing equations

Mass balance for a slightly compressible fluid in a layer of thickness $h$:

$$\phi c_t \frac{\partial p}{\partial t} = \nabla \cdot \left( \frac{k}{\mu} \nabla p \right) - q$$

Integrated over each cell and discretized with backward Euler, this gives one sparse linear
system per time step,

$$\left( \frac{S}{\Delta t} + T + D_J \right) p^{n+1} = \frac{S}{\Delta t}\, p^n + J\, p_{wf} - q,$$

with storage $S_i = \phi c_t V_i$, flow matrix $T$ built from face transmissibilities
$T_{ij} = A\, k_{ij} / (\mu\, \Delta x)$, and Peaceman well indices

$$J = \frac{2 \pi k L}{\mu \ln (r_{eq}/r_w)}, \qquad r_{eq} \approx 0.2\, \Delta x .$$

## Verification ([01_verification.ipynb](notebooks/01_verification.ipynb))

A vertical well producing at constant rate in a homogeneous reservoir, compared with the
line-source (Theis) solution:

| check | result |
|---|---|
| reservoir pressure at 50–300 m | within 0.6 % of the analytical solution |
| wellbore pressure, Peaceman model | within 0.1 % |
| wellbore pressure, raw cell pressure (no correction) | 37 % error |
| grid convergence at r = 200 m | second order, 0.36 % → 0.006 % from 40 m to 10 m cells |
| mass balance | produced volume = decompression volume to 1e-11 |

<p float="left">
  <img src="figures/verification_pressure_profile.png" width="49%" />
  <img src="figures/verification_peaceman.png" width="49%" />
</p>

## Fractured horizontal well ([02_fractured_horizontal_well.ipynb](notebooks/02_fractured_horizontal_well.ipynb))

1,000 m lateral, 10 fractures (100 m spacing), 100 m half-length, 50 mD·ft conductivity, in a
5 µD, 30 m thick tight-oil layer. Produced at 2,000 psi bottomhole pressure from 5,000 psi
initial pressure for 10 years. The closed outer boundary corresponds to wells spaced 600 m apart.

![Pressure snapshots](figures/base_case_pressure_snapshots.png)

The rate decline shows the expected flow regimes: an early period limited by flow along the
fractures, linear flow into the fractures (half slope), a steeper decline once neighbouring
fractures interfere (estimated at $t \approx \phi \mu c_t (s/2)^2 / 4k$ ≈ 130 days for 100 m
spacing), and late flattening as rock beyond the fracture tips feeds the drained region.

<img src="figures/base_case_rate_loglog.png" width="60%" />

## Spacing and half-length study ([03_spacing_and_halflength_study.ipynb](notebooks/03_spacing_and_halflength_study.ipynb))

12 runs: 5, 10, 20 and 40 fractures on the same lateral, at 50, 100 and 150 m half-length.

![Cumulative production vs number of fractures](figures/study_cumulative_vs_fractures.png)

For 100 m half-length:

| fractures | spacing | 1-year cumulative | 10-year cumulative |
|---|---|---|---|
| 5 | 200 m | 73 thousand bbl | 269 thousand bbl |
| 10 | 100 m | 137 | 340 |
| 20 | 50 m | 187 | 374 |
| 40 | 25 m | 206 | 391 |

- Doubling the fracture count from 5 to 10 adds 87 % at 1 year but 26 % at 10 years; from 20 to
  40 it adds 10 % and 5 %. Closer fractures drain the same rock sooner rather than reaching new rock.
- Longer fractures keep paying at late time (10 fractures: 264 → 340 → 407 thousand bbl for
  50 → 100 → 150 m half-length), because they contact rock that tighter spacing cannot.

## Limitations

The model is deliberately simple. Fractures are prescribed, planar, identical and fully
penetrating; their geometry does not come from fracture mechanics, and stress shadowing between
fractures during pumping is not modelled. Flow is single-phase above the bubble point, with
constant permeability and no fracture closure. Absolute volumes depend on the illustrative input
values; the trends and the flow-regime behaviour are the point.

## Repository layout

```
fvsim/
  grid.py              grid and rock/fluid properties
  transmissibility.py  two-point flux transmissibilities, sparse flow matrix
  wells.py             Peaceman well model (vertical and horizontal wells)
  simulator.py         implicit time stepping, rates, cumulative production
  fractures.py         fractured horizontal well setup
  analytical.py        line-source solution, radius of investigation
  units.py             unit conversions
notebooks/             verification, base case, parameter study (executed, with outputs)
figures/               figures and animation written by the notebooks
tests/                 pytest suite (mass balance, symmetry, analytical match)
```

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 8 tests, a few seconds
jupyter lab notebooks/              # or open the executed notebooks directly on GitHub
```

## References

- Peaceman, D. W. (1978). Interpretation of well-block pressures in numerical reservoir
  simulation. *SPE Journal*, 18(3), 183–194.
- Peaceman, D. W. (1983). Interpretation of well-block pressures in numerical reservoir simulation
  with nonsquare grid blocks and anisotropic permeability. *SPE Journal*, 23(3), 531–543.
- Theis, C. V. (1935). The relation between the lowering of the piezometric surface and the rate
  and duration of discharge of a well using ground-water storage. *Transactions, AGU*, 16(2).
- Aziz, K., and Settari, A. (1979). *Petroleum Reservoir Simulation*. Applied Science Publishers.
