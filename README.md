# Data-Driven Modelling of Turbulent Plasma Dynamics

Using machine learning to discover the equations that govern turbulent plasma, directly from simulation data.

This was an Undergraduate Research Opportunities Programme (UROP) project at the **Imperial College London Plasma Propulsion Laboratory** (summer 2023), carried out by Rohin Nayar and supervised by **Dr Aaron Knoll**, Head of the Laboratory.

![Animated electron density, ion density and plasma potential along a 50 mm xenon discharge over 25 microseconds](docs/figures/plasma_discharge.gif)

*The simulated discharge used in this project: 25 µs of xenon plasma across a 50 mm domain. Electrons collect in the magnetised region (shaded), while the 100 V potential drop accelerates ions towards x = 0.*

## Why this problem

Electric thrusters use electric and magnetic fields to accelerate a plasma. How electrons move across the magnetic field strongly affects how well they work, and turbulence makes that motion hard to predict: classical collision theory and empirical estimates such as Bohm mobility are only approximations.

Particle-in-cell (PIC) simulations capture the behaviour but are expensive, and they produce data rather than an equation. This project asked whether **Sparse Identification of Nonlinear Dynamics (SINDy)** could recover a compact, interpretable model from that data.

## Approach

```mermaid
flowchart LR
    A["PlasmaSim<br/>1D PIC simulation"] --> B["Sample and<br/>scale fields"]
    B --> C["Compute<br/>derivatives"]
    C --> D["Build candidate<br/>library Θ(X)"]
    D --> E["Sparse<br/>regression"]
    E --> F["Discovered<br/>equation"]
    F --> G["Validate on<br/>held-out data"]
    G -. refine library .-> D
```

SINDy assumes that the dynamics depend on only a few terms. It builds a library $\Theta(\mathbf{X})$ of candidate terms, such as fields, products and spatial derivatives, then solves for a coefficient matrix $\Xi$ that is mostly zeros:

```math
\dot{\mathbf{X}} \approx \Theta(\mathbf{X})\,\Xi
```

The terms that survive are the model. The code uses [PySINDy](https://github.com/dynamicslab/pysindy) with a PDE library and sequentially thresholded least squares (STLSQ).

### Choosing the candidate terms

The library is guided by the electron momentum equation, which also underlies classical mobility estimates:

```math
\frac{\partial u_{ex}}{\partial t} + u_{ex}\frac{\partial u_{ex}}{\partial x} + \frac{1}{n_e m_e}\frac{\partial P_e}{\partial x} + \frac{e}{m_e}\left(E_x - u_{ez}B_y\right) + \nu_{eN}u_{ex} = 0
```

Each term is a physical effect: inertia, pressure, electric and magnetic forces, and collisions with neutrals.

## The plasma data

The data comes from PlasmaSim, a 1D particle-in-cell simulator built in Unity. It tracks electrons, ions and neutrals in one spatial dimension with three velocity components.

| Property | Value |
|---|---|
| Propellant | Xenon |
| Domain | 50 mm, 200 grid points |
| Duration | 25 µs, 22,719 snapshots about 1.1 ns apart |
| Potential at the boundaries | 0 V at x = 0, 100 V at x = 50 mm |
| Magnetic field | By = 10 mT between about 17 and 33 mm, zero elsewhere |

### How the plasma evolves

![Space-time maps of electron density, plasma potential, ion axial velocity and electron drift velocity](docs/figures/plasma_fields.png)

*Position against time for four of the simulated fields. Dashed lines mark the magnetised region.*

- **Electron trapping:** mean electron density in the centre of the magnetised region rises from about 1.0 to 2.5 × 10¹⁴ m⁻³ during the run.
- **Ion acceleration:** the potential drop concentrates at the high-voltage side, where ions reach an average of nearly 7 km/s towards x = 0.
- **Unsteady behaviour:** bunches of ions stream out during the first 8 µs, and the potential oscillates before settling.
- **E×B drift:** crossed electric and magnetic fields drive strong electron drifts along z, in opposite directions at the two edges of the magnetised region.

### Phase space

![Phase-space density of ions and electrons at the end of the simulation](docs/figures/phase_space.png)

*Every ion and electron macro-particle in the final snapshot. The ring in the ion plot is a population trapped in the potential well of the magnetised region; the electrons skew towards negative vz near its right-hand edge.*

## Results

### Test case: two-stream instability

The method was first tried on a problem with a known answer. Two electron beams moving through each other are unstable, and roll up into vortices in phase space:

![Four phase-space snapshots of the two-stream instability, from two separate beams to a rolled-up vortex](docs/figures/two_stream_instability.png)

*Velocity against position at four times during the instability.*

The system obeys the Vlasov equation:

```math
\frac{\partial f}{\partial t} + v\frac{\partial f}{\partial x} + \frac{e}{m_e}E\frac{\partial f}{\partial v} = 0
```

From the simulation data, SINDy inferred:

```math
\frac{\partial f}{\partial t} = -0.813\,v\frac{\partial f}{\partial x} - 0.715\,\frac{e}{m_e}E\frac{\partial f}{\partial v}
```

| Term | Expected | Inferred | Error |
|---|---|---|---|
| Advection, $`v\,\partial f/\partial x`$ | −1 | −0.813 | 19% |
| Electric force, $`\frac{e}{m_e}E\,\partial f/\partial v`$ | −1 | −0.715 | 29% |

SINDy picked out **the two correct terms** and set the other candidates to approximately zero. The structure of the equation was right; the coefficients were underestimated.

### Full discharge

Applying the method to the full discharge was the exploratory part of the project, and it did not reach a validated governing equation. The main challenges were:

- **Tuning:** results depended on the library terms, polynomial degree and regularisation strength.
- **Generalisation:** an equation fitted to part of the simulation had to hold across all of it.
- **Uneven coverage:** some regions of the domain are under-represented in the data.

Next steps identified were better feature engineering, systematic hyperparameter tuning, time-varying models, and benchmarking against established models.

## Repository

| Path | Purpose |
|---|---|
| `Data_Processing.py` | Loads the simulation output and scales each field |
| `Turbulence_Modelling.py` | Builds the derivatives, PDE library and sparse regression |
| `visuals/plasma_visuals.py` | Generates the plasma figures on this page |
| `docs/figures/` | Figures |

> [!NOTE]
> The modelling code is a research prototype. `Turbulence_Modelling.py` does not yet run end to end: it still needs to be connected to the variables in `Data_Processing.py`, and the time step defined.

### Reproducing the figures

The raw simulation output (about 600 MB) is not included in this repository. With the PlasmaSim `.txt` files in `Data/`:

```bash
pip install numpy matplotlib pillow
python visuals/plasma_visuals.py
```

Each field file has one row per snapshot: the time in seconds, followed by the value at each of the 200 grid points.

| Files | Quantity |
|---|---|
| `ne`, `ni`, `nn` | Electron, ion and neutral number density |
| `uex`, `uey`, `uez`, `uix` | Electron and ion mean velocity |
| `Ce`, `Ci`, `Cn` | Electron, ion and neutral average speed |
| `potential` | Plasma potential |
| `Bx`, `By`, `Bz` | Magnetic field |
| `electrons`, `ions`, `neutrals` | Individual particles in the final snapshot (different layout: one row per particle) |

## References

- S. L. Brunton, J. L. Proctor and J. N. Kutz, [Discovering governing equations from data by sparse identification of nonlinear dynamical systems](https://doi.org/10.1073/pnas.1517384113), *PNAS*, 2016.
- S. H. Rudy, S. L. Brunton, J. L. Proctor and J. N. Kutz, [Data-driven discovery of partial differential equations](https://doi.org/10.1126/sciadv.1602614), *Science Advances*, 2017.
- B. M. de Silva et al., [PySINDy: A Python package for the sparse identification of nonlinear dynamical systems from data](https://doi.org/10.21105/joss.02104), *Journal of Open Source Software*, 2020.

## Acknowledgements

Thanks to Dr Aaron Knoll and the Imperial Plasma Propulsion Laboratory for their supervision and support.

Released under the terms of the [LICENSE](LICENSE).
