# seismic-velocity-analysis

A Python library for **seismic velocity analysis**, including semblance computation, NMO correction, Dix equation, and velocity field interpolation.

## Features

- **Semblance (velocity spectrum)** — standard and fast vectorised implementations
- **NMO correction & removal** — with stretch mute support
- **Dix equation** — interval velocity from RMS velocity picks
- **Velocity field interpolation** — sparse picks → regular (CDP, time) grid
- **RMS velocity** — from interval velocities and layer times

## Quick Start

### Semblance Computation

```python
import numpy as np
from velocity_analysis.semblance import compute_semblance_fast

# CMP gather: shape (n_offsets, nt)
cmp = np.load("cmp_1234.npy")
offsets = np.arange(200, 3200, 25.0)  # meters

semb, t0, v = compute_semblance_fast(
    cmp, dt=0.002, offsets=offsets,
    v_range=(1500, 5000), n_velocities=150
)

print(semb.shape)  # (nt, 150)
```

### NMO Correction

```python
from velocity_analysis.semblance import nmo_correction

# Velocity picks from semblance analysis
t_picks = np.array([0.4, 0.8, 1.2, 1.6, 2.0, 2.4])
v_picks = np.array([1550, 1750, 2000, 2250, 2500, 2750])

nmo_out = nmo_correction(
    cmp, dt=0.002, offsets=offsets,
    vrms=v_picks, t_picks=t_picks,
    stretch_mute=0.4
)
```

### Dix Interval Velocity

```python
from velocity_analysis.semblance import dix_interval_velocity

v_int = dix_interval_velocity(v_picks, t_picks)
for i, v in enumerate(v_int):
    print(f"Layer {i+1}: {v:.0f} m/s  ({t_picks[i]:.2f}–{t_picks[i+1]:.2f} s)")
```

### Velocity Field Interpolation

```python
from velocity_analysis.semblance import interpolate_velocity_field
import numpy as np

cdp_output = np.arange(100, 2000, dtype=float)
t_output   = np.arange(0, 4.0, 0.002)

v_field = interpolate_velocity_field(
    cdp_picks, t_picks_all, v_picks_all,
    cdp_output, t_output
)
# v_field shape: (n_cdp_out, nt_out)
```

## Typical Velocity Analysis Workflow

```
1. Sort to CMP gathers
2. Apply mute / geometry
3. Compute semblance for each CMP
4. Pick stacking velocities on semblance panels
5. Apply Dix equation to get interval velocities
6. Interpolate velocity field to output grid
7. Apply NMO correction with stretch mute
8. Stack
```

## References

- Taner, M.T. & Koehler, F. (1969). *Velocity spectra*. Geophysics, 34(6).
- Dix, C.H. (1955). *Seismic velocities from surface measurements*. Geophysics, 20(1).
- Yilmaz, Ö. (2001). *Seismic Data Analysis*, Chapter 3. SEG.

## License

The current version is proprietary. See [LICENSE](LICENSE) for usage terms. Earlier versions retain their original license terms.
