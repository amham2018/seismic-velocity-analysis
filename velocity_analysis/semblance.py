"""
seismic-velocity-analysis
=========================
Seismic velocity analysis toolkit.

Implements:
  - Semblance (velocity spectrum) computation
  - Normal Moveout (NMO) correction and removal
  - Dix equation for interval velocity computation
  - Stacking velocity to interval velocity conversion
  - Velocity field interpolation
  - RMS velocity computation

Author: Senior Geophysicist
License: Proprietary. See LICENSE.
"""

import numpy as np
from scipy.interpolate import interp1d, RectBivariateSpline
from typing import Optional, Tuple, List, Dict


# ======================================================================
# Semblance (Velocity Spectrum)
# ======================================================================

def compute_semblance(data: np.ndarray,
                       dt: float,
                       offsets: np.ndarray,
                       v_range: Tuple[float, float] = (1000, 6000),
                       n_velocities: int = 100,
                       t0_range: Optional[Tuple[float, float]] = None,
                       window_samples: int = 11) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the semblance (velocity spectrum) for a CMP gather.

    Semblance measures the coherence of NMO-corrected traces across offsets
    for each (t0, velocity) pair. High semblance indicates that the hyperbolic
    moveout assumption is satisfied — i.e., a valid stacking velocity.

    Parameters
    ----------
    data : np.ndarray, shape (n_offsets, nt)
        CMP gather, ordered by offset.
    dt : float
        Sample interval in seconds.
    offsets : np.ndarray, shape (n_offsets,)
        Half-offset values in meters.
    v_range : (v_min, v_max) in m/s
        Velocity search range.
    n_velocities : int
        Number of test velocities.
    t0_range : (t0_min, t0_max) in seconds, optional
        Restrict analysis to this time range. Default: full record length.
    window_samples : int
        Vertical summation window for semblance computation (must be odd).

    Returns
    -------
    semblance : np.ndarray, shape (nt0, n_velocities)
        Semblance values in [0, 1].
    t0_axis : np.ndarray, shape (nt0,)
        Zero-offset time axis in seconds.
    v_axis : np.ndarray, shape (n_velocities,)
        Velocity axis in m/s.

    Examples
    --------
    >>> semb, t0, v = compute_semblance(cmp, dt=0.002, offsets=offsets,
    ...                                  v_range=(1500, 5000), n_velocities=100)
    """
    n_offsets, nt = data.shape
    offsets = np.asarray(offsets, dtype=float)

    # Time axis
    t_axis = np.arange(nt) * dt

    # Restrict time range
    if t0_range is not None:
        t_start = max(0, int(t0_range[0] / dt))
        t_end   = min(nt, int(t0_range[1] / dt))
    else:
        t_start, t_end = 0, nt
    t0_axis = t_axis[t_start:t_end]
    nt0 = len(t0_axis)

    v_axis = np.linspace(v_range[0], v_range[1], n_velocities)

    if window_samples % 2 == 0:
        window_samples += 1
    half_win = window_samples // 2

    semblance = np.zeros((nt0, n_velocities), dtype=np.float32)

    for vi, v in enumerate(v_axis):
        for ti, t0 in enumerate(t0_axis):
            # Hyperbolic moveout time: t(x) = sqrt(t0² + x²/v²)
            t_nmo = np.sqrt(t0 ** 2 + (offsets / v) ** 2)
            t_nmo_samples = t_nmo / dt

            # Gather amplitude at NMO-corrected times using linear interpolation
            amplitudes = np.zeros(n_offsets)
            for xi in range(n_offsets):
                ts = t_nmo_samples[xi]
                ts0 = int(ts)
                ts1 = ts0 + 1
                if 0 <= ts0 < nt - 1:
                    frac = ts - ts0
                    amplitudes[xi] = (1 - frac) * data[xi, ts0] + frac * data[xi, ts1]

            # Semblance in a vertical window
            s_start = max(0, ti - half_win)
            s_end   = min(nt0, ti + half_win + 1)
            win_len = s_end - s_start

            if win_len == 0:
                continue

            # Sum and energy over window
            t0_win = t0_axis[s_start:s_end]
            num = 0.0
            denom = 0.0

            for tw in t0_win:
                t_nmo_w = np.sqrt(tw ** 2 + (offsets / v) ** 2)
                ts_w = t_nmo_w / dt
                amp_w = np.zeros(n_offsets)
                for xi in range(n_offsets):
                    ts0 = int(ts_w[xi])
                    ts1 = ts0 + 1
                    if 0 <= ts0 < nt - 1:
                        frac = ts_w[xi] - ts0
                        amp_w[xi] = ((1 - frac) * data[xi, ts0] +
                                     frac * data[xi, ts1])
                num += np.sum(amp_w) ** 2
                denom += n_offsets * np.sum(amp_w ** 2)

            if denom > 1e-30:
                semblance[ti, vi] = num / denom

    return semblance, t0_axis, v_axis


def compute_semblance_fast(data: np.ndarray,
                            dt: float,
                            offsets: np.ndarray,
                            v_range: Tuple[float, float] = (1000, 6000),
                            n_velocities: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorised semblance computation using numpy broadcasting.
    Uses NMO-shifted gather without inner Python loops.

    Parameters — same as compute_semblance.

    Returns
    -------
    semblance : np.ndarray, shape (nt, n_velocities)
    t0_axis : np.ndarray, shape (nt,)
    v_axis : np.ndarray, shape (n_velocities,)
    """
    n_offsets, nt = data.shape
    t_axis = np.arange(nt, dtype=float) * dt
    v_axis = np.linspace(v_range[0], v_range[1], n_velocities)
    offsets = np.asarray(offsets, dtype=float)

    semblance = np.zeros((nt, n_velocities), dtype=np.float32)

    for vi, v in enumerate(v_axis):
        # NMO-corrected data: shape (n_offsets, nt)
        nmo_data = _apply_nmo_vectorised(data, dt, offsets, np.full(nt, v),
                                          t_axis)
        # Semblance per time sample
        stack = np.sum(nmo_data, axis=0)
        energy = np.sum(nmo_data ** 2, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            semblance[:, vi] = np.where(
                energy > 0,
                stack ** 2 / (n_offsets * energy),
                0.0
            )

    return semblance, t_axis, v_axis


def _apply_nmo_vectorised(data, dt, offsets, v_field, t_axis):
    """Vectorised NMO correction for use in fast semblance."""
    n_offsets = len(offsets)
    nt = len(t_axis)
    output = np.zeros((n_offsets, nt), dtype=np.float32)

    for xi, x in enumerate(offsets):
        t_nmo = np.sqrt(t_axis ** 2 + (x / v_field) ** 2)
        ts = t_nmo / dt
        ts_int = ts.astype(int)
        ts_frac = ts - ts_int
        valid = (ts_int >= 0) & (ts_int < nt - 1)
        i0 = np.where(valid, ts_int, 0)
        i1 = np.where(valid, ts_int + 1, 0)
        output[xi] = np.where(
            valid,
            (1 - ts_frac) * data[xi][i0] + ts_frac * data[xi][i1],
            0.0
        )
    return output


# ======================================================================
# NMO Correction
# ======================================================================

def nmo_correction(data: np.ndarray,
                    dt: float,
                    offsets: np.ndarray,
                    vrms: np.ndarray,
                    t_picks: Optional[np.ndarray] = None,
                    stretch_mute: Optional[float] = None) -> np.ndarray:
    """
    Apply Normal Moveout (NMO) correction to a CMP gather.

    Corrects the hyperbolic moveout of reflection events using:
        t(x) = sqrt(t0² + x²/Vrms²)

    Parameters
    ----------
    data : np.ndarray, shape (n_offsets, nt)
        Input CMP gather.
    dt : float
        Sample interval in seconds.
    offsets : np.ndarray, shape (n_offsets,)
        Half-offset values in meters.
    vrms : np.ndarray, shape (nt,) or (n_picks,)
        RMS velocity function. If shape matches nt, used directly.
        If n_picks < nt, interpolated to full time axis.
    t_picks : np.ndarray, optional
        Time picks (seconds) corresponding to vrms if len(vrms) != nt.
    stretch_mute : float, optional
        Mute fraction: samples with |stretch| > stretch_mute * 100% are zeroed.
        Typical value: 0.3–0.5 (30–50% stretch). None = no mute.

    Returns
    -------
    np.ndarray, shape (n_offsets, nt)
        NMO-corrected CMP gather.

    Examples
    --------
    >>> # Velocity function from semblance picks
    >>> t_picks = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    >>> v_picks = np.array([1600, 1850, 2100, 2400, 2700])
    >>> nmo_out = nmo_correction(cmp, dt=0.002, offsets=offsets,
    ...                           vrms=v_picks, t_picks=t_picks, stretch_mute=0.4)
    """
    n_offsets, nt = data.shape
    t_axis = np.arange(nt, dtype=float) * dt

    # Interpolate velocity function to full time axis
    if len(vrms) != nt:
        if t_picks is None:
            raise ValueError("t_picks required when len(vrms) != nt")
        interp_fn = interp1d(t_picks, vrms, kind="linear",
                              bounds_error=False,
                              fill_value=(vrms[0], vrms[-1]))
        v_full = interp_fn(t_axis)
    else:
        v_full = np.asarray(vrms, dtype=float)

    output = np.zeros_like(data, dtype=np.float32)

    for xi, x in enumerate(offsets):
        # NMO time for each t0
        t_nmo = np.sqrt(t_axis ** 2 + (float(x) / v_full) ** 2)
        ts = t_nmo / dt
        ts_int = ts.astype(int)
        ts_frac = ts - ts_int

        valid = (ts_int >= 0) & (ts_int < nt - 1)

        # Linear interpolation
        i0 = np.where(valid, ts_int, 0)
        i1 = np.where(valid, ts_int + 1, 0)
        trace = np.where(
            valid,
            (1 - ts_frac) * data[xi][i0] + ts_frac * data[xi][i1],
            0.0
        )

        # NMO stretch mute
        if stretch_mute is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                stretch = np.where(
                    t_axis > 0,
                    (t_nmo - t_axis) / t_axis,
                    0.0
                )
            trace = np.where(np.abs(stretch) > stretch_mute, 0.0, trace)

        output[xi] = trace

    return output


def nmo_removal(nmo_data: np.ndarray,
                 dt: float,
                 offsets: np.ndarray,
                 vrms: np.ndarray,
                 t_picks: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Remove NMO correction (inverse NMO) from a corrected CMP gather.

    Parameters — same as nmo_correction.

    Returns
    -------
    np.ndarray, shape (n_offsets, nt)
        Original moveout CMP gather.
    """
    n_offsets, nt = nmo_data.shape
    t_axis = np.arange(nt, dtype=float) * dt

    if len(vrms) != nt:
        if t_picks is None:
            raise ValueError("t_picks required when len(vrms) != nt")
        interp_fn = interp1d(t_picks, vrms, kind="linear",
                              bounds_error=False,
                              fill_value=(vrms[0], vrms[-1]))
        v_full = interp_fn(t_axis)
    else:
        v_full = np.asarray(vrms, dtype=float)

    output = np.zeros_like(nmo_data, dtype=np.float32)

    for xi, x in enumerate(offsets):
        t_nmo = np.sqrt(t_axis ** 2 + (float(x) / v_full) ** 2)
        ts = t_nmo / dt
        ts_int = ts.astype(int)
        ts_frac = ts - ts_int

        # Reverse mapping: for each NMO-corrected sample, map back to original time
        for ti in range(nt):
            orig_t = ts_int[ti]
            if 0 <= orig_t < nt - 1:
                frac = ts_frac[ti]
                output[xi, orig_t]     += (1 - frac) * nmo_data[xi, ti]
                output[xi, orig_t + 1] += frac * nmo_data[xi, ti]

    return output


# ======================================================================
# Dix Equation — Interval Velocity
# ======================================================================

def dix_interval_velocity(vrms: np.ndarray,
                            t0: np.ndarray) -> np.ndarray:
    """
    Compute interval velocities from RMS velocities using the Dix equation.

        V_int(n) = sqrt( (Vrms(n)² * t(n) - Vrms(n-1)² * t(n-1)) / (t(n) - t(n-1)) )

    Parameters
    ----------
    vrms : np.ndarray, shape (n,)
        RMS velocities in m/s at each pick.
    t0 : np.ndarray, shape (n,)
        Two-way zero-offset times in seconds at each pick.

    Returns
    -------
    np.ndarray, shape (n-1,)
        Interval velocities between consecutive picks.

    Examples
    --------
    >>> t0 = np.array([0.5, 1.0, 1.5, 2.0])
    >>> vrms = np.array([1600, 1850, 2100, 2350])
    >>> v_int = dix_interval_velocity(vrms, t0)
    """
    vrms = np.asarray(vrms, dtype=float)
    t0   = np.asarray(t0, dtype=float)

    if len(vrms) != len(t0):
        raise ValueError("vrms and t0 must have the same length")

    v_int = np.zeros(len(vrms) - 1)
    for i in range(1, len(vrms)):
        dt = t0[i] - t0[i - 1]
        if dt <= 0:
            raise ValueError(f"t0 must be strictly increasing; got dt={dt} at index {i}")
        val = (vrms[i] ** 2 * t0[i] - vrms[i - 1] ** 2 * t0[i - 1]) / dt
        if val < 0:
            val = 0.0  # Physically impossible negative, clamp
        v_int[i - 1] = np.sqrt(val)

    return v_int


# ======================================================================
# Velocity Field Interpolation
# ======================================================================

def interpolate_velocity_field(cdp_picks: np.ndarray,
                                 t_picks: np.ndarray,
                                 v_picks: np.ndarray,
                                 cdp_output: np.ndarray,
                                 t_output: np.ndarray) -> np.ndarray:
    """
    Interpolate a sparse velocity field (from manual picks) onto a
    regular (CDP, time) output grid.

    Parameters
    ----------
    cdp_picks : np.ndarray, shape (n_picks,)
        CDP numbers where velocities were picked.
    t_picks : np.ndarray, shape (n_picks,)
        Pick times in seconds.
    v_picks : np.ndarray, shape (n_picks,)
        Stacking velocities at each pick in m/s.
    cdp_output : np.ndarray, shape (n_cdp_out,)
        Output CDP numbers.
    t_output : np.ndarray, shape (nt_out,)
        Output time axis in seconds.

    Returns
    -------
    np.ndarray, shape (n_cdp_out, nt_out)
        Interpolated velocity field.
    """
    from scipy.interpolate import griddata

    points = np.column_stack([cdp_picks, t_picks])
    cdp_grid, t_grid = np.meshgrid(cdp_output, t_output, indexing="ij")

    v_field = griddata(
        points, v_picks,
        (cdp_grid, t_grid),
        method="linear",
        fill_value=np.nan
    )

    # Fill NaN edges with nearest neighbour
    nan_mask = np.isnan(v_field)
    if np.any(nan_mask):
        v_fill = griddata(
            points, v_picks,
            (cdp_grid[nan_mask], t_grid[nan_mask]),
            method="nearest"
        )
        v_field[nan_mask] = v_fill

    return v_field.astype(np.float32)


# ======================================================================
# RMS Velocity
# ======================================================================

def vrms_from_intervals(v_int: np.ndarray,
                          t_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute RMS velocity from interval velocities and layer thicknesses.

    Parameters
    ----------
    v_int : np.ndarray, shape (n_layers,)
        Interval velocities (m/s).
    t_int : np.ndarray, shape (n_layers,)
        Two-way travel time thickness of each layer (s).

    Returns
    -------
    vrms : np.ndarray, shape (n_layers,)
        RMS velocity down to each interface.
    t_cumulative : np.ndarray, shape (n_layers,)
        Cumulative two-way time to each interface (s).
    """
    v_int = np.asarray(v_int, dtype=float)
    t_int = np.asarray(t_int, dtype=float)

    t_cum = np.cumsum(t_int)
    vrms = np.zeros_like(v_int)

    for i in range(len(v_int)):
        vrms[i] = np.sqrt(np.sum(v_int[:i+1] ** 2 * t_int[:i+1]) / t_cum[i])

    return vrms, t_cum
