"""Pulsim — small-signal AC analysis via swept-sine excitation.

Pure-Python implementation that reuses the existing transient
solver: at each test frequency f, run the plant for several
cycles with a small sine perturbation, then extract the
complex transfer function H(jω) via single-frequency DFT.

This is the standard "frequency response analyzer" technique
used by commercial network analyzers (HP / Venable / Bode 100).
Advantages over MNA-matrix linearization:

  * Works for ANY plant the v2 kernel can simulate, including
    nonlinear devices (smooth-blend diode, SH1 MOSFET, IGBT,
    saturable inductor) — the DFT picks up the linear response
    around the DC operating point automatically.
  * No new kernel code needed.
  * Naturally averages over PWM ripple if you simulate for
    enough cycles.

Disadvantage: slower than direct linearisation — each test
frequency requires its own transient. For a 50-point Bode
sweep on a typical SMPS, expect ~30 seconds of wall clock.

CRITICAL PWM-PLANT GOTCHA: when the perturbation is injected
via the DUTY cycle of a PWM-switched plant (via
`switch_fn_factory`), the integration step `dt` MUST satisfy
`dt ≤ ε · T_PWM / 4` (where ε is the duty perturbation
amplitude and T_PWM is the switching period). Otherwise the
duty perturbation gets quantised to dt-slots inside each PWM
cycle, the V_out response becomes a square wave instead of a
sine, and the DFT bin at the test frequency picks up the
(4/π) Fourier coefficient — manifesting as a constant +10 dB
offset on the measured magnitude. Use the `dt_fn` parameter
to enforce this constraint, OR use a perturbation large
enough that the default sample_per_cycle picks an adequate
dt automatically.

Typical usage:

    import pulsim as p
    import numpy as np

    builder = build_my_circuit()
    freqs = np.logspace(1, 5, 40)   # 10 Hz → 100 kHz

    def excite(t, eps, freq):
        # Inject `eps · sin(2π·f·t)` on the V_in source's
        # constraint row. Returns a b_extra vector.
        out = [0.0] * builder.pool.state_size(builder.graph)
        src_id = builder.pool.branch_var_id_for_source(
            v_in_branch_id, builder.graph)
        out[src_id] = -eps * math.sin(2 * math.pi * freq * t)
        return out

    result = p.run_ac_sweep(
        builder, freqs=freqs,
        excite_fn=excite,
        output_idx=builder.node_id_of("vout"),
        dt=1e-7, perturbation_amplitude=0.1,
        cycles_per_point=20,
        settling_cycles=10,
    )
    # result.mag_dB, result.phase_deg ready to plot.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# ``simulate`` and ``CircuitBuilder`` live on the top-level ``pulsim``
# package, but importing them at module scope here would deadlock —
# ``pulsim/__init__.py`` imports this submodule while still booting.
# Resolution is deferred to call time inside ``run_ac_sweep`` via
# ``import pulsim as p``.


__all__ = [
    "AcSweepResult",
    "run_ac_sweep",
    "extract_phasor",
    "plot_bode",
    "plot_nyquist",
    "stability_margins",
    "save_freq_response",
]


@dataclass
class AcSweepResult:
    """Outcome of one frequency sweep.

    Parallel arrays of length `len(freqs)`. `H` is complex
    transfer function; `mag_dB` / `phase_deg` are the
    extracted Bode pair.
    """

    freqs: np.ndarray
    H: np.ndarray                  # complex, shape (N,)
    mag_dB: np.ndarray             # 20·log10(|H|)
    phase_deg: np.ndarray          # wrapped to (-180, 180]
    # Optional metadata for downstream verification.
    cycles_per_point: int = 0
    settling_cycles: int = 0
    perturbation_amplitude: float = 0.0


def extract_phasor(
    times: np.ndarray,
    samples: np.ndarray,
    frequency: float,
) -> complex:
    """Single-frequency DFT — returns the complex Fourier
    coefficient of `samples(t)` at the given frequency.

    Sliding the cosine and sine references over the sampled
    window gives `(A_c, A_s)` such that
        samples(t) ≈ DC + A_c·cos(2π·f·t) + A_s·sin(2π·f·t)
    Then `phasor = A_c + j·A_s` (or rather A_c - j·A_s — see
    the formula below — depending on convention).

    Convention: signal = A·cos(ωt + φ) ⇒ phasor = A·exp(jφ).
    """
    omega = 2 * math.pi * frequency
    # Numerical integration (rectangle) of x · exp(-jωt) /
    # T_window gives the phasor amplitude/2 (single-sided).
    T = times[-1] - times[0]
    if T <= 0:
        return 0.0 + 0.0j
    integrand = samples * np.exp(-1j * omega * times)
    # Trapezoidal integral, divided by T/2 (one-sided amplitude).
    integral = np.trapezoid(integrand, x=times)
    return 2.0 * integral / T


def _wrap_phase_deg(deg: np.ndarray) -> np.ndarray:
    """Wrap phase to (-180, 180]."""
    out = np.mod(deg + 180.0, 360.0) - 180.0
    return out


def run_ac_sweep(
    builder,
    *,
    freqs: Sequence[float],
    excite_fn: Callable[[float, float, float], list],
    output_idx: int,
    dt: float | None = None,
    dt_fn: Callable[[float], float] | None = None,
    samples_per_cycle: int = 200,
    dt_max: float = 1e-4,
    perturbation_amplitude: float = 0.01,
    cycles_per_point: int = 20,
    settling_cycles: int = 10,
    switch_fn=None,
    switch_fn_factory: Callable[[float, float], Callable] | None = None,
    extra_b_extra_fn: Callable[[float], list] | None = None,
    enable_nonlinear_refresh: bool | None = None,
    start_from_dc_op: bool = True,
    settle_rtol: float = 0.01,
    max_extra_windows: int = 20,
    verbose: bool = True,
    should_continue: Callable[[], bool] | None = None,
) -> AcSweepResult:
    """Sweep frequency and build an AC frequency response.

    For each `f` in `freqs`:
      1. Simulate `settling_cycles + cycles_per_point` cycles
         with a perturbation `excite_fn(t, eps, f)` overlaid.
      2. Drop the first `settling_cycles` (transient).
      3. DFT the remaining samples at frequency `f` to get the
         complex amplitude of the OUTPUT and the INPUT
         perturbation.
      4. Continue the SAME run (``resume_from``) by another
         `cycles_per_point` cycles and DFT that window, until two
         successive windows agree within `settle_rtol`. Settling
         counted in test cycles is short at high frequency: 8 cycles
         at 11 kHz is 0.7 ms, and a buck's cold-start LC ring
         (τ = 2RC = 0.47 ms) was still in the window, reading −16 dB /
         +10 dB off. Each frequency still starts from the initial (or
         DC) state; the windows run until that start has died out.
      5. H(jω) = Y/U.

    Parameters
    ----------
    builder
        Populated CircuitBuilder.
    freqs
        Sequence of test frequencies, Hz.
    excite_fn
        Signature: `(t, eps, freq) -> list[float]`. Returns the
        b_extra vector to add at time t. `eps` is the amplitude
        passed in; `freq` is the current test frequency.
        Typically returns `[0]*N` with one entry set to a sine
        perturbation on the input source's branch-current row.
    output_idx
        State-vector index of the node whose Bode response is
        being measured (typically the output node).
    dt
        Solver step size.
    perturbation_amplitude
        ε passed to `excite_fn`. Should be small (~1 % of
        nominal source value) to stay in the linear regime.
    cycles_per_point
        How many full sine cycles to integrate for the DFT.
        20 is a good default; the DFT noise floor is ~1/N.
    settling_cycles
        Cycles to discard at the start of each frequency
        (lets the plant reach steady state).
    switch_fn
        Optional. Passed through to `simulate(...)`.
    extra_b_extra_fn
        Optional extra `b_extra(t)` overlay (e.g. a DC bias).
        Summed with the AC perturbation each step.
    enable_nonlinear_refresh
        Passed through to `simulate`. Auto-detected if None.
    start_from_dc_op
        Seed each per-frequency simulation from the DC
        operating point. Default True. (For a switched plant the DC
        point is not its switching steady state; the windows of
        step 4 wait that start-up out.)
    settle_rtol
        Two successive DFT windows must agree to this relative
        tolerance (default 1 %, 0.09 dB) before `H` is reported.
    max_extra_windows
        Windows to add before giving up; a frequency that has not
        settled by then warns (``RuntimeWarning``) and keeps the last
        window.
    should_continue
        ``() -> bool``, polled before each frequency and inside every
        transient of it. ``False`` raises :class:`pulsim.Cancelled`
        (``.where == "run_ac_sweep"``, ``.point_index`` = the frequency
        that was not finished); no partial :class:`AcSweepResult` is
        returned. A callback that raises propagates. For a GUI Cancel
        button: ``cancel = threading.Event()``,
        ``should_continue=lambda: not cancel.is_set()``.
    dt_fn
        ``f -> dt``: the step for the point at frequency ``f``. Takes
        precedence over ``dt``; without either the step is
        ``min(1 / (f * samples_per_cycle), dt_max)``.
    samples_per_cycle
        Steps per perturbation cycle of the automatic step (default 200);
        read only when neither ``dt`` nor ``dt_fn`` is given.
    dt_max
        Ceiling of the automatic step in seconds (default 1e-4), so a low
        frequency does not get a step that misses the switching.
    switch_fn_factory
        ``(perturbation_amplitude, f) -> switch_fn``: builds the gate signal
        of each point (a duty perturbed at ``f``); used instead of
        ``switch_fn`` when given.
    verbose
        Print one line per frequency (``|H|``, dB, phase). Default True.

    Returns
    -------
    AcSweepResult
    """
    # Lazy import to break the circular dependency at module load
    # time (pulsim/__init__.py imports this submodule while still
    # booting; ``simulate`` isn't defined until the bottom of that
    # init).
    import pulsim as p
    from ._builder_ergonomics import CancelProbe
    from .c_block import refuse_uncopyable_c_blocks
    refuse_uncopyable_c_blocks(builder, "run_ac_sweep")

    freqs = np.asarray(freqs, dtype=float)
    H = np.zeros(len(freqs), dtype=complex)
    cont = (None if should_continue is None
            else CancelProbe(should_continue, "run_ac_sweep"))

    from .errors import options_error
    n_state = len(builder.state_var_names())

    def _source_vector(name, v, t):
        # checked here so the error names the user's callable (3.1.0 crashed on [])
        try:
            a = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            a = None
        if (a is None or a.ndim != 1 or a.size != n_state
                or not np.isfinite(a).all()):
            got = ("a non-finite value" if a is not None and a.ndim == 1
                   and a.size == n_state
                   else f"{a.size} values" if a is not None and a.ndim == 1
                   else f"a {type(v).__name__}")
            raise options_error(name.split("(")[0], (
                f"run_ac_sweep: {name} returned {got} at t = {t:.9g} s; it must "
                f"return {n_state} numbers, one per state variable "
                "(builder.state_var_names())"))
        return a

    for i, f in enumerate(freqs):
        if cont is not None:
            cont.check(i)
        T_cycle = 1.0 / f
        t_end = (settling_cycles + cycles_per_point) * T_cycle

        # Pick the per-frequency dt. Priority order:
        #   1. Caller-supplied dt_fn(f)
        #   2. Caller-supplied fixed dt
        #   3. Auto: T_cycle / samples_per_cycle, capped at dt_max
        if dt_fn is not None:
            dt_local = dt_fn(f)
        elif dt is not None:
            dt_local = dt
        else:
            dt_local = min(T_cycle / samples_per_cycle, dt_max)

        # Build the per-step b_extra: AC perturbation + any
        # user-supplied DC overlay.
        def b_extra_fn(t, f_local=f):
            ac = _source_vector("excite_fn(t, eps, f)",
                                excite_fn(t, perturbation_amplitude, f_local), t)
            if extra_b_extra_fn is None:
                return ac
            return ac + _source_vector("extra_b_extra_fn(t)", extra_b_extra_fn(t), t)

        # Pick switch_fn per-frequency if a factory was supplied.
        sw_fn = (switch_fn_factory(perturbation_amplitude, f)
                  if switch_fn_factory is not None
                  else switch_fn)

        res = p.simulate(
            builder,
            t_end=t_end, dt=dt_local,
            switch_fn=sw_fn,
            b_extra_fn=b_extra_fn,
            start_from_dc_op=start_from_dc_op,
            enable_nonlinear_refresh=enable_nonlinear_refresh,
            should_continue=cont,
        )
        if cont is not None:
            cont.raise_if_fired(i)

        def window_phasor(r, k0):
            t_w = np.asarray(r.times)[k0:]
            y_w = np.asarray(r.states)[k0:, output_idx]
            # Subtract DC mean before DFT (cleaner phasor).
            return extract_phasor(t_w, y_w - y_w.mean(), f)

        # Drop settling region.
        Y = window_phasor(res, int(settling_cycles * T_cycle / dt_local))
        converged = False
        for _ in range(max_extra_windows):
            snap = getattr(res, "final_snapshot", None)
            if not getattr(snap, "valid", False):
                break
            t0 = float(np.asarray(res.times)[-1])
            res = p.simulate(
                builder,
                t_start=t0, t_end=t0 + cycles_per_point * T_cycle,
                dt=dt_local, switch_fn=sw_fn, b_extra_fn=b_extra_fn,
                enable_nonlinear_refresh=enable_nonlinear_refresh,
                resume_from=snap, should_continue=cont,
            )
            if cont is not None:
                cont.raise_if_fired(i)
            Y_next = window_phasor(res, 0)
            done = abs(Y_next - Y) <= settle_rtol * abs(Y_next)
            Y = Y_next
            if done:
                converged = True
                break
        if not converged:
            warnings.warn(
                f"run_ac_sweep: the point at {f:.6g} Hz did not settle to "
                f"{settle_rtol:.1%} within {max_extra_windows} extra windows "
                f"of {cycles_per_point} cycles; |H| there is unreliable",
                RuntimeWarning, stacklevel=2)
        # The input phasor is just (perturbation_amplitude) · 1
        # by construction (sin → −j amplitude in the exp(-jωt)
        # convention, so divide and rotate accordingly).
        # Excitation: ε·sin(ωt) = (ε/(2j)) · (exp(jωt) − exp(-jωt))
        # In our 2·integral/T convention, the phasor of sin(ωt)
        # is -j·ε. So H = Y / (-j·ε).
        U = -1j * perturbation_amplitude
        H[i] = Y / U

        if verbose:
            mag = 20 * math.log10(abs(H[i])) if abs(H[i]) > 0 else float("-inf")
            print(f"  f = {f:>10.2f} Hz  |  "
                  f"|H| = {abs(H[i]):>9.4f}  ({mag:>+6.2f} dB)  "
                  f"∠H = {math.degrees(np.angle(H[i])):>+7.2f}°")

    mag_dB = 20 * np.log10(np.abs(H))
    phase_deg = _wrap_phase_deg(np.degrees(np.angle(H)))

    return AcSweepResult(
        freqs=freqs, H=H,
        mag_dB=mag_dB, phase_deg=phase_deg,
        cycles_per_point=cycles_per_point,
        settling_cycles=settling_cycles,
        perturbation_amplitude=perturbation_amplitude,
    )


def plot_bode(result: AcSweepResult, *, title: str = "Bode",
               compare_analytical=None, ax=None):
    """Render a Bode plot. `compare_analytical(freqs) → complex`
    overlays an analytical reference if supplied."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, (ax_mag, ax_phase) = plt.subplots(
            2, 1, figsize=(10, 6), sharex=True)
    else:
        ax_mag, ax_phase = ax

    ax_mag.semilogx(result.freqs, result.mag_dB,
                     label="measured", lw=1.4)
    ax_phase.semilogx(result.freqs, result.phase_deg,
                       label="measured", lw=1.4)

    if compare_analytical is not None:
        H_ref = compare_analytical(result.freqs)
        mag_ref = 20 * np.log10(np.abs(H_ref))
        ph_ref = _wrap_phase_deg(np.degrees(np.angle(H_ref)))
        ax_mag.semilogx(result.freqs, mag_ref,
                         ls="--", lw=0.8, label="analytical")
        ax_phase.semilogx(result.freqs, ph_ref,
                            ls="--", lw=0.8, label="analytical")

    ax_mag.set_ylabel("|H| [dB]"); ax_mag.grid(True, which="both", alpha=0.3)
    ax_mag.set_title(title)
    ax_mag.legend(loc="best")

    ax_phase.set_xlabel("frequency [Hz]")
    ax_phase.set_ylabel("∠H [deg]")
    ax_phase.grid(True, which="both", alpha=0.3)
    ax_phase.legend(loc="best")
    return ax_mag, ax_phase


# =============================================================================
# Phase E.9 — frequency analysis polish
# =============================================================================

def stability_margins(freqs, H):
    """Compute gain margin (GM, dB) and phase margin (PM, °) from a
    complex loop-gain frequency response.

    Returns a dict with:
      * ``f_cross_gain`` — frequency where |H| = 1 (the 0-dB crossover)
      * ``pm_deg``       — phase margin at f_cross_gain
      * ``f_cross_180``  — frequency where ∠H crosses ±180°
      * ``gm_db``        — gain margin at f_cross_180

    Returns NaN for any margin that doesn't exist within the swept
    range (e.g. ∠H never crosses 180°). For Nyquist stability the
    typical convention is PM > 30° and GM > 6 dB.
    """
    freqs = np.asarray(freqs, dtype=float)
    H = np.asarray(H, dtype=complex)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-300))
    phase = np.unwrap(np.angle(H)) * 180.0 / np.pi

    out = {"f_cross_gain": float("nan"), "pm_deg": float("nan"),
            "f_cross_180":  float("nan"), "gm_db":  float("nan")}

    # 0-dB crossover — find sign change in mag_db.
    sign_mag = np.sign(mag_db)
    zc = np.where(np.diff(sign_mag) < 0)[0]
    if zc.size > 0:
        k = int(zc[0])
        # Linear interp in log-f.
        frac = -mag_db[k] / (mag_db[k+1] - mag_db[k] + 1e-30)
        f_g = float(np.exp(np.log(freqs[k]) +
                              frac * (np.log(freqs[k+1]) -
                                       np.log(freqs[k]))))
        phase_at_g = float(phase[k] + frac * (phase[k+1] - phase[k]))
        out["f_cross_gain"] = f_g
        # PM = phase + 180° (convention: PM is how far ∠H is above
        # −180° when |H|=1).
        out["pm_deg"] = float(phase_at_g + 180.0)

    # 180° crossover — phase crosses ±180° (we look at where the
    # signed difference to −180 changes sign).
    target = -180.0
    delta = phase - target
    sign_d = np.sign(delta)
    zc180 = np.where(np.diff(sign_d) != 0)[0]
    if zc180.size > 0:
        k = int(zc180[0])
        frac = -delta[k] / (delta[k+1] - delta[k] + 1e-30)
        f_180 = float(np.exp(np.log(freqs[k]) +
                                frac * (np.log(freqs[k+1]) -
                                         np.log(freqs[k]))))
        mag_at_180 = float(mag_db[k] + frac *
                              (mag_db[k+1] - mag_db[k]))
        out["f_cross_180"] = f_180
        # GM = −|H| at the −180° crossing (positive when stable).
        out["gm_db"] = -mag_at_180
    return out


def plot_nyquist(result, *, title: str = "Nyquist",
                   show_unit_circle: bool = True,
                   show_critical_point: bool = True,
                   ax=None):
    """Render a Nyquist plot from any object with ``H`` (complex
    array) attribute — i.e. ``AcSweepResult``, ``MnaSweepResult``,
    or a bare ``(freqs, H)`` tuple.
    """
    import matplotlib.pyplot as plt

    if hasattr(result, "H"):
        H = np.asarray(result.H)
    else:
        H = np.asarray(result[1])

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))

    ax.plot(H.real, H.imag, "C0-", lw=1.2)
    ax.plot(H.real[0], H.imag[0], "C0o", ms=8, label="f → 0")
    ax.plot(H.real[-1], H.imag[-1], "C0s", ms=8, label="f → ∞")

    if show_critical_point:
        ax.plot([-1], [0], "rx", ms=12, mew=2, label="−1 (critical)")
    if show_unit_circle:
        theta = np.linspace(0, 2*np.pi, 200)
        ax.plot(np.cos(theta), np.sin(theta), "k:", lw=0.5,
                  alpha=0.5, label="|H| = 1")

    ax.axhline(0, color="k", lw=0.4, alpha=0.5)
    ax.axvline(0, color="k", lw=0.4, alpha=0.5)
    ax.set_xlabel("Re{H(jω)}"); ax.set_ylabel("Im{H(jω)}")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    return ax


def save_freq_response(result, path,
                          *, fmt: str | None = None) -> None:
    """Save a frequency-response result (AcSweepResult / MnaSweepResult)
    to disk as CSV or JSON. Format inferred from the extension if
    `fmt` is None.

    CSV columns: ``freq_hz, mag_db, phase_deg, H_real, H_imag``.
    JSON: ``{"freqs": [...], "mag_db": [...], "phase_deg": [...],
              "H_real": [...], "H_imag": [...]}``.
    """
    from pathlib import Path
    path = Path(path)
    if fmt is None:
        fmt = path.suffix.lower().lstrip(".")
    freqs = np.asarray(result.freqs, dtype=float)
    H = np.asarray(result.H, dtype=complex)
    mag_db = np.asarray(result.mag_dB, dtype=float)
    phase_deg = np.asarray(result.phase_deg, dtype=float)

    if fmt == "csv":
        with open(path, "w") as f:
            f.write("freq_hz,mag_db,phase_deg,H_real,H_imag\n")
            for i in range(len(freqs)):
                f.write(f"{freqs[i]:.10g},{mag_db[i]:.6f},"
                          f"{phase_deg[i]:.6f},"
                          f"{H[i].real:.10g},{H[i].imag:.10g}\n")
    elif fmt == "json":
        import json
        data = {
            "freqs":     freqs.tolist(),
            "mag_db":    mag_db.tolist(),
            "phase_deg": phase_deg.tolist(),
            "H_real":    H.real.tolist(),
            "H_imag":    H.imag.tolist(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    else:
        raise ValueError(
            f"save_freq_response: unsupported format {fmt!r} "
            f"(use 'csv' or 'json')")
