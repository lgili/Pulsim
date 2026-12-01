"""The YAML chain's C++ sensorless observers against the Python blocks.

The C++ adapters (``core/include/pulsim/observers/sensorless.hpp``,
YAML ``sliding_mode_observer`` / ``flux_mras_observer``) carry the
2026-11-30 Python fixes: the SMO angle adds π when the PLL frequency is
negative (it was 180° off at negative speed), ``compensate_lpf_lag``
and the MRAS ``filter_adaptive_model``.

Parity bound: both sides run the same recurrence in IEEE double with the
same libm calls (tanh, sin, cos, atan, fmod); they can differ only by
round-off (C++ may contract a*b+c into an FMA; the MRAS norm is hypot in
C++ and sqrt in Python), and both loops are contracting after lock, so
the difference stays at round-off. The bound 1e-6 (rad / relative) is
the repository's cross-platform floor for floats, far below any
physical error and far above the measured spread (< 1e-12 here).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

pulsim = pytest.importorskip("pulsim")

_RC = """
circuit:
  devices:
    - {type: voltage_source, name: V1, from: a, to: gnd, V: 0.0}
    - {type: resistor,       name: R1, from: a, to: b,   R: 1.0}
    - {type: capacitor,      name: C1, from: b, to: gnd, C: 1.0e-6}
"""
_IO = """
  v_alpha_channel: v_alpha
  v_beta_channel:  v_beta
  i_alpha_channel: i_alpha
  i_beta_channel:  i_beta
"""


def _wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def _run_smo(omega_e, compensate):
    Rs, Ls, E_per_w = 0.5, 200e-6, 0.04
    E_peak = E_per_w * omega_e          # signed: E = pp·ψ·ω
    K_sl = 2.0 * max(abs(E_peak), 1.0)
    omega_lpf = 2.0 * math.pi * 2000.0
    f0 = omega_e / (2 * math.pi)
    spec = f"""
- type: sliding_mode_observer
  Rs: {Rs}
  Ls: {Ls}
  K_sl: {K_sl}
  omega_lpf: {omega_lpf}
  f_init_hz: {f0}
{"  compensate_lpf_lag: true" if compensate else ""}
{_IO}  theta_hat_channel: theta_hat
  omega_hat_channel: omega_hat
"""
    chain = pulsim.wire_chain_from_yaml(pulsim.load_yaml_string(_RC), spec)
    py = pulsim.SlidingModeObserver(Rs=Rs, Ls=Ls, K_sl=K_sl, f_init_hz=f0,
                                    omega_lpf=omega_lpf,
                                    compensate_lpf_lag=compensate)
    dt, n = 1e-5, 15000
    obs = chain.make_step_observer(dt)
    th, th_c, th_p = [], [], []
    theta_e = 0.0
    for k in range(n):
        theta_e = math.fmod(theta_e + omega_e * dt, 2 * math.pi)
        c, s = math.cos(theta_e), math.sin(theta_e)
        u = dict(v_alpha=Rs * (-s) - E_peak * s, v_beta=Rs * c + E_peak * c,
                 i_alpha=-s, i_beta=c)
        for name, val in u.items():
            chain.set_channel(name, val)
        obs(k * dt, np.zeros(1))
        th.append(theta_e)
        th_c.append(chain.get_channel("theta_hat"))
        th_p.append(py.update(dt=dt, **u)[0])
    keep = slice(int(0.12 / dt), None)
    return (np.asarray(th)[keep], np.asarray(th_c)[keep],
            np.asarray(th_p)[keep])


@pytest.mark.parametrize("omega_e", [800.0, -800.0])
def test_yaml_smo_locks_both_directions_and_matches_python(omega_e):
    truth, cxx, py = _run_smo(omega_e, compensate=False)
    rms = float(np.sqrt(np.mean(_wrap(cxx - truth) ** 2)))
    # the forward case of test_yaml_chain_sensorless uses 20°; before the
    # fix the reverse case sat near 180°
    assert rms < math.radians(20.0), math.degrees(rms)
    assert float(np.max(np.abs(_wrap(cxx - py)))) < 1e-6


@pytest.mark.parametrize("omega_e", [800.0, -800.0])
def test_yaml_smo_lpf_lag_option_matches_python(omega_e):
    truth, cxx, py = _run_smo(omega_e, compensate=True)
    assert float(np.max(np.abs(_wrap(cxx - py)))) < 1e-6
    # the option removes most of the LPF lag atan(|ω|/ω_lpf) = 3.6°
    _, cxx0, _ = _run_smo(omega_e, compensate=False)
    assert (abs(float(np.mean(_wrap(cxx - truth))))
            < abs(float(np.mean(_wrap(cxx0 - truth)))))


@pytest.mark.parametrize("omega_e", [200.0, -200.0])
@pytest.mark.parametrize("filt", [False, True])
def test_yaml_mras_matches_python(omega_e, filt):
    Rs, Ls, Lr, Lm, Rr = 2.46, 0.0948, 0.0948, 0.0874, 1.23
    L_sigma_s = (1.0 - Lm ** 2 / (Ls * Lr)) * Ls
    psi_mag, i_mag = 0.5, 7.0
    spec = f"""
- type: flux_mras_observer
  Rs: {Rs}
  Ls: {Ls}
  Lr: {Lr}
  Lm: {Lm}
  Rr: {Rr}
  Kp_mras: 200.0
  Ki_mras: 5000.0
{"  filter_adaptive_model: true" if filt else ""}
{_IO}  omega_hat_channel: omega_hat
"""
    chain = pulsim.wire_chain_from_yaml(pulsim.load_yaml_string(_RC), spec)
    py = pulsim.FluxMRASObserver(Rs=Rs, Ls=Ls, Lr=Lr, Lm=Lm, Rr=Rr,
                                 Kp_mras=200.0, Ki_mras=5000.0,
                                 filter_adaptive_model=filt)
    dt = 100e-6
    obs = chain.make_step_observer(dt)
    w = omega_e
    for k in range(int(0.5 / dt)):
        th = w * (k + 1) * dt
        s, c = math.sin(th), math.cos(th)
        u = dict(
            v_alpha=Rs * i_mag * c - L_sigma_s * i_mag * w * s
            - (Lm / Lr) * psi_mag * w * s,
            v_beta=Rs * i_mag * s + L_sigma_s * i_mag * w * c
            + (Lm / Lr) * psi_mag * w * c,
            i_alpha=i_mag * c, i_beta=i_mag * s)
        for name, val in u.items():
            chain.set_channel(name, val)
        obs(k * dt, np.zeros(1))
        w_py = py.update(dt=dt, **u)[0]
    w_cxx = chain.get_channel("omega_hat")
    assert abs(w_cxx - omega_e) < 0.05 * abs(omega_e)
    assert abs(w_cxx - w_py) <= 1e-6 * abs(omega_e)
