"""add-unified-device-interface 9.1: a machine phase's absorbed power per row.

The PMSM's and the induction machine's phase currents are solved unknowns,
so their readings (current, ``(v_phase - v_neutral)·i``) are functions of
the stored state: the kernel evaluates them on demand
(``static_device_readings``), nothing is recorded per step. The power
balance over a start-up checks them:

    Σ_k ∫v_k i_k dt = copper loss + ΔW_magnetic + ΔW_kinetic + T_load·∫ω dt

(B = 0). Each side is a quadrature of the trapezoidal solution: the
mismatch is the method's O(h²) (the electromechanical coupling is
discretised on θ, the energies on i and ω), so the bound is the measured
second-order convergence, not a fixed number.
"""
import warnings

import numpy as np
import pytest

import pulsim as p


def _machine(kind):
    b = p.CircuitBuilder()
    for k, ph in enumerate("abc"):
        b.add_sine_voltage_source(f"V{ph}", f"s{ph}", "gnd", 0.0, 50.0, 50.0, -2 * np.pi * k / 3)
        b.add_resistor(f"R{ph}", f"s{ph}", ph, 0.1)
    if kind == "pmsm":   # surface PM, L_d = L_q = L_0: W = L/2·Σi²
        b.add_pmsm_mna("M", "a", "b", "c", "nn", "w", "th", R_s=0.5, L_d=2e-3, L_q=2e-3,
                       L_0=2e-3, psi_pm=0.05, pole_pairs=4, J=1e-3, B=0.0, T_load=0.2)
    else:
        b.add_induction_machine_mna("M", "a", "b", "c", "nn", "w", R_s=0.5, L_ls=2e-3, R_r=0.4,
                                    L_lr=2e-3, L_m=50e-3, pole_pairs=2, J=1e-2, B=0.0, T_load=0.5)
    return b


def _balance(kind, dt):
    b = _machine(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.05, dt=dt, engine="pwl")
    t = np.asarray(r.times, float)
    T = t[-1] - t[0]
    i = {ph: np.asarray(r.i(f"M_{ph}"), float) for ph in "abc"}
    v_n = np.asarray(r.v("nn"), float)
    for ph in "abc":   # the kernel's row is the phase's v·i
        pw = np.asarray(r.device_output(f"M_{ph}", "power"), float)
        ref = (np.asarray(r.v(ph), float) - v_n) * i[ph]
        np.testing.assert_allclose(pw, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
    summ = {d["name"]: d for d in p.device_loss_summary(b, r)}
    e_in = sum(summ[f"M_{ph}"]["E_total"] for ph in "abc")
    assert e_in == pytest.approx(sum(r.power(f"M_{ph}") for ph in "abc") * T, rel=1e-12)
    w = np.asarray(r.v("w"), float)
    ia, ib, ic = i["a"], i["b"], i["c"]
    if kind == "pmsm":
        e_cu = 0.5 * np.trapezoid(ia**2 + ib**2 + ic**2, t)
        W = 0.5 * 2e-3 * (ia**2 + ib**2 + ic**2)
        J, TL = 1e-3, 0.2
    else:   # amplitude-invariant Clarke: P = 3/2 v_αβ·i_αβ
        Lm, Ls, Lr = 50e-3, 52e-3, 52e-3
        s = np.stack([ia, (ib - ic) / np.sqrt(3)])
        psi = np.stack([np.asarray(r.v("M_psi_ra"), float), np.asarray(r.v("M_psi_rb"), float)])
        ir = (psi - Lm * s) / Lr
        e_cu = 1.5 * np.trapezoid(0.5 * (s**2).sum(0) + 0.4 * (ir**2).sum(0), t)
        W = 0.75 * (Ls * (s**2).sum(0) + 2 * Lm * (s * ir).sum(0) + Lr * (ir**2).sum(0))
        J, TL = 1e-2, 0.5
    e_out = e_cu + (W[-1] - W[0]) + 0.5 * J * (w[-1]**2 - w[0]**2) + TL * np.trapezoid(w, t)
    return e_in, e_out, abs(e_in - e_out)


@pytest.mark.parametrize("kind", ["pmsm", "induction"])
def test_machine_phase_power_balances(kind):
    e_in, e_out, err1 = _balance(kind, 2e-5)
    _, _, err2 = _balance(kind, 1e-5)
    assert e_in > 1.0, "the machine must take power (control)"
    assert err1 <= 1e-3 * e_in, (e_in, e_out, err1)
    # second order: halving h divides the mismatch by ~4 (>= 3 allows the
    # higher-order terms at this h)
    assert err2 <= err1 / 3, (err1, err2)
