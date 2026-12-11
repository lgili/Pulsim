"""Every pair of stateful device kinds composes on the kernel-built refresh.

add-unified-device-interface step 2: the Newton refresh is one kernel
function that stamps the static devices and then every stateful history.
The chain it replaced lost every earlier stamp when one wrapper captured
the raw callback (a disconnected saturable inductor erased an IGBT tail:
16.87 mJ -> 0.045 mJ). Here each kind runs alone and beside each other
kind on its own, electrically separate nodes: its own waveform must not
move beyond Newton tolerance (pwl) or integration error (trbdf2, read at
landed common instants). A 1 % error in PMSM psi_pm or J, IM J, R_r or L_m,
line Z0 or delay fails that criterion on both engines (self-check below).
(IM L_lr and PMSM L_d move them 4e-3 and 9e-3, too.) Not seen: a parameter
whose 1 % moves the read probes by less than the band within 20 us (load
torque, friction B, the thermal and slow mechanical states).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import pulsim as p


def _sat(b, k):
    b.add_sine_voltage_source(f"V{k}", f"{k}a", "gnd", v_dc=0.0,
                              v_amplitude=50.0, frequency=50e3, phase=0.0)
    b.add_resistor(f"R{k}", f"{k}a", f"{k}m", 0.5)
    b.add_saturable_inductor(f"L{k}", f"{k}m", "gnd", 1e-5, 5.0, 5e-7)
    return f"{k}m"


def _coss(b, k):
    b.add_sine_voltage_source(f"V{k}", f"{k}a", "gnd", v_dc=60.0,
                              v_amplitude=50.0, frequency=100e3, phase=0.0)
    b.add_resistor(f"R{k}", f"{k}a", f"{k}c", 100.0)
    b.add_nonlinear_capacitor(f"C{k}", f"{k}c", "gnd", 2e-9, 25.0, 0.5)
    return f"{k}c"


def _laur(b, k):
    b.add_sine_voltage_source(f"V{k}", f"{k}a", "gnd", v_dc=0.0,
                              v_amplitude=5.0, frequency=1e6, phase=0.0)
    b.add_resistor(f"R{k}", f"{k}a", f"{k}k", 1.0)
    b.add_lauritzen_diode(f"D{k}", f"{k}k", "gnd", tau=1e-7, T_M=1e-8)
    return f"{k}k"


def _tail(b, k):
    b.add_voltage_source(f"Vdc{k}", f"{k}dc", "gnd", 600.0)
    b.add_pulse_voltage_source(f"Vg{k}", f"{k}g", "gnd", 0.0, 15.0, 0.0,
                               5e-6, 0.0, 1e-8, 1e-8)
    b.add_resistor(f"Rl{k}", f"{k}dc", f"{k}c", 6.0)
    b.add_igbt_level1(f"Q{k}", f"{k}c", "gnd", f"{k}g", 1.5, 0.05, 5.0,
                      tau_tail=1e-6, k_tail=0.30)
    return f"{k}c"


def _phases(b, k, amp):
    for j, ph in enumerate("abc"):
        b.add_sine_voltage_source(f"V{k}{ph}", f"{k}{ph}", "gnd", 0.0, amp, 50e3,
                                  -2.0 * math.pi / 3.0 * j)
    b.add_resistor(f"Rn{k}", f"{k}n", "gnd", 1e6)


# The machines start spun (omega0) with a small J, so the back-EMF and the
# mechanics are live within the 20 us run: each machine is read at a stator
# current AND its speed node. The line is fed a 1 MHz sine into a mismatched
# load, so Z0 and the delay shape the whole waveform.
def _im(b, k, R_r=0.4, L_m=6e-4, J=1e-8):
    _phases(b, k, 100.0)
    b.add_induction_machine_mna(f"M{k}", f"{k}a", f"{k}b", f"{k}c", f"{k}n", f"{k}w",
                                0.5, 2e-5, R_r, 2e-5, L_m, 2, J, omega0=100.0)
    return [f"i(M{k}_a)", f"v({k}w)"]


def _pmsm(b, k, psi_pm=0.01, J=1e-6):
    _phases(b, k, 50.0)
    b.add_pmsm_mna(f"P{k}", f"{k}a", f"{k}b", f"{k}c", f"{k}n", f"{k}w", f"{k}t",
                   R_s=0.5, L_d=2e-5, L_q=3e-5, psi_pm=psi_pm, pole_pairs=4, J=J,
                   L_0=1e-5, omega0=1000.0)
    return [f"i(P{k}_a)", f"v({k}w)"]


def _tline(b, k, Z0=50.0, delay=1e-7):
    b.add_sine_voltage_source(f"V{k}", f"{k}s", "gnd", 0.0, 10.0, 1e6, 0.0)
    b.add_resistor(f"Rs{k}", f"{k}s", f"{k}i", 50.0)
    b.add_transmission_line(f"T{k}", f"{k}i", "gnd", f"{k}o", "gnd", Z0=Z0,
                            delay=delay, model="bergeron")
    b.add_resistor(f"Rl{k}", f"{k}o", "gnd", 200.0)
    return [f"v({k}o)"]


def _ja(b, k):
    b.add_sine_voltage_source(f"V{k}", f"{k}a", "gnd", 0.0, 50.0, 50e3)
    b.add_resistor(f"R{k}", f"{k}a", f"{k}m", 1.0)
    p.add_hysteretic_inductor(b, name=f"H{k}", from_node=f"{k}m", to_node="gnd",
                              params=p.reference_material("si_steel_m19"),
                              N_turns=20, l_m=0.1, A_core=1e-4)
    return f"H{k}"


# The MNA PMSM, the MNA induction machine, the Bergeron line and the
# Jiles-Atherton core joined the table on 2026-12-11 (review of 2026-12-05).
KINDS = {"saturable": _sat, "coss": _coss, "lauritzen": _laur,
         "igbt_tail": _tail, "pmsm": _pmsm, "induction": _im,
         "line": _tline, "ja_core": _ja}


def _probes(kind, b, k, mut):
    """Build the kind on nodes prefixed `k`; its own state as probe names:
    its branch current, else its node voltage (machines: also the speed)."""
    out = KINDS[kind](b, k, **mut)
    if isinstance(out, list):
        return out
    return [f"i(L{k})"] if kind == "saturable" else (
        [f"i({out})"] if kind == "ja_core" else [f"v({out})"])


T_END = 2000 * 1e-8
TIMES = tuple(np.linspace(0.025, 0.975, 39) * T_END)   # landed on trbdf2


def _run(spec, engine="pwl"):
    """spec: [(kind, overrides)], the first is the one read."""
    b = p.CircuitBuilder()
    probes = [_probes(kind, b, "ab"[i], mut) for i, (kind, mut) in enumerate(spec)][0]
    if engine == "pwl":
        res = p.simulate(b, t_end=T_END, engine="pwl", dt=1e-8)
        return res, {q: np.asarray(res[q]) for q in probes}
    res = p.simulate(b, t_end=T_END, engine="trbdf2", rtol=1e-6,
                     recorders=[p.Recorder("r", probes, keep="times", times=TIMES, land=True)])
    return res, {q: np.asarray(res.recorded["r"][q]) for q in probes}


def _dev(ref, got):
    """Largest deviation of any probe, relative to that probe's scale."""
    return max(np.abs(got[q] - ref[q]).max() / max(np.abs(ref[q]).max(), 1e-12) for q in ref)


# The MNA PMSM with the 2.0 builder parameters takes a dt/2 retry on EVERY
# step at dt = 1 us, 100 ns and 10 ns (Newton stalls on its branch rows
# against the absolute tolerance), so a partner would be integrated on
# another grid; the machine above (L_0 > 0, 50 kHz phases) runs on the plain
# grid, which the same-grid assert below checks.
PAIRS = list(itertools.permutations(KINDS, 2))


# trbdf2: the partner's events shift the adaptive grid, so each run lands the
# same 39 instants and is read there; what is left is the integration error
# of two grids (measured, worst over every partner: 3.8e-6 saturable, 4.5e-6
# coss, 5.9e-7 Lauritzen, 1.5e-6 IGBT tail, 1.1e-6 IM, 1.0e-6 PMSM, 5.7e-5
# line, 1.0e-4 Jiles-Atherton: a path-dependent law under rtol 1e-6). Band
# >= 5x that per kind; pwl stays at 1e-6 (measured 1.8e-12).
TRBDF2_BAND = {"line": 3e-4, "ja_core": 5e-4}


def _band(kind, engine):
    return 1e-6 if engine == "pwl" else TRBDF2_BAND.get(kind, 3e-5)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("a,b", PAIRS)
def test_a_kind_beside_another_keeps_its_single_kind_result(a, b, engine):
    alone, ref = _run([(a, {})], engine)
    pair, got = _run([(a, {}), (b, {})], engine)
    assert all(np.all(np.isfinite(v)) for v in got.values())
    if engine == "pwl":
        # Same time grid (a partner that forced retries would move the result
        # by discretisation error, not by a lost stamp) ...
        assert np.array_equal(np.asarray(pair.times), np.asarray(alone.times))
    # ... so only Newton's stopping point (and on trbdf2 the grid) differs: a
    # lost stamp moves it by O(1), a 1 % parameter error by >= 1.2e-4 (below).
    assert _dev(ref, got) <= _band(a, engine), (a, b)


# The criterion's own reach (review 2026-12-11a): each parameter moved by 1 %
# in the pair run only must FAIL it. Measured 1.2e-4 (IM J) to 8.6e-3 (delay).
MUTATIONS = [("pmsm", "psi_pm", 0.01), ("pmsm", "J", 1e-6), ("induction", "J", 1e-8),
             ("induction", "R_r", 0.4), ("induction", "L_m", 6e-4),
             ("line", "Z0", 50.0), ("line", "delay", 1e-7)]


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("kind,field,value", MUTATIONS)
def test_a_one_percent_parameter_error_fails_the_criterion(kind, field, value, engine):
    _, ref = _run([(kind, {})], engine)
    _, got = _run([(kind, {field: 1.01 * value}), ("saturable", {})], engine)
    assert _dev(ref, got) > 3 * _band(kind, engine), (kind, field, _dev(ref, got))


def test_enable_nonlinear_refresh_is_deprecated_and_changes_nothing():
    """On a STATIC Newton device. None and True were the same before this
    change too; what is new is the warning."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", v_dc=0.0, v_amplitude=5.0,
                              frequency=1e5, phase=0.0)
    b.add_shockley_diode("D", "a", "o")
    b.add_resistor("R", "o", "gnd", 10.0)
    plain = p.simulate(b, t_end=2e-5, dt=1e-8, engine="pwl")
    with pytest.warns(DeprecationWarning, match="enable_nonlinear_refresh"):
        forced = p.simulate(b, t_end=2e-5, dt=1e-8, engine="pwl",
                            enable_nonlinear_refresh=True)
    assert np.array_equal(np.asarray(plain.states), np.asarray(forced.states))
    # and the diode really conducts: the half-wave reaches the load
    assert np.asarray(plain.v("o")).max() > 3.0
