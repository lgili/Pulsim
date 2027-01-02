"""add-branch-form-ideal-switch 6.1: the LCP decides ideal diodes from their
crossing signals and reproduces the ideal-loop release (DECISIONS #12).

An ideal diode (R_on = 0) is a port in OFF coordinates: the selector reads the
current i_s it would carry and the gap w = V_f - v it would block, on the
site's network with the diode cut out. A loop of sources and closed ideal
elements shorts the port (Z_jj = 0): OFF when the loop reverse-biases it, no
mode when it forward-biases it. A dependent structure held by the diode is
released when its constraint force (i_s ON, w OFF) changes sign.

Four closed forms, pwl (SDIRK x3 restart + event split) and trbdf2 (rtol=1e-9),
each run under legacy settle and mode_selection='lcp' (plus 'auto' on trbdf2):

* clamp: 1 A, 1 kHz sine current into C || R || ideal diode. The diode holds
  v = 0 (a capacitor loop; force i_s = I(t)) until I(t) changes sign at T/2;
  then RC driven by the sine until v returns to 0.
* cut-set: 10 V sine (phase -pi/4) -> ideal diode -> 10 ohm + 5 mH. OFF, the
  diode holds i_L = 0 (force w = -v_s) until v_s changes sign; ON, the RL
  current of the classical half-wave rectifier until its extinction angle.
* RL buck in CCM: 24 V, ideal switch and freewheeling diode, 1 mH + 10 ohm,
  50 kHz, D = 0.5, from rest. At every turn-on the source, the closed switch
  and the ON diode form an ideal voltage loop that reverse-biases the diode:
  the default settle releases it structurally (counted), the LCP finds OFF
  directly (no structural release).
* leg: a half-bridge of ideal switches with ideal antiparallel diodes at
  V_f = 0 into R + L. Each diode sits across a closed switch, shorted (its
  gap is the loop's residual, zero or a few ulps); it stays OFF (no refusal)
  and the load current is the RL response to the +-V square wave. Under
  'lcp' the shorted ports are held OFF before Lemke (counted: shorted_held);
  that the hold is independent of the residual's SIGN is shown by the C++
  selector case, which injects +-1e-13 (this run cannot choose the sign).
"""
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import pulsim as p

F = 1e3
W = 2 * np.pi * F
T = 1 / F
KW = {"engine": "pwl", "discontinuity_restart": True,
      "enable_substep_state_correction": True}


def _sim(b, mode, engine="pwl", **kw):
    if engine == "pwl":
        # Legacy subject: mode None is "the default settle" the LCP is compared with; the
        # release default mode_selection='auto' picks 'lcp' here, so the settle is named
        extra = {"mode_selection": mode or "legacy"}
        opts = {**KW, **kw, **extra}
    else:
        extra = {"mode_selection": mode} if mode is not None else {}
        opts = {"engine": engine, "rtol": 1e-9, "atol": 1e-12, **kw, **extra}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, **opts)


def _clamp_circuit(periods=3):
    I0, C, R = 1.0, 10e-6, 100.0
    b = p.CircuitBuilder()
    b.add_sine_current_source("I", "n", "gnd", 0.0, I0, F)
    b.add_diode("D", "n", "gnd", form="branch", R_on=0.0, g_off=0.0)
    b.add_capacitor("C", "n", "gnd", C, 0.0)
    b.add_resistor("R", "n", "gnd", R)
    tau = R * C
    A, ph = I0 * R / np.hypot(1.0, W * tau), np.arctan(W * tau)

    def vp(tt):
        return A * np.sin(W * tt - ph)

    t1 = T / 2
    d = brentq(lambda s: vp(t1 + s) - vp(t1) * np.exp(-s / tau), 1e-9, 0.99 * T)

    def exact(t):
        vc = np.zeros_like(t)
        for k in range(periods):
            a = k * T + t1
            m = (t >= a) & (t <= a + d)
            vc[m] = vp(t[m] - k * T) - vp(t1) * np.exp(-(t[m] - a) / tau)
        return vc

    return b, {"t_end": periods * T}, periods * T, lambda r: np.asarray(r.v("n")), exact


def _cutset_circuit(periods=3):
    V0, R, L = 10.0, 10.0, 5e-3
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "gnd", 0.0, V0, F, -np.pi / 4)
    b.add_diode("D", "s", "k", form="branch", R_on=0.0, g_off=0.0)
    b.add_resistor("R", "k", "m", R)
    b.add_inductor("L", "m", "gnd", L, 0.0)
    Z, phi = np.hypot(R, W * L), np.arctan2(W * L, R)

    def ion(th):
        return V0 / Z * (np.sin(th - phi) + np.sin(phi) * np.exp(-th / np.tan(phi)))

    beta = brentq(ion, np.pi / 2, 2 * np.pi - 1e-9)   # extinction angle

    def exact(t):
        ic = np.zeros_like(t)
        for k in range(periods):
            a = k * T + (np.pi / 4) / W
            m = (t >= a) & (t <= a + beta / W)
            ic[m] = ion(W * (t[m] - a))
        return ic

    return b, {"t_end": periods * T}, periods * T, lambda r: np.asarray(r.i("L")), exact


def _rl_buck_circuit(periods=20):
    V, L, R, Tb, D = 24.0, 1e-3, 10.0, 20e-6, 0.5
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", V)
    b.add_ideal_switch("S", "vin", "sw", 0.0, 0.0)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=0.0)
    b.add_inductor("L", "sw", "out", L, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    fn = p.make_pwm_switch_fn(1 / Tb, D, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    tau = L / R

    def exact(t):
        ic, i0 = np.empty_like(t), 0.0
        for k in range(periods):
            a = k * Tb
            on = (t >= a) & (t <= a + D * Tb)
            ic[on] = V / R + (i0 - V / R) * np.exp(-(t[on] - a) / tau)
            i1 = V / R + (i0 - V / R) * np.exp(-D * Tb / tau)
            off = (t > a + D * Tb) & (t <= a + Tb)
            ic[off] = i1 * np.exp(-(t[off] - a - D * Tb) / tau)
            i0 = i1 * np.exp(-(1 - D) * Tb / tau)
        return ic

    return b, {"t_end": periods * Tb, "switch_fn": fn}, Tb, lambda r: np.asarray(r.i("L")), exact


def _leg_circuit(periods=10):
    # half-bridge leg, ideal switches with ideal antiparallel diodes at
    # V_f = 0: each diode sits across a closed switch, shorted, and must stay
    # OFF (the switches carry both directions); the load sees the +-V square wave
    V, L, R, Tb = 200.0, 1e-3, 5.0, 1e-4
    b = p.CircuitBuilder()
    b.add_voltage_source("Vp", "p", "gnd", V)
    b.add_voltage_source("Vn", "gnd", "n", V)
    b.add_ideal_switch("S1", "p", "a", 0.0, 0.0)
    b.add_ideal_switch("S2", "a", "n", 0.0, 0.0)
    b.add_diode("D1", "a", "p", form="branch", R_on=0.0, g_off=0.0)
    b.add_diode("D2", "n", "a", form="branch", R_on=0.0, g_off=0.0)
    b.add_inductor("L", "a", "m", L, 0.0)
    b.add_resistor("R", "m", "gnd", R)
    ns = b.graph.num_switches
    fn = p.make_combined_switch_fn(ns, [
        p.make_pwm_switch_fn(1 / Tb, 0.5, b.switch_index_of("S1"), ns, 0.0),
        p.make_pwm_switch_fn(1 / Tb, 0.5, b.switch_index_of("S2"), ns, Tb / 2)])
    tau = L / R

    def exact(t):
        ic, i0 = np.empty_like(t), 0.0
        for k in range(2 * periods):
            a, v = k * Tb / 2, (V if k % 2 == 0 else -V)
            m = (t >= a) & (t <= a + Tb / 2)
            ic[m] = v / R + (i0 - v / R) * np.exp(-(t[m] - a) / tau)
            i0 = v / R + (i0 - v / R) * np.exp(-Tb / 2 / tau)
        return ic

    return b, {"t_end": periods * Tb, "switch_fn": fn}, Tb, lambda r: np.asarray(r.i("L")), exact


def _run_case(factory, N, mode, engine="pwl"):
    b, kw, period, read_y, exact = factory()
    if engine == "pwl":
        dt_base = T if factory in (_clamp_circuit, _cutset_circuit) else period
        kw = {**kw, "dt": dt_base / N}
    r = _sim(b, mode, engine=engine, **kw)
    t = np.asarray(r.times)
    return r, read_y(r), exact(t)


# measured max |error| at the coarser N (both selections give the same run);
# the bound leaves a factor 1.5 for platform rounding
CASES = {
    "clamp": (_clamp_circuit, 500, 3.30e-4),
    "cutset": (_cutset_circuit, 500, 5.34e-6),
    "rl_buck": (_rl_buck_circuit, 500, 6.64e-9),
    "leg": (_leg_circuit, 100, 1.58e-5),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def runs(request):
    factory, N, err = CASES[request.param]
    out = {(mode, n): _run_case(factory, n, mode, engine="pwl")
           for mode in (None, "lcp") for n in (N, 2 * N)}
    return request.param, N, err, out


def test_closed_form_second_order_under_both_selections(runs):
    name, N, bound, out = runs
    for mode in (None, "lcp"):
        e1 = np.abs(out[(mode, N)][1] - out[(mode, N)][2]).max()
        e2 = np.abs(out[(mode, 2 * N)][1] - out[(mode, 2 * N)][2]).max()
        assert e1 <= 3 * bound, (name, mode, e1)
        assert np.log2(e1 / e2) >= 1.85, (name, mode, e1, e2)


def test_lcp_takes_the_same_modes_and_releases_the_loop_itself(runs):
    name, N, _, out = runs
    r0, y0, _ = out[(None, N)]
    r1, y1, _ = out[("lcp", N)]
    # the waveforms carry the modes (no exact switch-state compare: a tie
    # broken by round-off would flip it on another platform)
    assert np.abs(y1 - y0).max() <= 1e-9 * max(1.0, np.abs(y0).max())
    ms = r1.diagnostics["mode_selection"]
    assert ms["inconsistent"] == 0 and ms["errors"] == 0
    # consistent entries of the dependent structures: nothing re-initialised
    assert len(r0.reinit_records) == 0 and len(r1.reinit_records) == 0
    if name == "rl_buck":
        assert r0.counters["ideal_loop_releases"] > 0      # the settle's structural release
        assert r1.counters["ideal_loop_releases"] == 0     # the LCP decided OFF itself
    if name == "leg":
        # every gate edge poses the LCP with a diode across the closed switch:
        # shorted (Z_jj = 0 structurally), held OFF, never released
        assert ms["shorted_held"] > 0 and ms["shorted_released"] == 0


@pytest.mark.parametrize("split", [False, True])
def test_a_flip_forced_by_a_gate_edge_is_stamped_at_the_edge(split):
    # the restart samples the gate at the step start: the freewheeling diode
    # turns ON in its first stage, at the gate-off edge (was stamped one dt late)
    V, L, R, Tb, N = 24.0, 1e-3, 10.0, 20e-6, 100
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", V)
    b.add_ideal_switch("S", "vin", "sw", 0.0, 0.0)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=0.0)
    b.add_inductor("L", "sw", "out", L, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    fn = p.make_pwm_switch_fn(1 / Tb, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, engine="pwl", t_end=3 * Tb, dt=Tb / N, switch_fn=fn,
                       discontinuity_restart=True, enable_substep_state_correction=split)
    on = [e.t_estimated for e in r.commutation_events if e.new_state]
    assert len(on) == 3
    for k, t in enumerate(on):
        assert abs(t - (k + 0.5) * Tb) <= 1e-3 * Tb / N, (k, t)


@pytest.mark.parametrize("mode", [None, "lcp"])
def test_a_loop_that_forward_biases_an_ideal_diode_is_refused_by_name(mode):
    # the LCP has no mode (Z_jj = 0, q_j < 0); the settle releases the diode
    # and sees it turn back ON: both refuse with the same feature
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 5.0)
    b.add_resistor("R", "a", "gnd", 10.0)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=0.0)
    with pytest.raises(p.UnsupportedError) as e:
        _sim(b, mode, t_end=1e-5, dt=1e-6)
    assert e.value.feature == "ideal_voltage_loop" and e.value.device.startswith("D")


def _loop_order(msg):
    """The element names of the message's '(loop: a -> b -> ...)'."""
    return msg.split("loop: ", 1)[1].split(")", 1)[0].split(" -> ")


@pytest.mark.parametrize("mode", [None, "lcp"])
def test_a_loop_of_several_ideal_diodes_is_named_element_by_element(mode):
    # V1 -> D1 -> D2 -> D3 -> back: no ideal port is shorted on its own (the
    # LCP poses each open), so the refusal must find the loop through all three
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 10.0)
    b.add_diode("D1", "a", "b", form="branch", R_on=0.0, g_off=1e-9)
    b.add_diode("D2", "b", "c", form="branch", R_on=0.0, g_off=1e-9)
    b.add_diode("D3", "c", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_resistor("R0", "b", "gnd", 10.0)
    with pytest.raises(p.UnsupportedError) as e:
        _sim(b, mode, t_end=1e-4, dt=1e-5)
    assert e.value.feature == "ideal_voltage_loop"
    loop = _loop_order(str(e.value))
    ring = ["V1", "D1", "D2", "D3"]
    rots = [ring[k:] + ring[:k] for k in range(4)]
    assert loop in rots + [r[::-1] for r in rots], loop


@pytest.mark.parametrize("R_on", [1e-300, 1e-12])
def test_an_r_on_below_the_port_resolution_is_refused_by_name(R_on):
    b = p.CircuitBuilder()
    with pytest.raises(ValueError, match=r'add_diode\("D"\): R_on = .* below 1e-09'):
        b.add_diode("D", "a", "k", form="branch", R_on=R_on, g_off=1e-9)


def test_a_micro_ohm_r_on_runs_as_a_resistor():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_diode("D", "a", "k", form="branch", R_on=1e-6, g_off=1e-9)
    b.add_resistor("R", "k", "gnd", 1.0)
    r = _sim(b, None, t_end=1e-5, dt=1e-6)
    assert np.asarray(r.v("k"))[-1] == pytest.approx(1.0 / (1.0 + 1e-6), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# engine="trbdf2": closed forms, LCP vs legacy/auto diagnostics, pwl parity, refusals, resume
# ---------------------------------------------------------------------------------------------
# (err_bound_legacy_or_auto, err_bound_lcp, parity_bound_legacy_or_auto, parity_bound_lcp)
TRBDF2_BOUNDS = {
    "clamp": (2.5e-5, 2.5e-5, 4e-4, 4e-4),       # measured 7.51e-6 V, parity 2.59e-4 V
    "cutset": (5e-7, 5e-7, 2e-5, 2e-5),          # measured 1.10e-7 A, parity 6.29e-6 A
    "rl_buck": (2e-7, 2e-7, 5e-6, 5e-6),         # measured 3.66e-8 / 3.93e-8 A, parity 1.08e-6 A
    "leg": (4e-4, 2e-6, 4e-4, 4e-5),             # measured 1.16e-4 / 5.85e-7 A, parity 1.19e-4 / 1.35e-5 A
}


@pytest.fixture(scope="module", params=sorted(CASES))
def trbdf2_runs(request):
    name = request.param
    factory, N, _ = CASES[name]
    out = {mode: _run_case(factory, N, mode, engine="trbdf2")
           for mode in ("legacy", "lcp", "auto")}
    pwl_ref = _run_case(factory, 2 * N, "lcp", engine="pwl")
    return name, out, pwl_ref


def test_trbdf2_closed_form_and_pwl_parity(trbdf2_runs):
    name, out, pwl_ref = trbdf2_runs
    b_leg, b_lcp, p_leg, p_lcp = TRBDF2_BOUNDS[name]
    r_pwl, y_pwl, _ = pwl_ref
    t_pwl = np.asarray(r_pwl.times)
    for mode in ("legacy", "lcp", "auto"):
        r, y, yc = out[mode]
        err = float(np.max(np.abs(y - yc)))
        eb = b_lcp if mode == "lcp" else b_leg
        assert err <= eb, (name, mode, err, eb)
        assert len(r.reinit_records) == 0, (name, mode)
        y_interp = np.interp(t_pwl, np.asarray(r.times), y)
        parity = float(np.max(np.abs(y_interp - y_pwl)))
        pb = p_lcp if mode == "lcp" else p_leg
        assert parity <= pb, (name, mode, parity, pb)


def test_trbdf2_lcp_and_loop_release_diagnostics(trbdf2_runs):
    name, out, _ = trbdf2_runs
    r_leg, y_leg, _ = out["legacy"]
    r_lcp, y_lcp, _ = out["lcp"]
    r_auto, y_auto, _ = out["auto"]
    # mode_selection='auto' on trbdf2 resolves to legacy settle and matches bit-for-bit
    assert r_auto.diagnostics["mode_selection_auto"] == {
        "requested": "auto",
        "chosen": "legacy",
        "reason": "engine 'trbdf2' (no 'auto' rule there yet)",
    }
    # ... and takes legacy's steps. Not bit for bit: each run builds its own circuit, and under
    # 1e-12 input fuzz (tools/fuzzplug.py) the two differ by a few ulp per element, which moved
    # clamp's v(n) by <= 9.7e-8 V of 25.4 V (3.8e-9 relative, seeds 1-13 read) with the same step
    # count; 61 of 61 seeds pass the bound (2026-12-18; bit equality failed 55 of 61).
    # Bound 1e-7 relative, derivation: fuzz spread 3.8e-9 (26x under it); on clamp the lcp path
    # sits 4.4e-6 V (1.74e-7) off legacy's, so the band tells the two paths apart there. On leg
    # the two paths differ by only 1.3e-8, inside the band: there the "chosen" assertion above is
    # the real guard, not this band.
    t_grid = np.linspace(0.0, float(r_leg.times[-1]), 2001)
    assert len(r_auto.times) == len(r_leg.times)
    y_a = np.interp(t_grid, np.asarray(r_auto.times), y_auto)
    y_l = np.interp(t_grid, np.asarray(r_leg.times), y_leg)
    assert np.max(np.abs(y_a - y_l)) <= 1e-7 * np.max(np.abs(y_leg)), name
    # legacy vs lcp parity on a uniform grid
    y0 = np.interp(t_grid, np.asarray(r_leg.times), y_leg)
    y1 = np.interp(t_grid, np.asarray(r_lcp.times), y_lcp)
    # clamp: the two selections take different steps since TR-BDF2's stage-point
    # interpolation test (3.2): legacy's settle leaves v(n) a 1e-10 V residue as
    # it leaves 0 V, which the test resolves at atol 1e-12 (28 rejects; lcp reads
    # 0 V, none). Both read the closed form to 7.5065e-6 V as before; the parity
    # is two interpolations of one solution, measured 4.43e-6 V, bound 10x. The
    # 1e-7 before was grid identity, not accuracy: with the test's absolute floor
    # raised 10-1000x atol (no rejects) the grids still differ (the accepted
    # step's ratio bounds the next h) and parity read 2.1e-4 .. 3.7e-4 V.
    tol_grid = 2e-4 if name == "leg" else 4.5e-5 if name == "clamp" else 1e-7
    assert np.max(np.abs(y1 - y0)) <= tol_grid, name

    ms = r_lcp.diagnostics["mode_selection"]
    assert ms["errors"] == 0 and ms["inconsistent"] == 0 and ms["settle_rounds_total"] == 0
    assert ms["lcp_count"] > 0
    assert r_lcp.counters["ideal_loop_releases"] == 0
    if name == "rl_buck":
        assert r_leg.counters["ideal_loop_releases"] == 20
        assert r_auto.counters["ideal_loop_releases"] == 20
        assert ms["lcp_count"] == 40
        assert ms["shorted_held"] == 20 and ms["shorted_released"] == 0
    elif name == "leg":
        assert r_leg.counters["ideal_loop_releases"] == 0
        assert ms["lcp_count"] == 21
        assert ms["shorted_held"] == 42 and ms["shorted_released"] == 0
    else:
        assert r_leg.counters["ideal_loop_releases"] == 0
        assert ms["lcp_count"] == 6


@pytest.mark.parametrize("mode", ["legacy", "lcp", "auto"])
def test_trbdf2_loop_of_source_closed_switch_and_ideal_diode_is_refused(mode):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 5.0)
    b.add_ideal_switch("S", "a", "k", 0.0, 0.0)
    b.add_diode("D", "k", "gnd", form="branch", R_on=0.0, g_off=0.0)
    b.add_resistor("R", "k", "gnd", 10.0)
    m = p.SwitchStateMask(b.graph.num_switches)
    m.set(b.switch_index_of("S"), True)
    with pytest.raises(p.UnsupportedError) as ei:
        _sim(b, mode, engine="trbdf2", t_end=1e-5, switch_fn=lambda t: m)
    e = ei.value
    assert (e.engine, e.feature, e.device, e.kind) == (
        "trbdf2", "ideal_voltage_loop", "D", "Diode"
    )
    loop = _loop_order(str(e))
    ring = ["V", "S", "D"]
    rots = [ring[k:] + ring[:k] for k in range(3)]
    assert loop in rots + [r[::-1] for r in rots], loop


@pytest.mark.parametrize("mode", ["legacy", "lcp", "auto"])
def test_trbdf2_loop_forward_biasing_an_ideal_diode_is_refused_by_name(mode):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 5.0)
    b.add_resistor("R", "a", "gnd", 10.0)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=0.0)
    with pytest.raises(p.UnsupportedError) as ei:
        _sim(b, mode, engine="trbdf2", t_end=1e-5)
    e = ei.value
    assert (e.engine, e.feature, e.device, e.kind) == (
        "trbdf2", "ideal_voltage_loop", "D", "Diode"
    )
    assert set(_loop_order(str(e))) == {"V", "D"}


@pytest.mark.parametrize("mode", ["legacy", "lcp", "auto"])
def test_trbdf2_loop_of_several_ideal_diodes_is_named_element_by_element(mode):
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 10.0)
    b.add_diode("D1", "a", "b", form="branch", R_on=0.0, g_off=1e-9)
    b.add_diode("D2", "b", "c", form="branch", R_on=0.0, g_off=1e-9)
    b.add_diode("D3", "c", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_resistor("R0", "b", "gnd", 10.0)
    with pytest.raises(p.UnsupportedError) as ei:
        _sim(b, mode, engine="trbdf2", t_end=1e-4)
    e = ei.value
    assert (e.engine, e.feature, e.kind) == ("trbdf2", "ideal_voltage_loop", "Diode")
    loop = _loop_order(str(e))
    ring = ["V1", "D1", "D2", "D3"]
    rots = [ring[k:] + ring[:k] for k in range(4)]
    assert loop in rots + [r[::-1] for r in rots], loop


@pytest.mark.parametrize("mode", ["legacy", "lcp"])
@pytest.mark.parametrize("cut_frac", [0.9, 1.0])
def test_trbdf2_resume_from_across_ideal_loop_commutation(mode, cut_frac):
    b, kw, Tb, read_y, _ = _rl_buck_circuit(periods=5)
    full = _sim(b, mode, engine="trbdf2", **kw)
    t_cut = cut_frac * Tb
    b1, kw1, _, _, _ = _rl_buck_circuit(periods=5)
    b2, kw2, _, _, _ = _rl_buck_circuit(periods=5)
    r1 = _sim(b1, mode, engine="trbdf2", t_end=t_cut, switch_fn=kw1["switch_fn"])
    assert r1.final_snapshot.valid
    r2 = _sim(b2, mode, engine="trbdf2", t_start=t_cut, t_end=kw2["t_end"],
              switch_fn=kw2["switch_fn"], resume_from=r1.final_snapshot)
    assert len(r1.reinit_records) == 0 and len(r2.reinit_records) == 0
    assert abs(float(read_y(r2)[-1]) - float(read_y(full)[-1])) <= 1e-7
    expected_releases = 5 if mode == "legacy" else 0
    assert full.counters["ideal_loop_releases"] == expected_releases
    assert (r1.counters["ideal_loop_releases"]
            + r2.counters["ideal_loop_releases"]) == expected_releases


def _island_buck_circuit(c_aux, g_off_aux, *, aux_fn):
    V, L, R, Tb, D = 24.0, 1e-3, 10.0, 20e-6, 0.5
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", V)
    b.add_ideal_switch("S", "vin", "sw", 0.0, 0.0)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=0.0)
    b.add_inductor("L", "sw", "out", L, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    # Auxiliary floating capacitor island (x, y) held to ground when S_aux is closed
    b.add_switch("S_aux", "x", "gnd", 1e3, g_off_aux)
    b.add_diode("D_aux", "gnd", "y", 1e3, g_off_aux)
    b.add_capacitor("C_aux", "x", "y", c_aux, 0.0)
    ns = b.graph.num_switches
    idx_s = b.switch_index_of("S")
    idx_aux = b.switch_index_of("S_aux")
    pwm = p.make_pwm_switch_fn(1 / Tb, D, idx_s, ns, 0.0)

    def fn(t):
        m = pwm(t)
        m.set(idx_aux, bool(aux_fn(t, Tb)))
        return m

    return b, fn, Tb


def test_trbdf2_lcp_climbs_conditioning_ladder_at_loop_closing_edge():
    # S_aux opens at t = Tb while S closes onto ON ideal diode D: the floating
    # C_aux island makes the initial probe step singular, so mode_site climbs
    # the conditioning ladder and solves cleanly under 'lcp' as under 'legacy'.
    runs = {}
    for mode in ("legacy", "lcp"):
        b, fn, Tb = _island_buck_circuit(1e-5, 2e-11, aux_fn=lambda t, Tb: t < Tb)
        runs[mode] = _sim(b, mode, engine="trbdf2", t_end=5 * Tb, switch_fn=fn)
    r_leg, r_lcp = runs["legacy"], runs["lcp"]
    assert r_leg.counters["ideal_loop_releases"] == 5
    assert r_lcp.counters["ideal_loop_releases"] == 0
    assert r_lcp._trbdf2_stats["probe_floor_used"] > 0.0
    ms = r_lcp.diagnostics["mode_selection"]
    assert ms["errors"] == 0 and ms["inconsistent"] == 0
    assert abs(float(r_lcp.i("L")[-1]) - float(r_leg.i("L")[-1])) <= 1e-6


@pytest.mark.parametrize("mode", ["legacy", "lcp"])
def test_trbdf2_lcp_resume_at_singular_loop_closing_boundary_raises_cleanly(mode):
    # Resuming at t_start = Tb where D is ON, S closes onto D, and S_aux opens
    # an unresolvable floating capacitor island (singular up to dt_cap):
    # mode_site falls back to settle_by_sign and probes m_site safely instead
    # of reading an empty x_trial; both 'legacy' and 'lcp' raise SimulationAborted.
    b1, fn1, Tb = _island_buck_circuit(1.0, 1e-12, aux_fn=lambda t, Tb: True)
    r1 = _sim(b1, mode, engine="trbdf2", t_end=Tb, switch_fn=fn1)
    assert r1.final_snapshot.valid
    b2, fn2, _ = _island_buck_circuit(1.0, 1e-12, aux_fn=lambda t, Tb: False)
    with pytest.raises(p.SimulationAborted, match="numerically singular"):
        _sim(b2, mode, engine="trbdf2", t_start=Tb, t_end=2 * Tb, switch_fn=fn2,
             resume_from=r1.final_snapshot)


def test_trbdf2_clamp_start_files_no_round_off_record():
    # the round-off draw that filed a t = 0 capacitor_loop of 2.4e-28 C (loop residual
    # 2.4e-23 V at 0 V): a residual under the solve's round-off moves nothing
    I0, C, R = 1.0, 10e-6 * (1 - 7 * 2.2e-16), 100.0 * (1 - 3 * 2.2e-16)
    b = p.CircuitBuilder()
    b.add_sine_current_source("I", "n", "gnd", 0.0, I0, F)
    b.add_diode("D", "n", "gnd", form="branch", R_on=0.0, g_off=0.0)
    b.add_capacitor("C", "n", "gnd", C, 0.0)
    b.add_resistor("R", "n", "gnd", R)
    r = _sim(b, "lcp", engine="trbdf2", t_end=3 * T)
    assert len(r.reinit_records) == 0
