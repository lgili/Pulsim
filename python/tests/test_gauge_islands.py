"""add-complementarity-mode-selection D10 / DECISIONS F14: gauge islands of the ideal form.

A single-phase bridge with branch-form diodes of g_off = 0 leaves its DC rail {p, n} with no path
to ground while every diode is OFF. On the exact engine the rail's common mode is reported at the
centre of the interval its four OFF diodes allow; with V_on = 0 and the source between a and
ground that centre is v(p) + v(n) = v(a), i.e. v(p) = (v(a) + v_C) / 2 (hand case, DESIGN.md).
"""

import warnings

import numpy as np
import pytest

import pulsim as p

VS, F, C, R, R_ON = 100.0, 50.0, 1e-3, 100.0, 0.01
EPS = np.finfo(float).eps


def _bridge(r_on=R_ON):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, VS, F)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, g_off=0.0, form="branch", R_on=r_on)
    b.add_capacitor("C", "p", "n", C)
    b.add_resistor("R", "p", "n", R)
    return b


@pytest.fixture(scope="module")
def run():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=0.05, engine="dsed")
    t = np.asarray(r.times if hasattr(r, "times") else r.time)
    s = np.asarray(r.switch_states).reshape(len(t), -1)
    v = {k: np.asarray(r.v(k)) for k in "apn"}
    return r, t, s, v, s.sum(axis=1) == 0


def test_island_potential_is_the_centre_of_the_allowed_interval(run):
    _, _, _, v, off = run
    assert off.sum() > 100   # the run has OFF intervals
    vc = v["p"] - v["n"]
    centre = 0.5 * (v["a"] + vc)
    # the centre is (L + U)/2 of O(Vs) terms, a handful of roundings each
    bound = 64 * EPS * (np.abs(v["a"]) + np.abs(vc))
    assert np.all(np.abs(v["p"] - centre)[off] <= bound[off])


def test_no_boundary_diode_violates_its_off_condition(run):
    _, _, _, v, off = run
    va, vp, vn = v["a"], v["p"], v["n"]
    vd = np.stack([va - vp, -vp, vn - va, vn])[:, off]   # D1, D3, D2, D4 (V_on = 0)
    # the judge's OFF-side tolerance (DECISIONS F11): 1e-9 of the voltage scale
    assert vd.max() <= 1e-9 * VS
    # the OFF interval is valid (width = v_C - |v_a| >= 0) and ends where it closes
    assert ((vp - vn) - np.abs(va))[off].min() >= -1e-9 * VS


def test_island_charge_is_conserved_across_mode_changes(run):
    _, t, _, v, off = run
    vc = v["p"] - v["n"]
    starts = np.where(off[1:] & ~off[:-1])[0] + 1
    ends = np.where(off[:-1] & ~off[1:])[0]
    assert len(starts) >= 2
    for i0 in starts:
        later = ends[ends >= i0]
        i1 = later[0] if len(later) else len(t) - 1
        # inside the island mode only R discharges C: exact RC decay (no charge leaves the island)
        k = np.arange(i0, i1 + 1)
        decay = vc[i0] * np.exp(-(t[k] - t[i0]) / (R * C))
        assert np.all(np.abs(vc[k] - decay) <= 1e-9 * np.abs(vc[i0]))
        # entering it the capacitor voltage is continuous: |dv_C/dt| <= v_C/(RC) on both sides
        # of a turn-off (the diode current is 0 there)
        assert abs(vc[i0] - vc[i0 - 1]) <= 2 * (t[i0] - t[i0 - 1]) * vc[i0 - 1] / (R * C)


def test_gauge_nodes_lists_the_island(run):
    r = run[0]
    assert r.diagnostics["gauge_nodes"] == {"0b0000 N=4": ["p", "n"]}


def test_lcp_on_a_gauge_mode_is_refused_by_name():
    with pytest.raises(p.UnsupportedError, match="gauge island"):
        p.simulate(_bridge(), t_end=0.02, engine="dsed", mode_selection="lcp")


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_other_engines_keep_the_refusal(engine):
    kw = {"dt": 1e-5} if engine == "pwl" else {}
    with pytest.raises(p.UnsupportedError, match="no path to ground"):
        p.simulate(_bridge(), t_end=0.02, engine=engine, **kw)


def test_island_bounded_only_by_switches_is_still_refused():
    # V - S1 - c, C c-d, d - S2 - gnd, both open: no diode bounds the common mode, no centre
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 10.0)
    b.add_resistor("Rs", "s", "x", 1.0)
    b.add_switch("S1", "x", "c", g_off=0.0, form="branch", R_on=0.0)
    b.add_capacitor("Cf", "c", "d", 1e-6)
    b.add_switch("S2", "d", "gnd", g_off=0.0, form="branch", R_on=0.0)

    def gate(t):
        m = p.SwitchStateMask(2)
        m.set(0, t < 5e-4)
        m.set(1, t < 5e-4)
        return m

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.UnsupportedError, match="no path to ground"):
            p.simulate(b, t_end=1e-3, engine="dsed", switch_fn=gate)


@pytest.mark.parametrize("element,refused", [("vccs", True), ("ideal_transformer", True),
                                             ("resistor", False)])
def test_a_kind_outside_the_whitelist_on_a_gauge_island_is_still_refused(element, refused):
    # DECISIONS F14 condition (2): the pinned gauge needs a circuit of R, C, L, sources, switches
    # and ungated diodes; any other kind (a VCCS driven from the source: non-reciprocal; an ideal
    # transformer) keeps the floating_node refusal (complementarity 7.3.4). The control: a
    # resistor across the same island is in the whitelist and runs.
    b = _bridge()
    if element == "ideal_transformer":
        b.add_ideal_transformer("T1", "p", "n", "s", "gnd", 2.0)
        b.add_resistor("Rs", "s", "gnd", 50.0)
    elif element == "vccs":
        b.add_vccs("G1", "a", "gnd", "p", "n", 1e-5)
    else:
        b.add_resistor("R2", "p", "n", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if refused:
            with pytest.raises(p.UnsupportedError, match=r"node\(s\) p, n have no path to ground"):
                p.simulate(b, t_end=0.02, engine="dsed")
        else:
            r = p.simulate(b, t_end=0.02, engine="dsed")
            assert np.max(np.asarray(r.v("p"))) > 1.0


def test_a_run_that_starts_in_the_gauge_mode_runs():
    # a switch_fn starts every diode bit OFF: the first mode is the gauge mode (review F14)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=0.02, engine="dsed", switch_fn=lambda t: p.SwitchStateMask(4))
    v = {k: np.asarray(r.v(k)) for k in "apn"}
    s = np.asarray(r.switch_states).reshape(len(v["a"]), -1)
    off = s.sum(axis=1) == 0
    vc = v["p"] - v["n"]
    assert off.any() and (~off).any()
    assert np.all(np.abs(v["p"] - 0.5 * (v["a"] + vc))[off]
                  <= 64 * EPS * (np.abs(v["a"]) + np.abs(vc))[off])


# --- DECISIONS F16: uneven bounds (three-phase) and the readers of the pinned rows ---------

PH3 = (0.0, -2 * np.pi / 3, 2 * np.pi / 3)
R3, C3 = 100.0, 100e-6


def _bridge3():
    b = p.CircuitBuilder()
    for x, ph in zip("abc", PH3):
        b.add_sine_voltage_source("V" + x, x, "gnd", 0.0, VS, F, ph)
        b.add_diode("Dt" + x, x, "p", g_off=0.0, form="branch", R_on=R_ON)
        b.add_diode("Db" + x, "n", x, g_off=0.0, form="branch", R_on=R_ON)
    b.add_capacitor("C", "p", "n", C3)
    b.add_resistor("R", "p", "n", R3)
    return b


def _phases(t):
    return np.stack([VS * np.sin(2 * np.pi * F * t + q) for q in PH3])


def test_three_phase_turn_on_where_the_bound_switches_inside_the_off_interval():
    # The island {p, n} is bounded below by the three top diodes (max of the phases) and above by
    # the three bottom ones (min): the diode that sets each bound changes inside every OFF interval,
    # so the centre (max + min + v_C)/2 has a kink there. The interval closes (turn-on) where
    # v_C = max - min; from the run's own first OFF sample v_C decays as exp(-t/RC) (closed form).
    from scipy.optimize import brentq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge3(), t_end=0.02, engine="dsed")
    t = np.asarray(r.times)
    s = np.asarray(r.switch_states).reshape(len(t), -1)
    vp, vn = np.asarray(r.v("p")), np.asarray(r.v("n"))
    vc, vv = vp - vn, _phases(t)
    off = s.sum(axis=1) == 0
    centre = 0.5 * (vv.max(0) + vv.min(0) + vc)
    assert np.all(np.abs(vp - centre)[off] <= (64 * EPS * (VS + np.abs(vc)))[off])

    def env(tt):
        v = _phases(np.atleast_1d(tt))
        return (v.max(0) - v.min(0))[0]

    starts = np.where(off[1:] & ~off[:-1])[0] + 1
    n_checked = 0
    for i0 in starts:
        rest = np.where(~off[i0:])[0]
        if not len(rest):
            continue
        i1 = i0 + rest[0]          # first sample after the OFF interval; i1 - 1 is the event
        k = np.arange(i0, i1)
        # a bound switch inside the interval: the phase holding the max (or the min) changes
        assert len(set(np.argmax(vv[:, k], 0))) + len(set(np.argmin(vv[:, k], 0))) > 2
        t0, v0 = t[i0], vc[i0]
        f = lambda tt: v0 * np.exp(-(tt - t0) / (R3 * C3)) - env(tt)  # noqa: E731
        grid = np.linspace(t0, t[i1], 4001)
        neg = np.where(np.array([f(g) for g in grid]) < 0)[0]
        ton = brentq(f, grid[neg[0] - 1], grid[neg[0]], xtol=1e-16)
        # measured <= 2.4e-15 s (default and dt = 1e-6); 1e-10 s is 1e-4 of the 1 us sample gap
        assert abs(t[i1 - 1] - ton) <= 1e-10
        n_checked += 1
    assert n_checked >= 5



def test_two_crossings_inside_one_scan_interval_are_found():
    # DECISIONS F17: v_C a hair (1e-5 V) below the line-line peak E = sqrt(3) VS, no load to
    # speak of: the envelope max - min exceeds v_C for 2.16 us around its peak at T/12, inside one
    # 100 us poll interval (dt = 1 ms), both of its crossings of the boundary predicates between
    # two scan points. The scan alone missed it (no conduction, v_C decays); the bounding pairs'
    # no-crossing certificate (each pair sum is affine in the state) halves down to it.
    E, d, rl, cl = np.sqrt(3) * VS, 1e-5, 1e9, 1e-3
    t_pk = 1 / (12 * F)
    b = p.CircuitBuilder()
    for x, ph in zip("abc", PH3):
        b.add_sine_voltage_source("V" + x, x, "gnd", 0.0, VS, F, ph + np.pi / 2)
        b.add_diode("Dt" + x, x, "p", g_off=0.0, form="branch", R_on=R_ON)
        b.add_diode("Db" + x, "n", x, g_off=0.0, form="branch", R_on=R_ON)
    c0 = (E - d) * np.exp(t_pk / (rl * cl))   # v_C(t_pk) = E - d
    b.add_capacitor("C", "p", "n", cl, c0)
    b.add_resistor("R", "p", "n", rl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=0.004, engine="dsed", dt=1e-3)
    t = np.asarray(r.times)
    s = np.asarray(r.switch_states).reshape(len(t), -1)
    vc = np.asarray(r.v("p")) - np.asarray(r.v("n"))
    ton = t_pk - np.arccos(1 - d / E) / (2 * np.pi * F)
    k = int(np.argmin(np.abs(t - ton)))
    # measured 1.0e-11 s from the closed form (dt = 1e-6: 5.8e-12 s); 1e-8 s is 0.5 % of the width
    assert abs(t[k] - ton) <= 1e-8
    assert s[k].sum() == 0 and s[k + 1].sum() == 2
    # against E - d at the end: +2.8e-7 V with the conduction, -4.0e-7 V when it is missed (decay)
    assert vc[-1] - (E - d) > 0

@pytest.mark.parametrize(("d", "dt", "dvc"), [
    (1e-6, 1e-3, -7.466144171e-7), (1e-7, 1e-5, -7.864616583e-7)])
def test_turn_off_at_the_band_exit_passes_the_law_check(d, dt, dvc):
    # DECISIONS F17 (2): v_C0 = VS - d with the sine's peak at 4.95 ms, R = 1 GOhm: a ~1 us
    # conduction that starts inside the significance band, so its turn-off is the drift
    # branch's band exit g = -B (B = 1.864e-11 A). The left limit stored there read
    # -1.910e-11 A (the bracket's last move past -B) and the law check, judging it against
    # the sample's own B, raised DiodeModeInconsistentError on D1 (then on D4, its series
    # partner). Truth: the closed form (mpmath, 40 digits; R_on of two diodes = 0.02 Ohm):
    # v_C(8 ms) - (VS - d) = dvc; measured within 2e-12 V. 5e-9 V: rounding of a 100 V
    # state over the run is ~1e-12 V; a missed conduction (pure decay) reads -8.0e-7 V,
    # 1.4e-8 V away at d = 1e-7.
    phi = np.pi / 2 - 2 * np.pi * F * 4.95e-3
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, VS, F, phi)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, g_off=0.0, form="branch", R_on=R_ON)
    b.add_capacitor("C", "p", "n", C, VS - d)
    b.add_resistor("R", "p", "n", 1e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=0.008, engine="dsed", dt=dt)
    vc = np.asarray(r.v("p")) - np.asarray(r.v("n"))
    assert abs((vc[-1] - (VS - d)) - dvc) <= 5e-9


def test_recorder_of_the_island_potential_reads_the_centred_samples():
    # The recorders' closed-form segment integrals read the recovery rows, which PIN the island;
    # a probe of an island's potential takes the recorder's line of the (centred) samples instead,
    # named; a difference across the island keeps its closed form.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = p.simulate(_bridge(), t_end=0.05, engine="dsed")
    t0 = np.asarray(r0.times)
    off0 = np.asarray(r0.switch_states).reshape(len(t0), -1).sum(axis=1) == 0
    i = np.where(off0[1:] & ~off0[:-1])[0][1] + 1
    j = i + np.where(~off0[i:])[0][0] - 1
    A, B = t0[i] + 0.1 * (t0[j] - t0[i]), t0[i] + 0.9 * (t0[j] - t0[i])
    rec = p.Recorder("r", ["v(p)", "v(p,n)"], keep="every", windows=[(A, B)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # output_rtol=0: the subject is the recorder's line over the samples it steps
        # through; the release's output rule stores a subset of them, and the
        # trapezoid of that subset differs by 1.4e-6 rel (m858 map, class a)
        r = p.simulate(_bridge(), t_end=0.05, engine="dsed", recorders=[rec],
                       output_rtol=0)
    t = np.asarray(r.times)
    w = (t >= A) & (t <= B)
    vp, vn = np.asarray(r.v("p")), np.asarray(r.v("n"))
    assert np.all(np.asarray(r.switch_states).reshape(len(t), -1)[w].sum(axis=1) == 0)
    cf = r.recorder_feed["closed_form"]
    assert cf["n_line"] > 0 and "gauge island" in str(cf), cf
    got = r.recorded["r"].windows["v(p)"]["integral"][0]
    # the recorder's line over the stored centred samples (trapezoid; the window's ends
    # fall inside steps: interpolated); the pinned rows would read 0 or -v_C here
    tt = np.concatenate([[A], t[w], [B]])
    yy = np.interp(tt, t, vp)
    assert abs(got - np.trapezoid(yy, tt)) <= 1e-9 * np.trapezoid(np.abs(yy), tt)
    # v(p, n) = v_C is gauge-free: closed form, against the exact RC decay
    ta, va = t[w][0], (vp - vn)[w][0]
    vc_int = va * R * C * (np.exp(-(A - ta) / (R * C)) - np.exp(-(B - ta) / (R * C)))
    assert abs(r.recorded["r"].windows["v(p,n)"]["integral"][0] - vc_int) <= 1e-9 * abs(vc_int)


def test_periodic_steady_state_of_a_gauge_mode_is_refused_by_name():
    with pytest.raises(p.UnsupportedError, match="gauge island"):
        p.periodic_steady_state(_bridge(), period=1.0 / F, engine="exact")


def test_sensitivities_of_a_gauge_mode_are_refused_by_name():
    # the sensitivity path takes DC sources only: a switched DC source behind the ideal bridge
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "a", 1e3, 1e-9)
    b.add_resistor("Ra", "a", "gnd", 10.0)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, g_off=0.0, form="branch", R_on=R_ON)
    b.add_capacitor("C", "p", "n", 1e-6)
    b.add_resistor("R", "p", "n", 100.0)
    fn = p.make_pwm_switch_fn(1e4, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.UnsupportedError, match="gauge island"):
            p.simulate(b, t_end=3e-4, engine="dsed", switch_fn=fn, sensitivities=["R.R"])


def test_loss_port_runs_across_a_gauge_mode():
    # review F16: a boundary diode's voltage reads the island's potential, but its current is
    # identically 0 in the gauge mode, so its v*i (the only way the loss port reads v) is 0
    def tab():
        return p.LossTable(v_axis=[0.0, 10.0], i_axis=[0.0, 1.0], tj_axis=[25.0],
                           energy=np.zeros((2, 2, 1)))

    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "a", 1e3, 1e-9)
    b.add_resistor("Ra", "a", "gnd", 10.0)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, g_off=0.0, form="branch", R_on=R_ON)
    b.add_capacitor("C", "p", "n", 1e-6)
    b.add_resistor("R", "p", "n", 100.0)
    b.set_device_losses("D1", Tj=25.0, E_on=tab(), E_off=tab())
    fn = p.make_pwm_switch_fn(1e4, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=3e-4, engine="dsed", switch_fn=fn)
    assert r.diagnostics["gauge_nodes"]
    (d1,) = [x for x in r._device_losses if x.device == "D1"]
    assert np.isfinite(d1.E_cond_electrical) and d1.E_cond_electrical > 0
