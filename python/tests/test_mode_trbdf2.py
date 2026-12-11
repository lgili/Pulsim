"""add-complementarity-mode-selection 6.3 / 6.4 on trbdf2 (DECISIONS F7 + F9): under
mode_selection='lcp' no zero-time cascade round flips a bit; each event instant is one probe and one
LCP, and the selector releases an ON diode that only pins a gauge island (F9). The 6.2 list and the
bridges agree with the default settle within the default's own integration error against the
trbdf2 rtol 1e-10 references of test_mode_pwl.py."""
from __future__ import annotations

import numpy as np
import pytest

import pulsim as p
from tests.oracles import lcp_pulsim_bridge as B
from tests.test_mode_pwl import BRIDGES, LCP_LIST, T, _buck

from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)

GON, GOFF = 1e3, 1e-9


def _run(b, t_end, fn=None, **kw):
    if fn is not None:
        kw["switch_fn"] = fn
    return p.simulate(b, t_end=t_end, engine="trbdf2", **kw)


def _end(r, node):
    if node == "p-n":
        return float(np.asarray(r.v("p"))[-1] - np.asarray(r.v("n"))[-1])
    return float(np.asarray(r.v(node))[-1])


def _one_lcp(r, inconsistent=0, n_diodes=0):
    # F7: no cascade round flips a bit under 'lcp' (settle rounds 0) and the chatter guard never
    # gives up (mask cycles 0); F9 keeps the floating bridges from pinning their rail's common mode.
    # An instant the check calls inconsistent falls back to the counted settle by sign (F10): it
    # may flip each diode once, so it adds at most n_diodes rounds per such instant.
    ms = r.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] <= n_diodes * inconsistent and ms["mask_cycles"] == 0
    assert ms["errors"] == 0 and ms["inconsistent"] <= inconsistent and ms["capped"] == 0
    return ms


def _within_default_error(v1, v0, ref):
    # the LCP moves an event instant by at most the default's own location error: the 'lcp'
    # value is as close to the reference as twice the default's error, plus 1e-6 relative
    assert abs(v1 - ref) <= 2 * abs(v0 - ref) + 1e-6 * abs(ref), (v1, v0, ref)


@pytest.mark.parametrize("name,make,t_end,dt,node,ref,tol", LCP_LIST, ids=[c[0] for c in LCP_LIST])
def test_lcp_list_on_trbdf2(name, make, t_end, dt, node, ref, tol):
    b, fn = make()
    r0 = _run(b, t_end, fn)
    b, fn = make()
    r1 = _run(b, t_end, fn, mode_selection="lcp")
    _one_lcp(r1)
    _within_default_error(_end(r1, node), _end(r0, node), ref)


@pytest.mark.parametrize("fam,node,ref,tol", BRIDGES, ids=[c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2(fam, node, ref, tol):
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    # three-phase: one DCM-entry instant reads the two ON pins at -1.4e-7 / -1.9e-7 A on a 1.8e-10 s
    # probe, the C filter's round-off (F10); the check now bounds an ON reading by the probe
    # solve's own resolution (F11: 1.7e-6 A there, 9x the reading, against the fixed 5e-9 A), so
    # the count is no longer decided at round-off: no instant is inconsistent, no settle round runs.
    _one_lcp(r1)
    _within_default_error(_end(r1, node), _end(r0, node), ref)


def _masks(r):
    s = np.asarray(r.switch_states)
    return ["".join(str(int(b)) for b in np.ravel(s[i])) for i in range(1, len(s))
            if not np.array_equal(s[i], s[i - 1])]


def _without_pins(seq):
    # drop a mask that is a strict subset of the one before and a strict superset of the one
    # after: a partial turn-off whose last ON diode only pins the floating rail (F9)
    sub = lambda a, b: a != b and all(x <= y for x, y in zip(a, b))  # noqa: E731
    return [m for k, m in enumerate(seq)
            if not (0 < k < len(seq) - 1 and sub(m, seq[k - 1]) and sub(seq[k + 1], m))]


@pytest.mark.parametrize("fam", [c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2_commutate_as_the_default(fam):
    """6.3's bridge cell, by mask changes (commutation_events is not filled alike, DECISIONS F8):
    'lcp' takes the default's sequence of masks, without the default's gauge pins (F9)."""
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    m1 = _masks(r1)
    assert m1 == _without_pins(m1) and m1 == _without_pins(_masks(r0))


@pytest.mark.parametrize("kc", [-4, -2, 3, 5])
def test_default_bridge_pair_turns_on_once(kc):
    """13.22 (a): ulp draws of C that made the DEFAULT settle on esdirk43 turn the V_f = 0.7
    bridge's series pair on, off 2e-9 s later and on again 5e-6 s after that (the landing on one
    diode's own zero read the floating island's g_off common mode 0.019 V off, and the chatter
    guard decided the pair from the step's end). Every turn-on is now one mask change: the
    default's sequence is the 'lcp' one, with no pair turned off within 1e-6 s of its turn-on."""
    def build():
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0, 50.0, 0.0)
        for n, a, c in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
            b.add_diode(n, a, c, GON, GOFF, 0.0, 0.7, form="conductance")
        b.add_capacitor("C", "p", "n", 1e-3 * (1 + kc * 2.2e-16))
        b.add_resistor("R", "p", "n", 100.0)
        return b
    r0, r1 = _run(build(), 0.2), _run(build(), 0.2, mode_selection="lcp")
    assert _masks(r1) == _without_pins(_masks(r0))
    s, t = np.asarray(r0.switch_states).reshape(len(r0.times), -1), np.asarray(r0.times)
    on = [t[i] for i in range(1, len(t)) if s[i].sum() > s[i - 1].sum()]
    off = [t[i] for i in range(1, len(t)) if s[i].sum() == 0 < s[i - 1].sum()]
    assert not any(0 < b - a < 1e-6 for a in on for b in off), (on, off)


def test_lcp_hysteresis_half_wave_rectifier_on_trbdf2():
    """6.4: V_th = 0.5 V, V_f = 0 is a hysteresis band; the LCP holds the diode OFF inside it."""
    def make():
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 50.0)
        b.add_diode("D", "in", "out", GON, GOFF, 0.5)
        b.add_resistor("R", "out", "gnd", 100.0)
        b.add_capacitor("C", "out", "gnd", 100e-6)
        return b
    r0, r1 = _run(make(), 0.04), _run(make(), 0.04, mode_selection="lcp")
    ms = _one_lcp(r1)
    # one LCP per instant (F7): the LCP, not a settle, decides the band (2 releases in 0.04 s)
    assert ms["hysteresis_released"] > 0
    _within_default_error(_end(r1, "out"), _end(r0, "out"), 2.345320201)   # trbdf2 rtol 1e-10


def test_lcp_banded_dcm_buck_on_trbdf2_equals_the_default():
    """6.4: V_th = 1e-2: the LCP decides as the settle; the run equals the default within 1e-9."""
    b, fn = _buck(vth=1e-2)
    r0 = _run(b, 400 * T, fn)
    b, fn = _buck(vth=1e-2)
    r1 = _run(b, 400 * T, fn, mode_selection="lcp")
    _one_lcp(r1)
    assert np.asarray(r1.times).shape == np.asarray(r0.times).shape
    assert np.max(np.abs(np.asarray(r1.states) - np.asarray(r0.states))) <= 1e-9


def _bcm_boost():
    # event-queue 11.2's boost at the conduction boundary: the output is a source, so every period
    # starts from i_L = 0; Vout is bisected on the exact engine until the diode's turn-off falls on
    # the gate's turn-on at t = T (stepper DECISIONS 38)
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_switch("S", "sw", "gnd", GON, GOFF)
    b.add_diode("D1", "sw", "out", GON, GOFF, 0.0)
    b.add_voltage_source("Vo", "out", "gnd", 23.999399535051662)
    b.add_resistor("Rb", "out", "gnd", 1e3)
    return b, p.make_pwm_switch_fn(1 / T, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)


@pytest.mark.parametrize("mode", [None, "lcp"])
def test_coincident_gate_edge_and_diode_turn_off_agree_with_the_exact_engine(mode):
    """event-queue 11.2 (trbdf2 part, partial): a gate turn-on and a diode turn-off at one instant.
    Both forms match the exact engine within a bound derived from the step tolerances; under 'lcp'
    no more LCPs run than there are event instants (a run total). Per-instant counts (traced, not
    asserted here) are in stepper DECISIONS 38."""
    n = 40
    b, fn = _bcm_boost()
    ex = p.simulate(b, t_end=n * T, engine="exact", switch_fn=fn)
    b, fn = _bcm_boost()
    kw = {} if mode is None else {"mode_selection": mode}
    r = _run(b, n * T, fn, **kw)
    t_off = [float(t) for t, k in zip(ex.event_times, ex.event_types) if k == 2]
    assert t_off and abs(t_off[0] - T) <= 1e-10 * T   # the oracle's crossing is on the edge
    # the engine's instant is the exact one within the landing rule's slack (h_min = 2.6e-16 s)
    assert all(abs(e.t_estimated - T) <= 1e-10 * T for e in r.commutation_events)
    te, ie = np.asarray(ex.times), np.asarray(ex.i("L"))
    t, i = np.asarray(r.times), np.asarray(r.i("L"))
    for k in range(n):   # the peak at each turn-off edge (left limit)
        tk = k * T + T / 2
        sel = (t > k * T) & (t <= tk)
        # bound: each accepted step's local error is within atol + rtol |i| (defaults 1e-8, 1e-5)
        # and the on-mode (L with R_on) is non-expansive, so the errors add over the steps
        bound = sel.sum() * (1e-8 + 1e-5 * 0.6)
        assert abs(i[np.searchsorted(t, tk - 1e-18)] - ie[np.searchsorted(te, tk - 1e-18)]) <= bound
    if mode == "lcp":
        ms = _one_lcp(r)
        assert ms["inconsistent"] == 0
        # one LCP per instant: two event instants per period (turn-off edge; turn-on + diode)
        assert ms["lcps"] <= 2 * n


def test_lcp_tie_at_a_zero_start_takes_the_exact_engines_mode():
    """stepper DECISIONS 39: at t = 0 the boost's diode has v = i = 0, a tie (OFF and ON are both
    complementary on the probe). Under 'lcp' the tie is re-posed on the next step, where the switch's
    drop forward-biases the diode: ON, the exact engine's mode, decided at one site. Before: OFF,
    then three diode events at t = 0 until the chatter guard gave up."""
    make = {c[0]: c for c in LCP_LIST}["boost_50"][1]
    b, fn = make()
    ex = p.simulate(b, t_end=2 * T, engine="exact", switch_fn=fn)
    b, fn = make()
    r = _run(b, 2 * T, fn, mode_selection="lcp")
    # first interval: the switch and the diode both conduct, on both engines
    assert np.ravel(ex.switch_states[1]).all() and np.ravel(r.switch_states[1]).all()
    ms = _one_lcp(r)
    assert ms["ties"] == 0 and ms["cached_sites"] == 0


@pytest.mark.parametrize("fam", ["bridge1_vf0", "bridge1_vf07"])
def test_lcp_bridge_turn_ons_are_decided_once_at_the_exact_engines_instants(fam):
    """stepper DECISIONS 39: a landing short of a turn-on by less than the instant's resolution
    (dt_floor = max(h_min, 1e-4 h), within which the diode-event path carries a crossing as at t) is
    probed at that resolution, so the turn-on is decided at the landing: no later site at the same t
    (cached_sites 0). Before: the landing kept the old mode and a diode event at the same t turned
    the pair on (bridge1_vf07 at 0.1537 s); with the instant record but without the landing's
    resolution probe this read cached_sites 6, mask_cycles 2."""
    ex = p.simulate(B.FAMILIES[fam].builder(0.0), t_end=0.2, engine="exact")
    r = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    assert r.diagnostics["mode_selection"]["cached_sites"] == 0
    t_on = np.array([t for t, k in zip(ex.event_times, ex.event_types) if k == 1 and t > 0.05])
    t_ev = np.array([e.t_estimated for e in r.commutation_events])
    assert len(t_on) >= 10
    # each exact turn-on has an 'lcp' event within TWO resolutions of its step (r = 2e-8 s at
    # h = 2e-4 s): the landing may sit up to r short of the step's own crossing (that is what the
    # resolution probe is for), and the step's crossing estimate is itself carried to within r of
    # the trajectory's crossing (the diode-event path's rule). One r failed on Linux and Windows
    # (2.153e-8 s; 1.75e-9 s on macOS: which side of r a landing falls on is decided at round-off).
    # A turn-on decided one step late would be 2e-4 s away, 5000 times this bound.
    assert max(np.min(np.abs(t_ev - t)) for t in t_on) <= 4e-8


def _tie_and_crossing(tau, turn_on):
    # D_A: a sine from 0 behind R, v = i = 0 at t = 0 (a tie, forward over the next step).
    # D_B: decided at t = 0 (ON for a turn-off, reverse-biased for a turn-on), its own crossing at
    # tau, inside the first step (h = 2e-8 s at t_end = 2e-3 s).
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("VA", "a", "gnd", 0.0, 10.0, 50.0, 0.0)
    b.add_diode("DA", "a", "ra", GON, GOFF, 0.0)
    b.add_resistor("RA", "ra", "gnd", 10.0)
    b.add_sine_voltage_source("VB", "b", "gnd", 0.0, 10.0, 50.0, -2 * np.pi * 50.0 * tau)
    b.add_diode("DB", *(("b", "rb") if turn_on else ("rb", "b")), GON, GOFF, 0.0)
    b.add_resistor("RB", "rb", "gnd", 10.0)
    return b


@pytest.mark.parametrize("turn_on", [False, True], ids=["turn_off", "turn_on"])
def test_lcp_tie_next_to_a_decided_crossing_keeps_the_exact_engines_instant(turn_on):
    """stepper DECISIONS 40: a tie at t = 0 is re-posed on the next step with the decided ports
    fixed, and that pose has no horizon cap, so D_B (decided, crossing at tau inside that step) reads
    as a contradiction and is freed (`unfixed`), and the LCP re-decides it early. The site's own
    probe judges the selected mode (`judge_resolved` at dt_site): D_B early fails it (its gap or
    current at the probe is the full pre-crossing value), the selection is counted inconsistent and
    settled by sign from it, and D_B commutates at tau, as on the exact engine."""
    tau, te = 5e-9, 2e-3
    ex = p.simulate(_tie_and_crossing(tau, turn_on), t_end=te, engine="exact")
    r = _run(_tie_and_crossing(tau, turn_on), te, mode_selection="lcp")
    d = _run(_tie_and_crossing(tau, turn_on), te)
    t_ex = [float(t) for t, k in zip(ex.event_times, ex.event_types) if k == (1 if turn_on else 2)]
    assert abs(t_ex[0] - tau) <= 1e-12 * te
    # the first interval's mode is the exact engine's: D_A ON (the tie), D_B as decided at t = 0
    assert np.ravel(r.switch_states[1]).tolist() == np.ravel(ex.switch_states[0]).tolist()
    # D_B's commutation: the engine locates it at the resolution of its step, dt_floor = 1e-4 h =
    # 2e-12 s at h = 2e-8 s; bound two resolutions (measured 0 and 8.4e-13 s on macOS, as the default). An
    # early decision at t = 0 would be tau = 5e-9 s away, 1250 times the bound.
    t_ev = [e.t_estimated for e in r.commutation_events]
    t_def = [e.t_estimated for e in d.commutation_events]
    assert t_ev and t_def and abs(t_ev[0] - t_ex[0]) <= 4e-12 and abs(t_def[0] - t_ex[0]) <= 4e-12
    ms = r.diagnostics["mode_selection"]
    # the path this test is for: D_B freed in the tie pass (its current / gap at the end of the
    # 2e-8 s pose is ~5e-6 of full scale past zero, far beyond the selector's band) and the early
    # mode refused by the probe's judge
    assert ms["unfixed"] >= 1 and ms["inconsistent"] >= 1 and ms["mask_cycles"] == 0
