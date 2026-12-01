"""add-complementarity-mode-selection task 5.1: the passivity classes the mode selection knows
(D3), on real circuits. Reference: pwl at dt = 1e-7 (the same devices: branch form since the release)."""

import warnings

import numpy as np
import pytest

import pulsim as p


def _run(b, engine, t_end=0.04, **kw):
    if engine == "pwl":
        kw.setdefault("dt", 1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, engine=engine, **kw)


def _bridge_behind_ideal_transformer():
    # 100 V / 50 Hz mains, ideal transformer n = 0.5 (secondary 50 V peak), a four-diode bridge
    # into 100 uF || 100 ohm. The DC side floats; 1 Mohm ties it to the secondary's return.
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 100.0, 50.0)
    b.add_ideal_transformer("T1", "a", "gnd", "s", "r", 0.5)
    b.add_resistor("Rr", "r", "gnd", 1e6)
    for name, an, ca in (("D1", "s", "p"), ("D2", "n", "s"), ("D3", "r", "p"), ("D4", "n", "r")):
        b.add_diode(name, an, ca, 1e3, 1e-9)
    b.add_capacitor("C", "p", "n", 100e-6)
    b.add_resistor("R", "p", "n", 100.0)
    b.add_resistor("Rn", "n", "r", 1e6)
    return b


def _vpn(r):
    return np.asarray(r.v("p")) - np.asarray(r.v("n"))


def test_bridge_behind_an_ideal_transformer_is_passive_nonreciprocal():
    b = _bridge_behind_ideal_transformer()
    r = _run(b, "dsed", mode_selection="legacy")   # legacy subject: the settle's mode guard
    cls = {"class": "passive_nonreciprocal", "device": "T1", "kind": "IdealTransformer"}
    assert r.diagnostics["mode_guard"]["passivity"] == cls
    ref = _run(_bridge_behind_ideal_transformer(), "pwl")
    # pwl at 1e-7: 31.876241231725 V; dsed default (guard, 2 repairs) 31.876241227679 V
    assert _vpn(ref)[-1] == pytest.approx(31.8762412, abs=1e-6)
    assert _vpn(r)[-1] == pytest.approx(_vpn(ref)[-1], abs=1e-7)
    # The guard judges against the decision's significance bound (exact engine session 16).
    # Truth (pwl+split, dt 1e-8): at 5.981 / 25.981 ms D1 and D4 tie (they chatter for 0.27 us,
    # then both block), so either mode is admissible there and the repairs are ~1e-7 V; at
    # 21.7896 ms D4 turns on. The settle's D4-OFF there was a real error the guard repaired
    # (0.32 V) until exact engine session 18: decisions read the parasitic cluster cut at the
    # schedule's interval, not at dt_max, and the settle now turns D4 on itself.
    g = r.diagnostics["mode_guard"]
    assert 1 <= g["repairs"] <= 4
    for tr, v in zip(g["repair_times"], g["repair_violations"]):
        assert min(abs(tr - 5.98113e-3), abs(tr - 25.98113e-3)) < 1e-7 and v < 1e-6
    # The engine's zero band at 100 V (1e-12 of the largest node voltage): inside it a diode is
    # a tie. Since the guard repair of session 6 (complementarity DECISIONS #34), D2 is ON from
    # the 20 ms repair carrying down to -6.4e-8 A (-6.4e-11 V, inside the band), while the bus
    # agrees with pwl to 4e-12 V. The absolute -1e-9 A bound was below the engine's rounding.
    band = 1e-12 * 100.0
    for name, an, ca in (("D1", "s", "p"), ("D2", "n", "s"), ("D3", "r", "p"), ("D4", "n", "r")):
        on = np.asarray(r.switch_states)[:, b.switch_index_of(name)].astype(bool)
        vd = np.asarray(r.v(an)) - np.asarray(r.v(ca))
        assert on.any() and vd[on].min() > -band              # each diode conducts, never in reverse
        assert vd[~on].max() < 1e-9                             # and blocks only reverse voltage
    # the class is a build-time property: 'lcp' reports the same. Re-pinned at the merge of the
    # increment-form port model (was: right to 9 ms, then DiodeModeInconsistentError naming D2 at
    # 10.008 ms): the full 'lcp' run now lands on pwl, 31.876241228 V (more numbers:
    # test_mode_lcp.py::test_lcp_bridge_on_a_floating_source_is_not_decided_by_rounding)
    # the release default mode_selection='auto' takes 'lcp' here
    r_lcp = _run(_bridge_behind_ideal_transformer(), "dsed")
    assert r_lcp.diagnostics["mode_selection_auto"]["chosen"] == "lcp"
    assert r_lcp.diagnostics["mode_selection"]["passivity"] == cls
    assert _vpn(r_lcp)[-1] == pytest.approx(_vpn(ref)[-1], abs=1e-7)


def test_the_guard_off_refuses_the_settle_s_wrong_mode_by_name():
    # End to end through the guard's refusal path (review s16): where the settle's mode breaks a
    # law on its own trajectory and the complementarity selection decides otherwise (this bridge:
    # first at the D1/D4 tie, 5.981 ms; D4 at 21.79 ms is a real error), the guard off must refuse
    # by name rather than continue the settle's mode.
    import pulsim._dsed_dispatch as DD
    saved = DD.MODE_GUARD
    DD.MODE_GUARD = False
    try:
        with pytest.raises(p.UnsupportedError, match="mode guard off") as e:
            # legacy subject: the guard is the settle's ('auto' takes 'lcp' here)
            _run(_bridge_behind_ideal_transformer(), "dsed", mode_selection="legacy")
    finally:
        DD.MODE_GUARD = saved
    assert (e.value.engine, e.value.feature, e.value.kind) == ("dsed", "consistent_mode", "Diode")
    assert e.value.device.split()[0] in ("D1", "D4")   # 'D1 (branch #3)'
    assert "5.98" in str(e.value)


def test_plain_rectifier_is_passive_reciprocal():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 10.0, 50.0)
    b.add_diode("D", "a", "o", 1e3, 1e-9)
    b.add_capacitor("C", "o", "gnd", 100e-6)
    b.add_resistor("R", "o", "gnd", 100.0)
    r = _run(b, "dsed")   # the class is a build-time property: 'auto' -> 'lcp' reports it
    assert r.diagnostics["mode_selection"]["passivity"] == {
        "class": "passive_reciprocal", "device": "", "kind": ""}


def test_rectifier_fed_by_coupled_inductors_is_passive_reciprocal():
    # The coupled-inductor matrix is classified (PSD here, k = 0.99) and the dsed extraction takes
    # it (add-exact-propagator-strategy, coupled inductors): the run is passive-reciprocal and
    # follows pwl at a 1 us step (0.0007 V of a 50 V output measured).
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 100.0, 50.0)
    b.add_transformer("T", "a", "gnd", "s", "r", 10e-3, 2.5e-3, 0.99)
    b.add_resistor("Rr", "r", "gnd", 1e6)
    b.add_diode("D1", "s", "o", 1e3, 1e-9)
    b.add_capacitor("C", "o", "r", 100e-6)
    b.add_resistor("R", "o", "r", 100.0)
    r = _run(b, "dsed")   # the class is a build-time property: 'auto' -> 'lcp' reports it
    assert r.diagnostics["mode_selection"]["passivity"]["class"] == "passive_reciprocal"
    ref = _run(b, "pwl", dt=1e-6)
    t = np.asarray(r.times)
    v = np.asarray(r.v("o")) - np.asarray(r.v("r"))
    v_ref = np.interp(t, np.asarray(ref.times), np.asarray(ref.v("o")) - np.asarray(ref.v("r")))
    assert np.abs(v - v_ref).max() < 1e-3 * np.abs(v_ref).max()


@pytest.mark.parametrize("dt", [2e-4, 1e-4, 5e-5])
def test_bridge_behind_an_ideal_transformer_keeps_its_events_on_long_steps(dt):
    # After the D1/D4 tie at 5.981 ms the settle keeps D1 ON at exactly zero current; it leaves
    # its band 5.9 us later. A step that STARTS at that zero skipped D1's predicate for the whole
    # step, so on >= 10 us steps D1 stayed ON in reverse to 30 ms (-3.2e-8 V) and a turn-on
    # appeared at 10.000 ms. Property: the event list of a 10 us grid (dt = 1e-5) at any dt.
    def events(**kw):
        b = _bridge_behind_ideal_transformer()
        r = _run(b, "dsed", t_end=0.03, **kw)
        return b, r, np.asarray(r.event_times), np.asarray(r.event_types)

    _, _, t_ref, k_ref = events(dt=1e-5)
    b, r, t, k = events(dt=dt)
    assert list(k) == list(k_ref)
    for te, tr in zip(t, t_ref):
        # a crossing is located to ~1e-12 of the step; a band exit after a tie (g = -B, g ~ c tau^2,
        # tau = sqrt(B/c)) reads B from the step's end scales, which move with the 50 Hz trajectory
        # by up to omega*h = 6.3 % at h = 200 us: tau within half of that, below 5 %
        tie = t_ref[t_ref <= tr - 1e-12]
        tau = tr - tie.max() if tie.size and tr - tie.max() < 1e-5 else 0.0
        assert abs(te - tr) <= max(1e-9, 0.05 * tau)
    band = 1e-12 * 100.0
    for name, an, ca in (("D1", "s", "p"), ("D2", "n", "s"), ("D3", "r", "p"), ("D4", "n", "r")):
        on = np.asarray(r.switch_states)[:, b.switch_index_of(name)].astype(bool)
        vd = np.asarray(r.v(an)) - np.asarray(r.v(ca))
        assert vd[on].min() > -band and vd[~on].max() < 1e-9
