"""A voltage source across an uncharged capacitor at the start reads the same on trbdf2.

Before: no ideal element closes the V-C loop, so trbdf2 recorded nothing and its start
probe committed the charging jump as a 1e-16 s trapezoidal row reading -2*C*dv/h
(-4.8e12 A on a buck's Cin). res.integral's trapezoid spread that row over both
neighbouring steps: i(Vin) -2.8996e-3 C on the buck (pwl / dsed -2.5957e-4), i(Vdc)
-4.0039e-2 C on the half bridge (pwl / dsed -3.9314e-5). Now the start is the
charge-shared row 0, recorded as the exact engine records it (a capacitor_loop at t = 0
listing the source with charge 0: a source's current integral reads the regular part on
every engine). Each engine's circuit is built once; the bands are relative.
"""

import warnings

import numpy as np
import pytest

import pulsim as p


def _buck(ic):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 24.0)
    b.add_capacitor("Cin", "in", "gnd", 10e-6, ic)
    b.add_ideal_switch("Q", "in", "sw", 0.0, 1e-9)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=1e-9)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("Co", "out", "gnd", 22e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 5.0)
    return b, ["Q"]


def _half_bridge(ic):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "p", "n", 400.0)
    b.add_resistor("Rg", "n", "gnd", 1e6)
    b.add_capacitor("C1", "p", "m", 100e-6, ic)
    b.add_capacitor("C2", "m", "n", 100e-6, ic)
    b.add_ideal_switch("S1", "p", "sw", 0.0, 1e-9)
    b.add_ideal_switch("S2", "sw", "n", 0.0, 1e-9)
    b.add_inductor("L", "sw", "o", 1e-3)
    b.add_resistor("R", "o", "m", 10.0)
    return b, ["S1", "S2"]


# (builder, source, its + node, the capacitor IC that matches the source)
CASES = {"buck": (_buck, "Vin", "in", 24.0), "half_bridge": (_half_bridge, "Vdc", "p", 200.0)}


def _run(mk, ic, engine):
    b, sws = mk(ic)
    n = b.graph.num_switches
    ks = [b.switch_index_of(s) for s in sws]

    def fn(t):
        m = p.SwitchStateMask(n)
        ph = (t * 50e3) % 1.0
        m.set(ks[0], ph < 0.45)
        if len(ks) > 1:
            m.set(ks[1], 0.5 <= ph < 0.95)
        return m

    kw = dict(dt=5e-8) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # dsed's sampled switch_fn note
        return b, p.simulate(b, t_end=1e-4, switch_fn=fn, engine=engine, **kw)


def _measures(r, src, node):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return (r.integral(f"i({src})"), r.integral(f"v({node})*i({src})"),
                r.avg(f"i({src})"))


@pytest.mark.parametrize("consistent", [False, True], ids=["ic0", "ic_at_source"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_source_current_and_power_agree_across_engines(case, consistent):
    mk, src, node, v_ok = CASES[case]
    ic = v_ok if consistent else 0.0
    got = {eng: _run(mk, ic, eng) for eng in ("trbdf2", "pwl", "dsed")}
    m = {eng: _measures(r, src, node) for eng, (_, r) in got.items()}
    # measured on the fix: trbdf2 vs pwl <= 1.9e-6, vs dsed <= 3.9e-6 (every case,
    # the same gaps as with the IC declared, i.e. the engines' own integration error);
    # before, trbdf2 read 11x (buck) and 1000x (half bridge) at IC 0. The half bridge at
    # IC 0 only: its midpoint is held by 1 MOhm, and on 8 of 300 round-off draws of R and
    # C trbdf2's start probe at the step floor (1e-14 s) is accepted with v(m) tens of
    # volts off and committed as a row: up to 1.69e-4 off pwl (IC 200: 1.48e-5 max over
    # the same 300 draws, as on 3.1.0). Band: 3x that worst draw.
    rel = 5e-4 if (case, consistent) == ("half_bridge", False) else 2e-5
    for ref in ("pwl", "dsed"):
        for a, c in zip(m["trbdf2"], m[ref]):
            assert a == pytest.approx(c, rel=rel), (ref, m)
    _, r = got["trbdf2"]
    # no row carries the charging impulse: the real currents are a few amperes
    assert float(np.max(np.abs(np.asarray(r[f"i({src})"])))) < 100.0
    loops = [q for q in r.reinit_records if q.kind == "capacitor_loop" and q.t == 0.0]
    if consistent:
        assert loops == []
    else:
        assert len(loops) == 1
        assert list(loops[0].devices) == [src] and list(loops[0].charges) == [0.0]
        assert loops[0].sample == 0
        dsed_loop = got["dsed"][1].reinit_records[0]
        assert loops[0].dW == pytest.approx(dsed_loop.dW, rel=1e-9)   # 1/2 C dv^2: 2.88e-3 / 4 J


def test_trbdf2_start_record_lists_only_the_source_across_the_capacitor():
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 10.0)
    b.add_capacitor("C", "a", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    b.add_voltage_source("V2", "x", "gnd", 5.0)   # shares only ground with C
    b.add_resistor("R2", "x", "gnd", 1e3)
    r = p.simulate(b, t_end=5e-6, engine="trbdf2")
    (rec,) = r.reinit_records
    assert list(rec.devices) == ["V1"] and list(rec.states) == ["C"]
    assert r.integral("i(V1)") == pytest.approx(-5.0e-8, rel=1e-6)   # 10 V / 1 kOhm * 5 us


def test_trbdf2_start_record_needs_no_device_entry_in_the_loss_summary():
    b, r = _run(_buck, 0.0, "trbdf2")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s = p.device_loss_summary(b, r)
    assert {e["name"]: e.get("E_impulse_total") for e in s}["Q"] == 0.0


def test_trbdf2_start_record_refused_under_on_impulse_error():
    b, _ = _buck(0.0)
    with pytest.raises(p.UnsupportedError, match="on_impulse='error'"):
        # as pwl / dsed refuse it ("'Q' / 'Vin' makes Cin dependent")
        p.simulate(b, t_end=1e-6, engine="trbdf2", on_impulse="error", undriven="open")
