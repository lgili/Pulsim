"""dsed's per-device split of a collapsed current cut across off conductances (wave 48).

A flyback (24 V, k = 0.95, 50 kHz, D = 0.4) whose rectifier carries current at each switch
turn-off: the leakage collapses with the rectifier ON (all of it in the switch) until the
rectifier's current reverses, then both devices are off and share the rest by their g_off.
Reference: an independent exact PWL integration of the same three states (expm on each
mode, the reversal bisected on the exponentials, GL5 quadrature; energy balance closed to
<= 2.3e-7 of the source energy over 1 ms).

With g_off <= 3e-8 S the reversal falls under the mode decision's companion step (2 ps):
the settle picked the rectifier-OFF mode at the event and the whole collapse was projected
and split in that mode, so the rectifier read 12.33 W against 1.246 W (+890 %) at
g_off = 1e-9 on both devices; before the split it read 0.0617 W (-95 %). dsed now cuts the
collapse at the reversal in that case too: every cell of an 8 x 8 grid (1e-12..1e-3 S)
reads within 1.6e-4 of the reference."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pulsim as p
import pytest

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _flyback(gsw, gd):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "0", 24.0)
    b.add_switch("SW", "d", "0", 200.0, gsw)
    b.add_transformer("T1", "vin", "d", "s", "0", 100e-6, 100e-6, 0.95)
    b.add_diode("D1", "s", "out", 200.0, gd)
    b.add_capacitor("Cout", "out", "0", 47e-6, 0.0)
    b.add_resistor("Rload", "out", "0", 10.0)
    return b, p.make_pwm_switch_fn(50e3, 0.4, 0, b.graph.num_switches, 0.0)


def _summary(b, sfn, t_end=1e-3):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, switch_fn=sfn, engine="dsed")
        return r, {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sfn)}


# (g_off switch, g_off diode): reference SW, D1 [W] over 1 ms
_REF = {
    (1e-9, 1e-9): (30.255486, 1.246091),
    (3e-8, 3e-8): (30.255503, 1.246097),
    (1e-10, 1e-9): (29.286418, 2.215159),
    (3e-8, 1e-6): (29.140249, 2.361705),
    (1e-6, 1e-7): (31.225285, 0.277045),
    (1e-6, 1e-6): (30.256356, 1.246302),
}


@pytest.mark.parametrize("g", list(_REF))
def test_split_matches_the_exact_reference_across_off_conductances(g):
    """Bound 1e-3 (the target); measured <= 1.6e-4 on every cell. The refused split read
    D1 +8.9 (g = 1e-9 / 1e-9), +0.91 (1e-10 / 1e-9), +0.14 (3e-8 / 1e-6)."""
    b, sfn = _flyback(*g)
    _, s = _summary(b, sfn)
    for name, ref in zip(("SW", "D1"), _REF[g]):
        tot = s[name]["P_avg"] + s[name].get("P_impulse_avg", 0.0)
        assert abs(tot / ref - 1) < 1e-3, (g, name, tot, ref)


def test_no_negative_impulse_share_and_no_empty_count():
    """A device that dissipates less during a collapse than its collapsed (sampled) state
    gets that difference in its conduction, not a negative impulse: the rectifier read
    P_avg 1.556 W plus an impulse share of -0.112 W on the flyback reference."""
    sys.path[:0] = [str(_BENCH / "tools")]
    import v1_reader
    for rel in ("flyback_converter.yaml", "synchronous_flyback.yaml"):
        case = v1_reader.load(_BENCH / "circuits/switching/isolated" / rel)
        b, sfn, _ = case.build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, case.t_end, t_start=case.t_start, switch_fn=sfn, engine="dsed")
            s = p.device_loss_summary(b, r, switch_fn=sfn)
        for e in s:
            if "E_impulse_total" not in e:
                continue
            assert e["E_impulse_total"] >= 0, (rel, e["name"], e["E_impulse_total"])
            assert (e["n_impulses"] > 0) == (e["E_impulse_total"] > 0), (rel, e["name"])


def test_impulse_in_junction_only_where_the_port_deposited_it():
    """The summary flags exactly the ported devices whose port booked impulsive energy."""
    b, sfn = _flyback(1e-6, 1e-6)
    for d in ("SW", "D1"):
        b.set_device_losses(d, Tj=25.0)
    r, s = _summary(b, sfn, 9e-5)
    for d in ("SW", "D1"):
        assert bool(s[d].get("impulse_in_junction")) == (r.device_energy(d)["E_impulse"] > 0), d
    assert s["SW"].get("impulse_in_junction")


def test_n_events_counts_event_times_and_breaks():
    """res.event_times lists the decisions that changed the mode; a diode predicate whose
    decision kept it is a sample break (diagnostics['event_breaks']); n_events counts both."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "p", "0", 400.0)
    for ph in "abc":
        b.add_switch(f"S{ph}h", "p", ph, 1e3, 1e-9)
        b.add_switch(f"S{ph}l", ph, "0", 1e3, 1e-9)
        b.add_diode(f"D{ph}h", ph, "p", 1e3, 1e-9)
        b.add_diode(f"D{ph}l", "0", ph, 1e3, 1e-9)
        b.add_resistor(f"R{ph}", ph, f"{ph}1", 5.0)
        b.add_inductor(f"L{ph}", f"{ph}1", "n", 5e-3)
    legs = p.ThreePhaseLegIndices(0, 1, 4, 5, 8, 9)
    sfn = p.make_three_phase_spwm_fn(10e3, 50.0, 0.8, legs, b.graph.num_switches, 1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 4e-3, switch_fn=sfn, engine="dsed")
    breaks = np.asarray(r.diagnostics.get("event_breaks", []))
    assert r.n_events == len(r.event_times) + len(breaks)


def test_split_on_the_lcp_mode_selection():
    """mode_selection='lcp' decides the event's mode by the LCP: the same cut applies there
    (the refused split read D1 +8.9 on this cell; measured 4.2e-7)."""
    b, sfn = _flyback(1e-9, 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, switch_fn=sfn, engine="dsed", mode_selection="lcp")
        s = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sfn)}
    for name, ref in zip(("SW", "D1"), _REF[(1e-9, 1e-9)]):
        tot = s[name]["P_avg"] + s[name].get("P_impulse_avg", 0.0)
        assert abs(tot / ref - 1) < 1e-3, (name, tot, ref)


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "0", 24.0)
    b.add_switch("S", "vin", "sw", 200.0, 1e-6)
    b.add_diode("D", "0", "sw", 200.0, 1e-6)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "0", 47e-6, 0.0)
    b.add_resistor("R", "out", "0", 5.0)
    return b, p.make_pwm_switch_fn(50e3, 0.4, 0, b.graph.num_switches, 0.0)


@pytest.mark.parametrize("which", ["flyback", "buck"])
def test_loss_port_books_each_share_as_the_summary(which):
    """The in-kernel loss port books a split collapse per device, as device_loss_summary
    does: each device's port energy (conduction + impulse) equals its summary within 1e-4
    (measured 3e-10). Booked whole to the switch, the flyback's rectifier port read 1.6 %
    above its summary (the port code of acfe1a97). The buck has no split (as before)."""
    b, sfn = _flyback(1e-6, 1e-6) if which == "flyback" else _buck()
    devs = ("SW", "D1") if which == "flyback" else ("S", "D")
    for d in devs:
        b.set_device_losses(d, Tj=25.0)
    r, s = _summary(b, sfn, 9e-5 if which == "flyback" else 2e-4)
    assert any(rec.energies for rec in r.reinit_records) == (which == "flyback")
    for d in devs:
        e = r.device_energy(d)
        port = e["E_cond_electrical"] + e["E_impulse"]
        summ = s[d]["E_total"] + s[d].get("E_impulse_total", 0.0)
        assert abs(port / summ - 1) < 1e-4, (d, port, summ)


def _flyback2(gsw, gd1, gd2):
    """A flyback with two secondaries (24 V, all three windings 100 uH coupled k = 0.95)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "0", 24.0)
    b.add_switch("SW", "d", "0", 200.0, gsw)
    b.add_inductor("Lp", "vin", "d", 100e-6)
    b.add_inductor("Ls1", "s1", "0", 100e-6)
    b.add_inductor("Ls2", "s2", "0", 100e-6)
    for a, c in (("Lp", "Ls1"), ("Lp", "Ls2"), ("Ls1", "Ls2")):
        b.add_inductor_coupling(a, c, 0.95)
    b.add_diode("D1", "s1", "out", 200.0, gd1)
    b.add_diode("D2", "s2", "out2", 200.0, gd2)
    b.add_capacitor("Cout", "out", "0", 47e-6, 0.0)
    b.add_resistor("Rload", "out", "0", 10.0)
    b.add_capacitor("C2", "out2", "0", 47e-6, 0.0)
    b.add_resistor("R2", "out2", "0", 20.0)
    return b, p.make_pwm_switch_fn(50e3, 0.4, 0, b.graph.num_switches, 0.0)


def test_two_secondary_flyback_small_goff_cuts_at_each_reversal():
    """At g_off = 1e-9 S both rectifiers open inside the switch's collapse (D2 26.6 fs, D1
    35.4 fs in): dsed cuts at each reversal in turn and splits the rest in the all-off mode.
    Exact PWL integration of the five states (oracle_fly3.py): SW 45.518679, D1 0.610376,
    D2 0.825922 W. A one-reversal cut read D1 8.34 / D2 5.88 W; booked whole (before the
    split) 0.042514 / 0.028246 W. Bound 1e-4 (read 2.4e-7 / 1e-6 / 1e-6)."""
    b, sfn = _flyback2(1e-9, 1e-9, 1e-9)
    r, s = _summary(b, sfn)
    assert all(rec.energies for rec in r.reinit_records)
    for name, ref in (("SW", 45.518679), ("D1", 0.610376), ("D2", 0.825922)):
        tot = s[name]["P_avg"] + s[name].get("P_impulse_avg", 0.0)
        assert abs(tot / ref - 1) < 1e-4, (name, tot, ref)


def test_two_secondary_flyback_split_matches_the_exact_reference():
    """g_off 1e-6 / 1e-6 / 4e-6: D2 opens 26.6 ps, D1 38.1 ps into the switch's collapse;
    each reversal is cut, the laws read on the trajectory (with the cut's slow drift taken
    out, D1 read forward-biased at the first sample of the all-off mode and the event fell
    back to the whole booking, D2 1.804 W). Exact PWL integration of the five states
    (oracle_fly3.py): SW 45.093171, D1 0.325219, D2 1.538804 W; measured 1.2e-5 / 8.4e-4 /
    4.2e-4. Bound 2e-3; booked whole (before the split) D1 read +5.5 %, D2 +1.8 %."""
    b, sfn = _flyback2(1e-6, 1e-6, 4e-6)
    r, s = _summary(b, sfn)
    assert all(rec.energies for rec in r.reinit_records)
    for name, ref in (("SW", 45.093171), ("D1", 0.325219), ("D2", 1.538804)):
        tot = s[name]["P_avg"] + s[name].get("P_impulse_avg", 0.0)
        assert abs(tot / ref - 1) < 2e-3, (name, tot, ref)


@pytest.mark.xfail(strict=False, reason="open: the bias diode's share of the switch-off record")
def test_three_winding_flyback_bias_diode_share():
    """A bias winding (25 uH, its diode g_off 3e-6 S) opens 0.27 ps into the switch's
    collapse from about 88 us on; per period about 5e-8 J goes from the switch to the bias
    diode, which reads 4.337388 W against 4.332343 W (+1.2e-3) over 0.4 ms, with no warning.
    Not the slow drift over the cut span (adding it moved nothing) nor the output rows
    (+1.1e-8 / +6.3e-9 J, same sign). Exact PWL integration of the five states
    (oracle_fly3e.py, FLY3W): SW 41.292122, D1 0.583518, Db 4.332343 W."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "0", 24.0)
    b.add_switch("SW", "d", "0", 200.0, 1e-6)
    b.add_inductor("Lp", "vin", "d", 100e-6)
    b.add_inductor("Ls", "s", "0", 100e-6)
    b.add_inductor("Lb", "bb", "0", 25e-6)
    for a, c in (("Lp", "Ls"), ("Lp", "Lb"), ("Ls", "Lb")):
        b.add_inductor_coupling(a, c, 0.95)
    b.add_diode("D1", "s", "out", 200.0, 1e-6)
    b.add_diode("Db", "bb", "vb", 200.0, 3e-6)
    b.add_capacitor("Co", "out", "0", 47e-6, 0.0)
    b.add_resistor("Rload", "out", "0", 10.0)
    b.add_capacitor("Cb", "vb", "0", 10e-6, 0.0)
    b.add_resistor("Rb", "vb", "0", 200.0)
    sfn = p.make_pwm_switch_fn(50e3, 0.4, 0, b.graph.num_switches, 0.0)
    _, s = _summary(b, sfn, 4e-4)
    for name, ref in (("SW", 41.292122), ("D1", 0.583518), ("Db", 4.332343)):
        tot = s[name]["P_avg"] + s[name].get("P_impulse_avg", 0.0)
        assert abs(tot / ref - 1) < 2e-4, (name, tot, ref)
