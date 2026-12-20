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
    """The loss port deposits a record's whole dW in its cause's junction; the summary
    flags exactly the ported devices whose port booked impulsive energy."""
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
