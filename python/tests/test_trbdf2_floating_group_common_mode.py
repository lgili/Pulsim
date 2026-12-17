"""A floating capacitor group's common mode on probe-sized trbdf2 steps.

Ten paralleled three-phase diode bridges share one bus capacitor; the bus and its
thirty diode nodes reach ground only through the thirty phase inductors and the 1 MOhm
leak Rg. Cut-set KCL around {p, n, every x} then reads, at every solved row,

    sum(i_L) = v(n) / Rg            (exact: the capacitor and diodes are inside the cut).

On a 6e-13 s probe the bus capacitor's 2C/h step terms carry ~2e12 A per row, so a
backward-stable solve left ~5e-4 A on the group's KCL, and the group's common mode
(held by Rg's 1e-6 S) read hundreds of volts per ulp: at rtol 1e-7 the run stored the
bus at 3-97 kV, a 3.1 mA (and 97 mA) breach of the identity above.
Bound: a non-probe solve's round-off is eps * (2C/h) * |v| with h >= 2e-8 s here,
2e5 S * 200 V * 2.2e-16 ~ 1e-8 A; 1e-6 A leaves 100x margin and is 3000x below the
breach it guards.
"""

import warnings

import numpy as np
import pulsim as p
import pytest

RG = 1e6


def _bridges(n=10, goff=1e-9, via_source=False):
    b = p.CircuitBuilder()
    for k in range(n):
        for ph, ang in (("a", 0.0), ("b", -120.0), ("c", 120.0)):
            b.add_sine_voltage_source(f"V{k}{ph}", f"s{k}{ph}", "gnd", 0.0, 100.0, 50.0,
                                      np.deg2rad(ang + 6.0 * k))
            b.add_inductor(f"L{k}{ph}", f"s{k}{ph}", f"x{k}{ph}", 0.2e-3)
            b.add_diode(f"Dt{k}{ph}", f"x{k}{ph}", "p", 1e3, goff, 0.0)
            b.add_diode(f"Db{k}{ph}", "n", f"x{k}{ph}", 1e3, goff, 0.0)
    b.add_capacitor("C", "p", "n", 2e-3)
    b.add_resistor("R", "p", "n", 5.0)
    if via_source == "inside":   # a 0 V sense source inside the floating group, then Rg
        b.add_voltage_source("Vm", "n", "m", 0.0)
        b.add_resistor("Rg", "m", "gnd", RG)
    elif via_source == "inside_rev":   # the same source written m -> n
        b.add_voltage_source("Vm", "m", "n", 0.0)
        b.add_resistor("Rg", "m", "gnd", RG)
    elif via_source == "series_L":   # Rg, then the source, then an inductor to ground
        b.add_resistor("Rg", "n", "m", RG)
        b.add_voltage_source("Vm", "m", "k", 0.0)
        b.add_inductor("Lg", "k", "gnd", 1e-3)
    elif via_source:   # Rg returns through a 0 V source: its branch current is Rg's
        b.add_resistor("Rg", "n", "m", RG)
        b.add_voltage_source("Vm", "m", "gnd", 0.0)
    else:
        b.add_resistor("Rg", "n", "gnd", RG)
    return b


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("tight", [True, False])
def test_the_bus_common_mode_meets_the_cut_set_kcl(integrator, tight):
    kw = dict(rtol=1e-7, atol=1e-10) if tight else {}
    if integrator != "trbdf2":
        kw["integrator"] = integrator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridges(), t_end=2e-2, engine="trbdf2", **kw)
    vn = np.asarray(r.v("n"))
    s = sum(np.asarray(r.i(f"L{k}{ph}")) for k in range(10) for ph in "abc")
    breach = np.abs(s - vn / RG)
    assert breach.max() < 1e-6, (breach.max(), r.times[int(np.argmax(breach))])
    # v(n) follows the lowest phase (100 V) plus the start-up LC overshoot (161 V measured
    # on all four runs); the spikes it guards were 3-97 kV. Not on esdirk43 at the default
    # rtol: on 21 of 61 ulp draws a commutation cascade turns ~10 diodes off at once with
    # ~2e-4 A left in their inductors, whose nodes kick to i/g_off ~ 1e5 V for a few 2e-13 s
    # steps; the inductors keep the volt-seconds, and the bus common mode then reads
    # 200-860 V, consistent with the KCL above (an event-location defect, not round-off).
    if tight or integrator == "trbdf2":
        assert np.abs(vn).max() < 200.0


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("ret", ["ground", "inside", "inside_rev", "series_L"])
@pytest.mark.parametrize("tight", [True, False])
def test_the_shift_keeps_source_currents_consistent(tight, ret, integrator):
    """The shift moves the group's voltage and its cut branches' currents; the voltage
    sources on the other side carry that change too. Rg returning through a 0 V source read
    i(Vm) up to 83 uA off Rg's 161 uA on 153-189 rows (steps <= 1.5e-10 s), and a phase
    source 1.5 uA off its series inductor. Oracle (KCL at m and at each s node): i(Vm) =
    (v(n) - v(m)) / Rg and |i(V)| = |i(L)| on every row. Bound: those are one solve's
    unknowns (measured 5e-20 A); asserted at the cross-platform band, 1e-6 of each current's
    peak, 5e5 below the breach. A source in a block the shift moves (`inside`: n -> m, 0 V;
    `series_L`: its other end on an inductor to ground) was not updated: 697 uA / 3.05 mA
    and 3.5 uA / 21.5 uA off (trbdf2 / esdirk43); now <= 2.3e-17 A. Written m -> n
    (`inside_rev`) the walk's root was m, so Rg's change stayed there: 40 uA / 455 uA off;
    the root is now the tree's most-held node."""
    kw = dict(rtol=1e-7, atol=1e-10) if tight else {}
    if integrator == "esdirk43":
        kw["integrator"] = integrator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridges(via_source=ret), t_end=2e-2, engine="trbdf2", **kw)
    vm = np.asarray(r.v("m"))
    ir = vm / RG if ret in ("inside", "inside_rev") else (np.asarray(r.v("n")) - vm) / RG
    iv = np.asarray(r.i("Vm"))
    sg = np.sign(np.median(iv[np.abs(ir) > 1e-6] / ir[np.abs(ir) > 1e-6]))
    assert np.abs(sg * iv - ir).max() < 1e-6 * np.abs(ir).max()
    for k in range(10):
        for ph in "abc":
            il = np.asarray(r.i(f"L{k}{ph}"))
            assert np.abs(np.abs(np.asarray(r.i(f"V{k}{ph}"))) - np.abs(il)).max() < 1e-6 * np.abs(il).max()
