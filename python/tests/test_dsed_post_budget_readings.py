"""engine='dsed' without dt: readings after the stored-row budget, and modes without a basis.

Past the run's row budget (pulsim._dsed_dispatch.OUTPUT_BUDGET, lowered here to keep the
test short; the mechanism is the same at 2e6) the rows are the engine's own steps, up to
microseconds long across a clamp ring. Their modes keep an eigenbasis over one step (the
event scan's ExactLTI::basis) but not over the run, and the closed-form reading took only
the run-wide basis: every such interval went to Gauss-Legendre pieces, past 256 pieces
gave up and warned once per reading ("oscillation too fast", six warnings for nine
readings on the RCD flyback) although the values were right. Now those intervals read in
closed form: no warning, values on the dt=1e-9 run's (measured within 5e-9; bound 1e-3,
a lost interval of the clamp's loss reads tens of percent).

Within ~1e-4 of critical damping a mode has no eigenbasis at all: its intervals are read
by Gauss-Legendre pieces split at the mode's time constants. One panel per piece read a
free RLC's dissipated energy -6.08e-7 off C V^2 / 2 at every row length; four panels per
piece read it below 1e-9 (bound 1e-8; the panel error scales as its width^6).
"""
import math
import warnings

import numpy as np
import pulsim as p
import pytest


def _rcd():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T", "vin", "sw", "sg", "sp", L_p=100e-6, L_s=100e-6, k=0.999)
    b.add_switch("Q", "sw", "gnd", 1e3, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 10e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "vin", 10e-9)
    b.add_resistor("Rc", "cl", "vin", 2e3)
    b.add_diode("D2", "sp", "vo", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vo", "sg", 47e-6)
    b.add_resistor("RL", "vo", "sg", 10.0)
    b.add_resistor("Rt", "sg", "gnd", 1e6)
    return b


class _Gate:
    def __init__(self, b, T=1e-5, duty=0.4):
        self.n, self.i, self.T, self.duty = b.graph.num_switches, b.switch_index_of("Q"), T, duty

    def __call__(self, t):
        m = p.SwitchStateMask(self.n)
        m.set(self.i, bool(((t / self.T) % 1.0 + 1e-12) % 1.0 < self.duty))
        return m

    def next_edge_after(self, t):
        k = np.floor(t / self.T) - 1
        while True:
            for e in (k * self.T, (k + self.duty) * self.T):
                if e > t * (1 + 1e-15) + 1e-18:
                    return float(e)
            k += 1


def _run(budget=None, **kw):
    b = _rcd()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if budget is None:
            return p.simulate(b, t_end=2e-4, switch_fn=_Gate(b), engine="dsed", **kw)
        mp = pytest.MonkeyPatch()
        mp.setattr(p._dsed_dispatch, "OUTPUT_BUDGET", budget)
        try:
            return p.simulate(b, t_end=2e-4, switch_fn=_Gate(b), engine="dsed", **kw)
        finally:
            mp.undo()


def test_readings_after_the_row_budget_are_exact_and_quiet():
    try:
        r = _run(budget=200_000)
        ref = _run(dt=1e-9)
    except p.UnsupportedError as e:
        pytest.skip(f"refused under this rounding: {str(e)[:80]}")
    bt = r.diagnostics["output_grid"]["output_budget_t"]
    a, c = 1.7e-4, 2e-4
    assert bt is not None and bt < a, bt   # the window lies after the budget ran out
    reads = [("avg", "p(Dc)"), ("avg", "i(Dc)"), ("rms", "i(Dc)"), ("rms", "v(sw)"),
             ("avg", "p(Q)")]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        got = [getattr(r, f)(q, a, c) for f, q in reads]
    fast = [str(w.message)[:90] for w in wl if "too fast" in str(w.message)]
    assert not fast, fast
    for (f, q), g in zip(reads, got):
        want = getattr(ref, f)(q, a, c)
        assert abs(g - want) <= 1e-3 * abs(want), (f, q, g, want)


@pytest.mark.parametrize("zeta_m1", [-3e-6, 2e-7])
def test_near_critical_mode_reads_its_energy(zeta_m1):
    f0, L = 1e6, 1e-6
    w = 2 * math.pi * f0
    C = 1.0 / (w * w * L)
    R = 2 * (1 + zeta_m1) * math.sqrt(L / C)
    b = p.CircuitBuilder()
    b.add_capacitor("C", "n", "gnd", C)
    b.add_inductor("L", "n", "m", L)
    b.add_resistor("R", "m", "gnd", R)
    names = b.state_var_names()
    x0 = np.zeros(len(names))
    x0[names.index("V(n)")] = 10.0
    h = 1e3 / w   # 1000 radians per row: the whole decay inside the first row
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 4 * h, engine="dsed", initial_state=x0, dt=h)
    e = float(r.avg("p(R)")) * 4 * h / (0.5 * C * 100.0) - 1.0
    assert abs(e) <= 1e-8, e
