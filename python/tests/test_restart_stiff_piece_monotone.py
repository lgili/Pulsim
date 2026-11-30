"""A located diode turn-off can excite a mode its piece does not resolve: on a DCM
buck the switch node, held only by the two off-conductances, relaxes with
tau = L*(g_off,S + g_off,D) = 0.094 ns. SDIRK's amplification is negative for
h/tau > 1 + sqrt(2), so the 2 ns piece after the turn-off overshot the
equilibrium and stored V(sw) = 26.48 V on a 24 V buck (pwl + split, dt 0.2 us;
26.54 V at dt/2, dt/4). Such a piece's stage 2 is now backward Euler (no
overshoot of any mode), counted in counters["restart_monotone_pieces"]."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

VIN, G_ON, G_OFF = 24.0, 200.0, 1e-6


def _buck(dt, form="conductance", g_off=G_OFF):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", VIN)
    if form == "conductance":
        b.add_switch("S", "vin", "sw", G_ON, g_off)
        b.add_diode("D", "gnd", "sw", G_ON, g_off)
    else:
        b.add_switch("S", "vin", "sw", form="branch", R_on=1 / G_ON, g_off=g_off)
        b.add_diode("D", "gnd", "sw", g_off=g_off, form="branch", R_on=1 / G_ON)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 200.0)
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(k, (t / 2e-5) % 1.0 < 0.49 - 1e-9)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=8e-4, dt=dt, engine="pwl", switch_fn=fn,
                          discontinuity_restart=True, enable_substep_state_correction=True)


@pytest.mark.parametrize("dt", [2e-7, 1e-7, 5e-8])
def test_the_switch_node_stays_inside_its_physical_range(dt):
    r = _buck(dt)
    v = np.asarray(r.v("sw"))
    # bound: an ON device adds at most |i_L|/g_on beyond the rails (V_f = 0); OFF, the
    # node is a conductance divider of the rails plus i_L/(2 g_off) relaxing to V(out)
    eps = np.max(np.abs(np.asarray(r.i("L")))) / G_ON
    assert v.max() <= VIN + eps, v.max()        # was 26.48 / 26.54 / 26.54 V
    assert v.min() >= -eps, v.min()
    assert r.counters["restart_monotone_pieces"] > 0   # measured 34 at each dt


def test_no_stiff_piece_no_retake():
    # branch form without off-conductances: no fast mode at the turn-off, nothing re-taken
    r = _buck(2e-7, form="branch", g_off=0.0)
    assert r.counters["restart_monotone_pieces"] == 0
    assert np.max(r.v("sw")) <= VIN + 1e-9
