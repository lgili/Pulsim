"""pwl's branch-form right limit keeps a coupled partner winding's flux (13.32).

200 V - 20 kOhm -> L1 1 mH (10 mA) -> n; S (branch form) from n to ground opens at 50.5 us;
L2 3 mH from n through R3 1 kOhm to ground; L3 3 mH || R4 1 kOhm, coupled to L2 (k = 0.5).
At the instant L1 and L2 share their flux (3.0769 mA each). L3 receives no impulse (its loop
with R4 is finite), so its flux L3*i3 + M*i2 is continuous: Δi3 = -(M/L3)*Δi2 = -1.5385 mA.
The right limit held L3 at its pre-instant 0 A before the fix.
"""
import warnings

import numpy as np
import pytest

import pulsim as p

TE = 5.05e-5


def _build():
    b = p.CircuitBuilder()
    b.add_voltage_source("V2", "v2", "gnd", 200.0)
    b.add_resistor("R2", "v2", "a", 2e4)
    b.add_inductor("L1", "a", "n", 1e-3, i0=1e-2)
    b.add_switch("S", "n", "gnd", form="branch", g_off=0.0)
    b.add_inductor("L2", "n", "m2", 3e-3, i0=0.0)
    b.add_resistor("R3", "m2", "gnd", 1e3)
    b.add_inductor("L3", "s", "gnd", 3e-3, i0=0.0)
    b.add_resistor("R4", "s", "gnd", 1e3)
    b.add_inductor_coupling("L2", "L3", 0.5)
    return b


def test_branch_right_limit_keeps_the_partner_winding_flux():
    b = _build()
    fn = p.make_edge_list_fn([(0.0, 0, True), (TE, 0, False)], b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, engine="pwl", dt=1e-7, switch_fn=fn, discontinuity_restart=True)
    ix = {n: k for k, n in enumerate(b.state_var_names())}
    t = np.asarray(r.times)
    rs = [np.asarray(r.right_limit_states)[q] for q, k in enumerate(np.asarray(r.right_limit_index))
          if abs(t[k] - TE) < 1e-9][-1]
    i2 = rs[ix["I(L2)"]]
    assert i2 == pytest.approx(2e-4 / 0.065, rel=1e-6)        # L1·10 mA shared by L1 + L2: 3.0769 mA
    assert rs[ix["I(L3)"]] == pytest.approx(-0.5 * i2, rel=1e-6)   # 7.6e-20 before the fix
    # V(n) at t_e+ from the slow equations with these currents: 97.041 V. The row is the
    # backward-Euler state at eps = 1e-3*gamma*dt = 2.9e-11 s, which drifts by eps/tau,
    # tau = (L1 + L2 - M^2/L3)/(R2 + R3) ~ 1.9e-7 s: 1.5e-4 relative, hence rel 5e-4
    assert rs[ix["V(n)"]] == pytest.approx(97.041, rel=5e-4)   # 96.788 before the fix
