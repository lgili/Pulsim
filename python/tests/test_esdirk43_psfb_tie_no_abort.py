"""esdirk43: a stage-only diode crossing at a gate edge does not walk the step to a singular factor.

Phase-shift full bridge, linear primary, its secondary tied to ground by 1 MOhm. Right after a
gate edge a rectifier diode's signal decays in femtoseconds; ESDIRK43's c = 1/2 stage (a trapezoid
of h/2) reads it past zero while both step ends and the re-step to the stage's instant do not.
That re-step used to retake the step at half length, which read the same at every half: h fell
to 1.5e-14 s and the run stopped with "refactorize failed (numerically singular)" on 9 of 21 ulp
draws of the resistors and capacitors, at default rtol and at 1e-6 (the build before that re-step:
0 of 21). The ruled-out crossing is now dropped from the step's retake. The draws below are ones
that aborted. Oracle: engine='dsed' (output average over 0.2 ms).
"""

import hashlib
import warnings

import pytest

import pulsim as p


def _psfb(seed):
    def ulp(meth, name, v):   # the ulp draw: v * (1 + k * 2.2e-16), k in -8..8
        h = hashlib.sha256(f"{seed}|{meth}|{name}|{v!r}".encode()).digest()
        return v * (1.0 + (h[0] % 17 - 8) * 2.2e-16) if seed else v

    b = p.CircuitBuilder()
    b.add_voltage_source("Vbus", "vbus", "gnd", 100.0)
    for name, frm, to in [("HS_A", "vbus", "mid_a"), ("LS_A", "mid_a", "gnd"),
                          ("HS_B", "vbus", "mid_b"), ("LS_B", "mid_b", "gnd")]:
        b.add_switch(name, frm, to, g_on=1e3, g_off=1e-9)
    for name, a, c in [("D_HS_A", "mid_a", "vbus"), ("D_LS_A", "gnd", "mid_a"),
                       ("D_HS_B", "mid_b", "vbus"), ("D_LS_B", "gnd", "mid_b")]:
        b.add_diode(name, a, c, 1e3, 1e-9)
    b.add_inductor("L_leak", "mid_a", "pri_pos", 37.7e-6)
    b.add_transformer("T1", p_from="pri_pos", p_to="mid_b", s_from="sec_pos", s_to="sec_neg",
                      L_p=40e-6, L_s=10e-6, k=0.99)
    for name, a, c in [("D1", "sec_pos", "rect_pos"), ("D2", "sec_neg", "rect_pos"),
                       ("D3", "rect_neg", "sec_pos"), ("D4", "rect_neg", "sec_neg")]:
        b.add_diode(name, a, c, 1e3, 1e-9)
    b.add_inductor("L_out", "rect_pos", "vout", 100e-6)
    b.add_capacitor("C_out", "vout", "rect_neg", ulp("add_capacitor", "C_out", 47e-6))
    b.add_resistor("R_L", "vout", "rect_neg", ulp("add_resistor", "R_L", 10.0))
    b.add_resistor("R_tie", "rect_neg", "gnd", ulp("add_resistor", "R_tie", 1e6))
    sw = p.make_phase_shift_full_bridge_fn(
        switching_frequency=100e3, phase_shift=1.0, leg_a_hs_idx=0, leg_a_ls_idx=1,
        leg_b_hs_idx=2, leg_b_ls_idx=3, num_switches=b.graph.num_switches, dead_time=100e-9)
    return b, sw


def _avg(seed, **kw):
    b, sw = _psfb(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=0.2e-3, switch_fn=sw, **kw)
    return r.avg("v(vout)-v(rect_neg)")


@pytest.fixture(scope="module")
def ref():
    return _avg(0, engine="dsed", dt=1e-9)


@pytest.mark.parametrize("rtol", [None, 1e-6])
@pytest.mark.parametrize("seed", [1, 6, 7])
def test_psfb_1meg_tie_runs_to_the_end(ref, seed, rtol):
    kw = {"rtol": rtol} if rtol else {}
    v = _avg(seed, engine="trbdf2", integrator="esdirk43", **kw)   # raised SimulationAborted
    # 1e-5 V: ~17x the measured gap (5.2e-7 .. 5.8e-7 V on these draws, as before the re-step)
    assert abs(v - ref) <= 1e-5
