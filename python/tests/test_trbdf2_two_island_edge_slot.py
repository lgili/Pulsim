"""trbdf2: two floating islands, the gate edge whose probe is committed as a step.

Two interleaved flybacks, each secondary on its own 1 MOhm tie. At a gate edge that changes the
mode the femtosecond probe may be committed as a backward-Euler step; in a floating island that
probe sits at the solve's round-off common mode (the second island at 1.2e7 V on a 1.2e-14 s
probe), so its 94 uF output's slot read 11.8 A for 2.12 A and the next 36 ns step moved vout2
1.3e-3 V against dsed (430 us edge; 14 of 61 ulp draws above 1e-5 V, up to 2.7e-3 V).
Known limitation: the island-slot rule of the slots-from-probe path (a slot re-read from a
longer probe), extended to that path, brought it to 3.0e-6 V but fired on an LLC's resonant
capacitor (+25 % steps on 3 of 21 draws) and sent a flyback with 10 pF across its secondary to
max_steps; it was taken out. Oracle: engine='dsed'.
"""

import warnings

import numpy as np
import pytest

import pulsim as p

T = 1e-5


def _fly2():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    for j in (1, 2):
        b.add_transformer(f"T{j}", "vin", f"sw{j}", f"sg{j}", f"sp{j}", L_p=200e-6, L_s=200e-6, k=0.95)
        b.add_mosfet(f"Q{j}", f"sw{j}", "gnd")
        b.add_diode(f"D{j}", f"sp{j}", f"vo{j}", 1e3, 1e-9, V_th=0.7)
        b.add_capacitor(f"C{j}", f"vo{j}", f"sg{j}", 47e-6 * j)
        b.add_resistor(f"RL{j}", f"vo{j}", f"sg{j}", 10.0)
        b.add_resistor(f"Rt{j}", f"sg{j}", "gnd", 1e6)
    n, k1, k2 = b.graph.num_switches, b.switch_index_of("Q1"), b.switch_index_of("Q2")

    class Fn:   # Q1 on for phase [0, 0.4), Q2 for [0.5, 0.9), with its edges announced
        def __call__(self, t):
            ph = (t / T) % 1.0 + 1e-9
            ph = ph - 1.0 if ph >= 1.0 else ph
            m = p.SwitchStateMask(n)
            m.set(k1, bool(ph < 0.4))
            m.set(k2, bool(0.5 <= ph < 0.9))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for bp in (0.0, 0.4, 0.5, 0.9):
                    e = k * T + bp * T
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1

    return b, Fn()


# strict=False: whether the stale slot lands above 1e-5 V on a given draw is decided at round-off
@pytest.mark.xfail(strict=False, reason="committed edge probe keeps its island slot: vout2 steps "
                   "up to 2.7e-3 V off dsed (14 of 61 ulp draws above 1e-5 V)")
def test_two_island_outputs_follow_dsed_step_by_step():
    # trbdf2 only: esdirk43 passed this before the fix
    b, fn = _fly2()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(b, t_end=2e-3, engine="dsed", dt=5e-9, switch_fn=fn)
        r = p.simulate(b, t_end=2e-3, engine="trbdf2", switch_fn=fn)
    te, t = np.asarray(ex.times), np.asarray(r.times)
    steps = (np.diff(t) > 1e-9) & (t[1:] > 1e-4)
    for vo, sg in (("vo1", "sg1"), ("vo2", "sg2")):
        d = (np.asarray(r.v(vo)) - np.asarray(r.v(sg))
             - np.interp(t, te, np.asarray(ex.v(vo)) - np.asarray(ex.v(sg))))
        # 1e-5 V: 3x the worst draw; the stale slot moved vout2 1.3e-3 .. 2.7e-3 V in one step
        assert np.abs(np.diff(d))[steps].max() <= 1e-5
