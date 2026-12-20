"""esdirk43: a diode crossing seen only at the c = 1/2 stage of a fast decay is no crossing.

Light-load bridge (10 V, 50 Hz, V_th = 0.7, 1 uF || 100 kOhm, the source floating on 1 MOhm). At
each recharge the pair's turn-on charges C through 2 mOhm (tau 2 ns). ESDIRK43's c = 1/2 stage is
a trapezoid of h/2, R(z) = (1 + z/4)/(1 - z/4) < 0 for h > 8 tau: a 14 ns step read the pair's
current below zero at that stage while both step ends carried +0.9 mA. Located there, the pair
turned off 26 ns into its recharge, v_C stopped at 9.66 V instead of 10 V and the next recharges
were missed: the 40-60 ms average read 8.901 V against dsed's 9.137 V (-2.6 %). Such a crossing is
now re-stepped to the stage's instant and the step retaken at half length when the re-step does
not cross. Oracle: engine='dsed'. Measured: esdirk43 within 1.7e-7 V, trbdf2 within 1.3e-5 V.
"""

import warnings


import pulsim as p


def _bridge():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "c", 0.0, 10.0, 50.0)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    b.add_diode("D1", "a", "p", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D2", "c", "p", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D3", "n", "a", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D4", "n", "c", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C", "p", "n", 1e-6)
    b.add_resistor("RL", "p", "n", 1e5)
    return b


def _avg(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=60e-3, **kw)
    return r.avg("v(p)-v(n)", 40e-3, 60e-3)


def test_light_bridge_takes_every_recharge():
    ref = _avg(engine="dsed")
    # 1e-4 V: ~600x the esdirk43 gap; one missed recharge is 0.24 V (trbdf2 has no c = 1/2
    # stage of this kind and passed before the fix: not tested here)
    assert abs(_avg(engine="trbdf2", integrator="esdirk43") - ref) <= 1e-4


def _cap_loop(c2, t_sw):
    # half-wave into 1 MOhm || 1 pF; a 10 Ohm load switched off and an ideal switch closing C2
    # at t_sw: the diode recharges C2 through 1 mOhm (tau ~ 0.1 ps) and then carries ~5e-7 A
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
    b.add_diode("D1", "a", "o", 1e3, 1e-6)
    b.add_resistor("R", "o", "gnd", 1e6)
    b.add_capacitor("C1", "o", "gnd", 1e-12)
    b.add_switch("S", "o", "h", 1e3, 1e-12)
    b.add_resistor("Rh", "h", "gnd", 10.0)
    b.add_capacitor("C2", "q", "gnd", c2)
    b.add_ideal_switch("Q", "o", "q")
    n, ks, kq = b.graph.num_switches, b.switch_index_of("S"), b.switch_index_of("Q")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(ks, bool(t < t_sw))
        m.set(kq, bool(t >= t_sw))
        return m

    return b, fn


def test_turn_off_after_a_ruled_out_stage_crossing_is_on_time():
    # The recharge's decay read below zero at the c = 1/2 stage only: ruled out (dsed has no
    # turn-off there either), but the diode's turn-off band then kept the 6.6 A recharge peak
    # (a 1.5e-6 A leakage band for a 5e-7 A load) and the real turn-off at 1.41 ms came
    # 158 us late. The ruled-out crossing now restarts the band like a mode change.
    b, fn = _cap_loop(1e-10, 1.4e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(b, t_end=2.2e-3, engine="dsed", switch_fn=fn)
    t_ref = [float(t) for t, k in zip(ex.event_times, ex.event_types) if int(k) == 2 and t > 1.4e-3][0]
    for kw in ({}, {"rtol": 1e-6}):
        b, fn = _cap_loop(1e-10, 1.4e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=2.2e-3, engine="trbdf2", integrator="esdirk43", switch_fn=fn, **kw)
        offs = [e.t_estimated for e in r.commutation_events
                if not e.new_state and 1.4e-3 + 1e-9 < e.t_estimated < 1.7e-3]
        # 1e-7 s: measured within 1e-9 s; the miss was 1.6e-4 s
        assert offs and abs(offs[0] - t_ref) <= 1e-7, (kw, offs, t_ref)


def test_fast_half_wave_turn_off_lands_on_dsed():
    # 20.3 kHz PWM on a 10 kOhm load, 10 pF output. At the load edge before the turn-off both the
    # c = 1/2 stage (the edge's decay read below zero) and the step end crossed; the bracket ran to
    # the stage value and collapsed onto it: the diode turned off at the stage instant, then (at
    # rtol 1e-6) 1.2 us late at its real zero (dsed 2.4900132 ms). The step end is now the bracket.
    def mk():
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
        b.add_diode("D1", "a", "o", 1e3, 1e-6)
        b.add_resistor("R", "o", "gnd", 1e6)
        b.add_capacitor("C1", "o", "gnd", 1e-11)
        b.add_switch("S", "o", "h", 1e3, 1e-12)
        b.add_resistor("Rh", "h", "gnd", 1e4)
        return b, p.make_pwm_switch_fn(20.3e3, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)

    b, fn = mk()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(b, t_end=3e-3, engine="dsed", switch_fn=fn)
    t_ref = [float(t) for t, k in zip(ex.event_times, ex.event_types)
             if int(k) == 2 and 2.485e-3 < t < 2.495e-3][0]
    for kw in ({}, {"rtol": 1e-6}):
        b, fn = mk()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=3e-3, engine="trbdf2", integrator="esdirk43", switch_fn=fn, **kw)
        offs = [e.t_estimated for e in r.commutation_events
                if not e.new_state and 2.4885e-3 < e.t_estimated < 2.495e-3]
        # 2e-8 s: ~60x two location resolutions (1e-4 h, h ~ 1.6 us); measured within 3e-12 s
        # here and 1e-11 s before wave 45; the miss was 4e-7 s (default) and 1.2e-6 s (rtol 1e-6)
        assert any(abs(t - t_ref) <= 2e-8 for t in offs), (kw, offs, t_ref)
