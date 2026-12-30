"""pwl: a capacitor loop that closes through no switching device books its energy to none.

A source charging a split DC link at the start (400 V onto 2 x 100 uF at 0 V) closes a
capacitor loop through the source alone. On 94aee20b9 the record named S1 (ON, at a
capacitor terminal, carrying no charge by KCL) as its cause and the loss summary booked
the link's 4.000 J to it (2000 W over 2 ms). Oracle: engine='dsed' books 0 J to S1 and
names the source only (audit 2026-12-29, F3). Control: a bank closed through S and D is
still shared (dsed S 0.22866 J, D 0.022866 J; pwl 0.22600 / 0.022600, band 2.5 %).
"""
import warnings

import pytest

import pulsim as p


def _half_bridge():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "p", "0", 400.0)
    b.add_switch("S1", "p", "sw", 1e3, 1e-9)
    b.add_switch("S2", "sw", "0", 1e3, 1e-9)
    b.add_diode("D1", "sw", "p", 1e3, 1e-9)
    b.add_diode("D2", "0", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "o", 1e-3)
    b.add_resistor("R", "o", "m", 10.0)
    b.add_capacitor("C1", "p", "m", 100e-6)
    b.add_capacitor("C2", "m", "0", 100e-6)
    fn = p.make_dead_time_pwm_pair_fn(20e3, 0.5, b.switch_index_of("S1"), b.switch_index_of("S2"),
                                      b.graph.num_switches, 0.5e-6)
    return b, fn, 2e-3, 1e-7, 4.0   # dW = (C/2) V^2 / 2 = 4 J


def _source_beside_a_switch():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "0", 10.0)
    b.add_capacitor("C", "a", "0", 1e-6, 0.0)
    b.add_switch("S", "a", "x", 1e3, 1e-9)
    b.add_resistor("R", "x", "0", 1e3)
    fn = p.make_pwm_switch_fn(1e4, 0.9, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    return b, fn, 5e-6, 1e-7, 5e-5


@pytest.mark.parametrize("make", [_half_bridge, _source_beside_a_switch], ids=["half_bridge", "rc"])
def test_a_loop_closed_by_the_source_alone_is_no_switchs(make):
    b, fn, t_end, dt, dW = make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, engine="pwl", dt=dt, switch_fn=fn)
        booked = {d["name"]: d.get("E_impulse_total") for d in p.device_loss_summary(b, r)}
    rec = [x for x in r.reinit_records if x.t == 0.0 and x.kind == "capacitor_loop"]
    assert len(rec) == 1
    assert rec[0].dW == pytest.approx(dW, rel=1e-6)                # the record itself stays
    names = {d["name"] for d in b.components() if d.get("kind") in ("switch", "diode")}
    assert not names & set(rec[0].devices), rec[0].devices         # dsed: the source only
    assert all(not booked[n] for n in names), booked               # dsed: 0 J (was dW on the switch)


def test_a_bank_closed_through_its_switch_keeps_its_shares():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 100.0)
    b.add_resistor("Rc", "in", "a", 1.0)
    b.add_capacitor("C1", "a", "gnd", 100e-6, 100.0)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    b.add_diode("D", "b", "c", 1e3, 1e-9)
    b.add_capacitor("C2", "c", "gnd", 100e-6, 0.0)
    b.add_resistor("R2", "c", "gnd", 50.0)
    sw = p.make_pwm_switch_fn(500.0, 0.6, b.switch_index_of("S"), b.graph.num_switches, 10.3e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine="pwl", dt=10e-6, switch_fn=sw)
        booked = {d["name"]: d.get("E_impulse_total") for d in p.device_loss_summary(b, r)}
    assert booked["S"] == pytest.approx(0.22866, rel=2.5e-2)    # dsed
    assert booked["D"] == pytest.approx(0.022866, rel=2.5e-2)   # dsed
