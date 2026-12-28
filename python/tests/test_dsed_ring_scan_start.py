"""engine='dsed' without dt keeps every turn-on of a fast diode ring that a dt run takes.

Two scan starts lost them (wave 67, review 2026-12-28b): a start the ladder read significant
to its own bound but not to the step's (a whole 10 ps conduction inside the first 4 ns scan
interval was skipped), and a re-start past the threshold after a graze the decision kept
(both ends of the first interval past the threshold: no branch searched it). The oracle is
the same run with dt=1e-9 (dt=5e-10 takes the same events)."""
import warnings

import numpy as np
import pulsim as p


class _Gate:
    def __init__(self, b, T, d):
        self.n, self.i, self.T, self.d = b.graph.num_switches, b.switch_index_of("Q"), T, d

    def __call__(self, t):
        m = p.SwitchStateMask(self.n)
        m.set(self.i, bool(((t / self.T) % 1.0 + 1e-12) % 1.0 < self.d))
        return m

    def next_edge_after(self, t):
        k = np.floor(t / self.T) - 1
        while True:
            hit = [e for e in (k * self.T, (k + self.d) * self.T) if e > t * (1 + 1e-15) + 1e-18]
            if hit:
                return float(min(hit))
            k += 1


def _boost(Lpar, snub, Coss=20e-12):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 5e-6)
    b.add_switch("Q", "sw", "gnd", 1e2, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", Coss)
    b.add_inductor("Lp", "sw", "sa", Lpar)
    b.add_diode("D", "sa", "vo", 1e3, 1e-9, V_th=0.5)
    if snub:
        b.add_resistor("Rsn", "sa", "sn", 20.0)
        b.add_capacitor("Csn", "sn", "vo", 100e-12)
    b.add_capacitor("Co", "vo", "gnd", 47e-6)
    b.add_resistor("RL", "vo", "gnd", 100.0)
    return b


def _turn_ons(Lpar, snub, t_end, lo, dt=None):
    b = _boost(Lpar, snub)
    kw = {} if dt is None else {"dt": dt}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=t_end, engine="dsed", switch_fn=_Gate(b, 1e-5, 0.3), **kw)
    t = np.asarray(list(r.event_times))
    ty = np.asarray(list(r.event_types)).astype(int)
    return int(((ty == 2) & (t > lo)).sum())


def test_a_ladder_start_insignificant_to_the_step_bound_still_searches_its_interval():
    # 20 nH / 20 pF: a 4 ns ring after each 10 ps conduction, on the long step to the 50 us
    # gate edge (t_end there: a shorter step is not capped and never lost them). 845298e63:
    # 1099 turn-ons after 45.6 us where dt=1e-9 takes 1110 (4141 of 4162 over 65 us). One
    # turn-on of slack: these are significant conductions, not round-off.
    n_free = _turn_ons(20e-9, False, 5e-5, 4.56e-5)
    n_dt = _turn_ons(20e-9, False, 5e-5, 4.56e-5, dt=1e-9)
    assert n_dt >= 1000
    assert abs(n_free - n_dt) <= 1, (n_free, n_dt)


def test_a_restart_inside_a_kept_graze_finds_the_next_turn_on():
    # 5 nH / 20 pF snubbed: after a graze at 55.933 us (kept OFF) 845298e63 took no turn-on
    # until 56.632 us, where dt=1e-9 takes 351 of a 2 ns ring (1696 vs 2047 after 55.9 us).
    n_free = _turn_ons(5e-9, True, 6e-5, 5.59e-5)
    n_dt = _turn_ons(5e-9, True, 6e-5, 5.59e-5, dt=1e-9)
    assert n_dt >= 2000
    assert abs(n_free - n_dt) <= 1, (n_free, n_dt)


def test_a_run_storing_millions_of_ring_rows_stops_typed_and_names_the_ring():
    # 20 nH / 20 pF snubbed, 65 us: the output rule samples the 4 ns ring ~440 times a period
    # (its output_rtol promise); 845298e63 stored 1.86 M rows (735 MB) and one res.avg then
    # took 2.4 GB; dt=1e-9 stores 66 k. Past 1.5 M rows with a ring of period <= 1e-3 dt_max
    # the run stops (~650 MB), typed, naming the diode and its period.
    b = _boost(20e-9, True)
    try:
        p.simulate(b, t_end=6.5e-5, engine="dsed", switch_fn=_Gate(b, 1e-5, 0.3))
    except p.ConvergenceError as e:
        assert e.kind == "max_steps", e.kind
        assert e.device.startswith("D "), e.device
        assert "1500000 rows" in str(e) and "D (branch" in str(e) and "turns on once per" in str(e)
    else:
        raise AssertionError("ran on past 1.5 M rows")


def test_a_ring_the_old_chatter_test_never_flagged_runs_past_the_row_guard():
    # 20 nH / 50 pF snubbed, 130 us: a 6.3 ns ring (33 fires span ~101 ns, just outside the
    # pre-845298e63 chatter window of dt_max/100 = 100 ns), so that build completed it: 9021
    # events = dt=1e-9, 1.60 M rows. 168ffb85b stopped it at 113 us by the 1.5 M-row guard;
    # the guard now waits for the old many-fires test. ~650 MB peak, ~5 s.
    b = _boost(20e-9, True, Coss=50e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1.3e-4, engine="dsed", switch_fn=_Gate(b, 1e-5, 0.3))
    n_rows = len(r.times)
    n_ev = len(list(r.event_times))
    del r
    assert n_rows > 1_500_000, n_rows   # the run crossed the guard's row count
    # the dt=1e-9 oracle takes 9021 (review 2026-12-28b2); a few of slack for round-off
    assert abs(n_ev - 9021) <= 2, n_ev
