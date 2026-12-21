"""A switch opening on a held inductor current with no other path (a transformer's
leakage into g_off): the current decays through the OFF conductance in tau = L/R_off
(about 10 ps here). The readings must integrate that spike by the step's own rule:
the switch's energy is the leakage energy released (energy balance of the run's own
states), and avg v(sw) is vin - d(lambda1)/T (flux balance), on both variable-step
integrators (update-3.0-follow-ups, 2026-12-13)."""
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

ROOT = Path(__file__).resolve().parents[2]
L1 = L2 = 100e-6
M = 0.95 * 100e-6


def _run(integrator, t_end=3e-5):
    import sys
    sys.path[:0] = [str(ROOT / "benchmarks" / "tools")]
    import v1_reader
    c = v1_reader.load(ROOT / "benchmarks/circuits/switching/isolated/flyback_converter.yaml")
    b, fn, _ = c.build()
    kw = dict(engine="trbdf2", t_start=c.t_start)
    if integrator != "trbdf2":
        kw["integrator"] = integrator
    if fn is not None:
        kw["switch_fn"] = fn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, **kw)
        s = {e["name"]: e for e in p.device_loss_summary(b, r)}
    return b, r, s


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_one_switch_opening_balances_energy_and_flux(integrator):
    # 30 us: the first opening at 8 us (19.2 A held in the leakage: 1.9e7 V), the
    # second at 28 us.
    b, r, s = _run(integrator)
    nm = b.state_var_names()
    J = {n: i for i, n in enumerate(nm)}
    t = np.asarray(r.times)
    X = np.asarray(r.states)
    T = t[-1] - t[0]
    i1, i2 = X[:, J["I(T1.p)"]], X[:, J["I(T1.s)"]]
    vin = X[:, J["V(vin)"]]
    lam = L1 * i1 + M * i2
    # flux balance: avg(vin - v(sw)) = d(lambda1)/T (vin is a DC source)
    avg_oracle = 24.0 - (lam[-1] - lam[0]) / T
    assert r.avg("v(sw_drain)") == pytest.approx(avg_oracle, rel=5e-3)
    # energy balance: E_in - other losses - d(stored) is the switch's energy
    isrc = [n for n in nm if n.startswith("Is(Vin")][0]
    e_in = np.trapezoid(-vin * X[:, J[isrc]], t)

    def stored(k):
        v_out = X[k, J["V(out)"]]
        return (0.5 * L1 * i1[k] ** 2 + 0.5 * L2 * i2[k] ** 2 + M * i1[k] * i2[k]
                + 0.5 * 47e-6 * v_out ** 2)

    other = sum(e.get("E_total", 0.0) + e.get("E_impulse_total", 0.0)
                for n, e in s.items() if n != "SW")
    e_sw = e_in - other - (stored(-1) - stored(0))
    assert s["SW"]["E_total"] == pytest.approx(e_sw, rel=1e-2)


def _ll13(extra):
    import sys
    sys.path[:0] = [str(ROOT / "benchmarks" / "tools")]
    import v1_reader
    c = v1_reader.load(ROOT / "benchmarks/circuits/switching/isolated/ll13_active_clamp_forward.yaml")
    b, fn, _ = c.build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, c.t_end, engine="trbdf2", t_start=c.t_start, switch_fn=fn,
                       initial_state=c._dc_start(b, fn), **extra)
        s = {e["name"]: e for e in p.device_loss_summary(b, r)}
    J = {n: i for i, n in enumerate(b.state_var_names())}
    return r, s, J, np.asarray(r.times), np.asarray(r.states)


@pytest.mark.parametrize("extra", [{}, {"integrator": "esdirk43"}])
def test_ll13_drain_average_is_lm_volt_seconds(extra):
    # Lm_core sits from drain to ground: avg v(drain) = Lm * dI(Lm) / T on every
    # trajectory. It read 38.22 V (trbdf2) / 37.00 V (esdirk43) for 45.46 V: 11 of 13
    # turn-offs stepped over their 0.17 ps L/R_off spike in one backward-Euler probe
    # whose rows' trapezoid books half its volt-seconds.
    r, _, J, t, X = _ll13(extra)
    oracle = 99e-6 * (X[-1, J["I(Lm_core)"]] - X[0, J["I(Lm_core)"]]) / (t[-1] - t[0])
    assert r.avg("v(drain)") == pytest.approx(oracle, rel=5e-3)


@pytest.mark.parametrize("extra", [{}, {"integrator": "esdirk43"}])
def test_ll13_switch_energy_meets_the_energy_balance(extra):
    # Both switches are open in the dead time when S_main turns off: the leakage spike
    # goes into their two R_off. E_in - load - diodes - d(stored) is their energy
    # (703.0 W); the readings were 168 W (trbdf2) / 42 W (esdirk43). The first step after
    # each edge is backward Euler (h ~ 0.15..0.3 tau), which dissipates 1/2 L di^2 of its
    # own: the reading stays below the balance, by 4.6 % / 4.9 % measured. Over ulp draws
    # (FUZZ_SEED 0..60) 0.944 .. 0.991: a probe whose Newton test round-off decides at 1e8 V
    # is retaken at 2x first (100x stepped over one spike: 0.90 on seeds 4, 17, 19).
    r, s, J, t, X = _ll13(extra)
    T = t[-1] - t[0]
    i = {n: X[:, J[f"I({n})"]] for n in ("Lm_core", "Lleak_prim", "Lsec", "Lout")}
    vc = X[:, J["V(vin)"]] - X[:, J["V(clamp_node)"]]
    vo = X[:, J["V(vout)"]]
    W = 0.5 * (99e-6 * i["Lm_core"] ** 2 + 1e-6 * i["Lleak_prim"] ** 2 + 4e-6 * i["Lsec"] ** 2
               + 2.2e-6 * i["Lout"] ** 2 + 1e-6 * vc ** 2 + 47e-6 * vo ** 2)
    e_in = np.trapezoid(-48.0 * X[:, J["Is(Vin)"]], t)
    e_load = np.trapezoid(vo ** 2 / 1.0, t)
    e_d = sum(s[n]["E_total"] for n in ("D_fwd", "D_free"))
    oracle = e_in - e_load - e_d - (W[-1] - W[0])
    ratio = (s["S_main"]["E_total"] + s["S_clamp"]["E_total"]) / oracle
    print("switch energy / balance", ratio, oracle / T)
    assert 0.93 < ratio < 1.005


def _llc(engine, **kw):
    import sys
    sys.path[:0] = [str(ROOT / "benchmarks" / "tools")]
    import v1_reader
    c = v1_reader.load(ROOT / "benchmarks/circuits/switching/isolated/llc_half_bridge_zvs.yaml")
    b, fn, _ = c.build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, c.t_end, engine=engine, t_start=c.t_start, switch_fn=fn, **kw)
        return {e["name"]: e for e in p.device_loss_summary(b, r)}["D_hi"]


def test_llc_body_diode_turn_on_and_edge_mode_on_esdirk43():
    """llc_half_bridge_zvs, D_hi (g_on 1000 S) across the 400 pF mid node. Two ESDIRK43
    defects, each measured against dsed (peak 2.2293 A, avg 0.035945 A):
    - its turn-on was landed 1.4 ps late (the 1e-4 h bracket of a 39 ns step; mid at
      5.6e9 V/s): 7.6 mV across g_on, a 7.556 A row. A turn-on is now bracketed until
      g_on * overshoot is within atol + rtol max|i|: 2.2293 A.
    - the step after S_hi's turn-on crossed the 0.2 ns Coss mode it excites (D_hi || S_hi)
      in one 25 ns step, accepted on the filtered estimate; the trapezoid booked the
      undecayed probe value: avg 0.036238 (+0.82 %). The estimate is raw in the window
      after a gate edge whose probe moved the states: 0.035985 (+0.11 %, 2207aa2e's
      esdirk43; trbdf2 +0.035 %). Bound 3e-3."""
    ref_peak, ref_avg = 2.229276, 0.0359446
    d = _llc("trbdf2", integrator="esdirk43")
    assert d["i_peak"] == pytest.approx(ref_peak, rel=1e-3)
    assert d["i_avg"] == pytest.approx(ref_avg, rel=3e-3)
