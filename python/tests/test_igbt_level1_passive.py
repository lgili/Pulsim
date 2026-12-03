"""The level-1 IGBT and the Shockley diode with breakdown are passive.

IGBT: I_C = α(V_GE)·[s(V_CE − V_CE_sat) − s(−V_CE_sat)]/R_CE_sat, s(x) =
(x + √(x² + v_knee²))/2 (models/igbt_level1.hpp). Without the − s(−V_CE_sat)
term it was positive at every V_CE: 3.3e-4 A at V_CE = 0 and up to
α·v_knee²/(4·R_CE_sat) = 0.50 mW generated for V_CE < 0 (defaults, gate on).

Shockley with BV > 0: the breakdown mirror now vanishes at 0 V; it carried
+I_S there and generated for −BV/2 < v < 0 (−1.7e-11 W at I_S = 1e-9, n = 1.8).
"""

import warnings

import numpy as np
import pytest

import pulsim as p

VSAT, R, VT, KAPPA, VK = 1.5, 0.05, 5.0, 10.0, 0.01


def _reading(build, name, nodes, vals):
    b = p.CircuitBuilder()
    build(b)
    vals = np.broadcast_arrays(*(np.asarray(v, float).ravel() for v in vals))
    x = np.zeros((vals[0].size, b.graph.num_nodes + b.graph.num_branches))
    for nd, v in zip(nodes, vals):
        x[:, b.node_id_of(nd)] = v
    i, pw = p._pulsim.static_device_readings(b.graph, b.pool, x, b.branch_index_of(name))[:2]
    return np.asarray(i, float), np.asarray(pw, float)


def _igbt(vc, ve, vg, vsat=VSAT, r=R, vk=VK):
    return _reading(lambda b: b.add_igbt_level1("Q", "c", "e", "g", vsat, r, VT, KAPPA, vk),
                    "Q", ("c", "e", "g"), (vc, ve, vg))


def _s(x, vk=VK):
    """s(x) = (x + √(x² + vk²))/2 without the cancellation below 0."""
    x = np.asarray(x, float)
    r = np.hypot(x, vk)
    return np.where(x >= 0, (x + r) / 2, vk**2 / (2 * (r - np.minimum(x, 0))))


def _alpha(vge):
    return 0.5 * (1 + np.tanh(KAPPA * (np.asarray(vge, float) - VT) / 2))


def _grid():
    m = np.geomspace(1e-12, 1e3, 60)
    return np.unique(np.concatenate([-m, [0.0], m, np.linspace(-3, 3, 241), VSAT + np.linspace(-0.05, 0.05, 41)]))


@pytest.mark.parametrize("vsat,r,vk", [(VSAT, R, VK), (VSAT, R, 0.1), (0.5, 0.01, VK)])
def test_igbt_absorbed_power_is_never_negative(vsat, r, vk):
    vce = _grid()
    vge = np.concatenate([np.linspace(-20, 20, 41), VT + np.linspace(-0.5, 0.5, 21)])
    G, V = np.meshgrid(vge, vce, indexing="ij")
    for swap in (False, True):     # collector and emitter exchanged
        vc, ve = (0 * V, V) if swap else (V, 0 * V)
        i, pw = _igbt(vc, ve, ve + G, vsat, r, vk)
        v = (vc - ve).ravel()
        assert np.all(i * v >= 0.0), (i * v).min()
        assert np.all(pw >= 0.0)
        assert np.all(i[v == 0.0] == 0.0)
        on = _alpha(G.ravel()) > 1e-6
        assert np.all(i[on & (v != 0)] * v[on & (v != 0)] > 0.0)


def test_igbt_is_monotone_in_v_ce_through_the_knee_and_threshold():
    vce = np.linspace(-3.0, 4.0, 7001)
    for vge in (0.0, 4.5, 5.0, 5.5, 15.0):
        i, _ = _igbt(vce, 0.0, vge)
        assert np.all(np.diff(i) >= 0.0), (vge, np.diff(i).min())


def test_igbt_differs_from_the_unshifted_law_by_the_stated_constant():
    """|ΔI_C| = α·s(−V_CE_sat)/R_CE_sat ≤ α·v_knee²/(4·V_CE_sat·R_CE_sat) = 3.3e-4 A."""
    vce = np.concatenate([np.linspace(-10, 10, 401), [50.0, 600.0]])
    for vge in (5.0, 15.0):
        i, _ = _igbt(vce, 0.0, vge)
        a = _alpha(vge)
        new = a * (_s(vce - VSAT) - _s(-VSAT)) / R
        old = a * _s(vce - VSAT) / R
        np.testing.assert_allclose(i, new, rtol=1e-6, atol=1e-12)
        bound = a * VK**2 / (4 * VSAT * R)
        assert np.all(np.abs(i - old) <= bound * (1 + 1e-6) + 1e-9 * np.abs(old))
        assert abs(bound - 3.33e-4 * a) < 1e-6
    # far above the knee the slope is the on-state resistance
    i, _ = _igbt(np.array([5.0]), 0.0, 15.0)
    assert i[0] == pytest.approx((5.0 - VSAT) / R, rel=1e-4)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_igbt_driven_backwards_without_its_fwd_absorbs_power(engine):
    """−10 V behind 1 Ω on the collector, gate at 15 V, no FWD: the device blocks
    and leaks. Base read I_C = +4.35e-5 A against V_CE ≈ −10 V (−0.43 mW
    generated) on both engines; now I_C = −2.9e-4 A, absorbed."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vs", "s", "gnd", -10.0)
    b.add_resistor("Rs", "s", "c", 1.0)
    b.add_voltage_source("Vg", "g", "gnd", 15.0)
    b.add_igbt_level1("Q1", "c", "gnd", "g", VSAT, R, VT)
    kw = dict(dt=1e-6) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-5, engine=engine, **kw)
    vc = np.asarray(r.v("c"))[1:]       # row 0 is the zero start state
    ic = (-10.0 - vc) / 1.0              # through Rs into the collector
    assert np.all(vc < -9.9)
    assert np.all(ic * vc >= 0.0), (ic * vc).min()
    assert np.all(np.abs(ic) <= VK**2 / (4 * VSAT * R) * (1 + 1e-6))


@pytest.mark.parametrize("I_S,n,BV", [(1e-12, 1.0, 100.0), (1e-9, 1.8, 100.0), (1e-9, 1.0, 5.0)])
def test_shockley_breakdown_branch_passes_through_the_origin(I_S, n, BV):
    vd = np.unique(np.concatenate([np.linspace(-BV * 1.2, 1.0, 2001), [0.0, -1e-3, 1e-3, -0.026]]))
    for gmin in (1e-12, 0.0):
        i, pw = _reading(lambda b: b.add_shockley_diode("D", "a", "k", I_S, n, 0.025852, gmin, BV),
                         "D", ("a", "k"), (vd, 0 * vd))
        assert np.all(i * vd >= 0.0), (i * vd).min()
        assert np.all(pw >= 0.0)
        assert i[vd == 0.0][0] == 0.0
        assert np.all(np.diff(i) >= 0.0)
        # reverse, far from both knees: the textbook leakage −I_S (it read ≈ 0)
        v = -BV / 2
        j = np.argmin(np.abs(vd - v))
        assert i[j] == pytest.approx(-I_S + gmin * vd[j], rel=1e-6)
