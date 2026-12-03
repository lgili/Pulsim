"""The level-1 MOSFET law is passive, monotone and odd under a terminal swap.

The law is K·[s(V_GS − V_T)² − s(V_GD − V_T)²]·(1 + λ|V_DS|), s the softplus of
sharpness κ (models/mosfet_level1.hpp). The sigmoid-blended triode polynomial it
replaced generated power near threshold: i·v = −0.29 mW at V_OV = −0.20 V,
V_DS = −0.21 V (K = 1.43, κ = 15), slope down to −0.040 S, on every engine.
"""

import warnings

import numpy as np
import pytest

import pulsim as p

K, VT, KAPPA = 1.43, 3.0, 15.0


def _law(vd, vs, vg, lam=0.02, K=K, VT=VT, kappa=KAPPA):
    """(current into the drain, absorbed power) at each (vd, vs, vg) row, from the
    device law itself (the reading every engine stamps)."""
    b = p.CircuitBuilder()
    b.add_mosfet_level1("M", "d", "s", "g", K, VT, lam, kappa, False)
    vd, vs, vg = np.broadcast_arrays(*(np.asarray(x, float).ravel() for x in (vd, vs, vg)))
    x = np.zeros((vd.size, b.graph.num_nodes + b.graph.num_branches))
    for name, val in (("d", vd), ("s", vs), ("g", vg)):
        x[:, b.node_id_of(name)] = val
    i, pw = p._pulsim.static_device_readings(b.graph, b.pool, x, b.branch_index_of("M"))[:2]
    return np.asarray(i, float), np.asarray(pw, float)


def _grid(lo, hi, n):
    return np.unique(np.concatenate([np.linspace(lo, hi, n), [0.0]]))


@pytest.mark.parametrize("lam", [0.0, 0.02, 0.2])
def test_absorbed_power_is_never_negative(lam):
    vov = _grid(-1.5, 3.0, 181)
    vds = np.unique(np.concatenate([_grid(-3.0, 3.0, 241), [-0.213, 0.213],
                                    np.geomspace(1e-12, 1e-3, 10), -np.geomspace(1e-12, 1e-3, 10)]))
    A, D = np.meshgrid(vov, vds, indexing="ij")
    i, pw = _law(D, 0.0, A + VT, lam)
    v = D.ravel()
    assert np.all(i * v >= 0.0), (i * v).min()
    assert np.all(pw >= 0.0)
    assert np.all(i[v == 0.0] == 0.0)
    assert np.all(i[v != 0.0] * v[v != 0.0] > 0.0)   # strictly: current follows V_DS
    # the old law's worst point: −0.290 mW there
    i0, p0 = _law(-0.213, 0.0, VT - 0.203, lam)
    assert i0[0] < 0.0 and p0[0] > 0.0


def test_large_and_reversed_voltages_stay_finite_and_passive():
    vals = np.array([-1000.0, -100.0, -10.0, 10.0, 100.0, 1000.0])
    D, G, S = np.meshgrid(vals, vals, [0.0, -50.0, 50.0], indexing="ij")
    i, pw = _law(D, S, G, 0.02)
    assert np.all(np.isfinite(i)) and np.all(pw >= 0.0)


@pytest.mark.parametrize("lam", [0.0, 0.02])
def test_monotone_in_v_ds_through_the_threshold_band(lam):
    for vov in (-0.5, -0.2, -0.05, 0.0, 0.1, 1.0):
        vds = np.linspace(-1.0, 1.5, 5001)
        i, _ = _law(vds, 0.0, vov + VT, lam)
        # non-decreasing (s_a² − s_u² is formed from monotone operations where
        # it is flat; the switch between the law's two forms may step back by
        # ~2 ulp, so 4 ulp of slack); strictly increasing with λ > 0
        d = np.diff(i)
        if lam == 0.0:
            assert np.all(d >= -4.5e-16 * np.abs(i[1:])), (vov, d.min())
        else:
            assert np.all(d > 0.0), (vov, d.min())


def test_odd_under_a_terminal_swap():
    rng = np.random.default_rng(3)
    vd, vs, vg = rng.uniform(-3, 3, 400), rng.uniform(-3, 3, 400), rng.uniform(0, 8, 400)
    i1, _ = _law(vd, vs, vg)
    i2, _ = _law(vs, vd, vg)
    np.testing.assert_allclose(i1, -i2, rtol=1e-12, atol=1e-15)


def test_deep_off_has_no_negative_conductance():
    vds = np.linspace(-20.0, 20.0, 4001)
    for vgs in (-10.0, 0.0, 1.5, 2.5):
        i, _ = _law(vds, 0.0, vgs)
        assert np.all(np.diff(i) >= 0.0)
        # off while both overdrives are ≤ −0.5 V: |i| ≤ K·s(−0.5)²·(1 + λ|V_DS|),
        # s(−0.5) = ln(1 + e^{−7.5})/κ (1.94e-9 A at V_DS = 0)
        off = (vgs - VT <= -0.5) & (vgs - vds - VT <= -0.5)
        bound = K * (np.log1p(np.exp(-7.5)) / KAPPA) ** 2 * (1 + 0.02 * np.abs(vds))
        assert np.all(np.abs(i[off]) <= bound[off] * (1 + 1e-12))


def test_well_above_threshold_it_is_the_ideal_square_law():
    # relative error below 2·e^{−κm}, m the smaller overdrive (header bound)
    for vov, vds in ((5.0, 0.2), (5.0, 10.0), (2.0, 0.5), (1.0, 3.0), (5.0, -0.3)):
        i, _ = _law(vds, 0.0, vov + VT, 0.02)
        u = vov - vds
        ideal = K * (max(vov, 0) ** 2 - max(u, 0) ** 2) * (1 + 0.02 * abs(vds))
        m = min(abs(vov), abs(u))
        assert abs(i[0] - ideal) <= 2 * np.exp(-KAPPA * m) * abs(ideal) + 1e-15 * abs(ideal)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_a_slow_gate_ramp_through_threshold_generates_no_energy(engine):
    """−0.25 V behind 1 Ω on the drain, gate ramped 2.5 → 3.5 V over 1 ms: the
    channel crosses the old law's negative-power region (third quadrant,
    V_OV ≈ −0.2 V). Base read −0.276 mW at t ≈ 0.26 ms on both engines."""
    vdd = -0.25
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdd", "vdd", "gnd", vdd)
    b.add_resistor("Rd", "vdd", "d", 1.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 2.5, 3.5, 0.0, 1e-3, 0.0, 1e-3, 1e-3)
    b.add_mosfet_level1("M1", "d", "gnd", "g", K, VT, 0.02, KAPPA, False)
    kw = dict(dt=1e-6) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-3, engine=engine, **kw)
    t = np.asarray(r.times)
    vd = np.asarray(r.v("d"))
    i = (vdd - vd) / 1.0
    assert np.abs(i).max() > 0.1, "the channel must conduct (control)"
    pm = vd * i
    assert pm.min() >= -1e-12 * np.abs(pm).max()
    # energy: what the resistor dissipates never exceeds what the source gives
    w = t <= 0.5e-3
    e_src = np.trapezoid(vdd * i[w], t[w])
    e_r = np.trapezoid(i[w] ** 2, t[w])
    assert e_r <= e_src * (1 + 1e-9)
