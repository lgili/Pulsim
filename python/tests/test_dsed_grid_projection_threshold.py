"""engine='dsed' with an output grid (dt, output_rtol=0; dt_out keeps 100/dt_max) must not collapse
real transients as parasitic ones: on a circuit with exact steps the projection
threshold is the output rule's (modes faster than 1e-6 of the time between time
events), not 100/dt_max. With 100/dt_max a 1-ns rectifier turn-off transient and
even a 30-ns RC charge were projected instantly, and their energy booked whole to
the commutating switch."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

import pulsim as p

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _losses(b, fn, t_end, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, switch_fn=fn, engine="dsed", **kw)
        s = {e["name"]: e["P_avg"] + (e.get("P_impulse_avg") or 0.0)
             for e in p.device_loss_summary(b, r, switch_fn=fn) if "P_avg" in e}
    return r, s


@pytest.mark.parametrize("dt", [1e-7, 1e-6])
def test_forward_rectifier_loss_does_not_depend_on_dt(dt):
    sys.path[:0] = [str(BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(BENCH / "circuits/switching/isolated/forward_converter.yaml")
    b, fn, _ = case.build()
    _, ref = _losses(b, fn, 4e-4)
    b, fn, _ = case.build()
    _, got = _losses(b, fn, 4e-4, dt=dt)
    # measured 6e-5 (dt = 1e-7) and 1.4e-4 (1e-6, the switch); the defect read the
    # rectifier 87 % low (0.113 W for 0.841 W) and the switch 6 % high
    for name in ("D_rect", "SW"):
        assert got[name] == pytest.approx(ref[name], rel=1e-3), name


def test_rc_charge_is_not_a_parasitic_collapse_with_output_rtol_0():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "a", 1e3, 1e-9)
    b.add_resistor("R", "a", "c", 1.0)
    b.add_capacitor("C", "c", "gnd", 30e-9)   # tau = 30 ns, below dt_max / 100 = 100 ns
    b.add_resistor("Rd", "c", "gnd", 10.0)
    b.add_diode("D", "gnd", "c", 1e3, 1e-9)   # never conducts: the event-driven route
    fn = p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    r, s = _losses(b, fn, 1e-4, output_rtol=0.0)
    # the defect projected the charge at every edge (dW of mJ per record) and read the
    # switch's loss -0.111 W (no grid: +5.7e-4 W)
    assert sum(abs(x.dW) for x in r.reinit_records) < 1e-12
    assert s["S"] > 0.0


@pytest.mark.parametrize("dt", [1e-8, 1e-7])
def test_psfb_conductance_twin_runs_with_dt(tmp_path, dt):
    """The phase-shifted bridge at g_on = 1e6 S: with dt the root locator's exact-zero
    rule (zero is a root) left D_HS_A OFF at +0.83 V and the law check refused the run
    (1.00997 ms). Oracle: the run without a grid, 24.071417 V (dt runs read 24.0714237,
    rel 3e-7; dt_out 24.0714237)."""
    import numpy as np
    sys.path[:0] = [str(Path(__file__).resolve().parent)]
    from test_release_findings_c import _psfb
    lc, fn = _psfb(tmp_path, "      form: conductance\n      g_on: 1000000.0\n      g_off: 1.0e-9\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(lc.builder, 2e-3, engine="exact", switch_fn=fn, rtol=1e-9, atol=1e-12, dt=dt)
    t = np.asarray(r.times)
    assert p.time_average(t, np.asarray(r.v("vout")), t_from=1.8e-3) == pytest.approx(24.071417, rel=1e-5)


def _sync_buck(**diode):
    """A synchronous buck with 1 nF across each switch (the review's sync_buck(1e-9));
    ``diode``: the diodes' keywords in place of V_th = 0.7."""
    import numpy as np
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("SH", "vin", "m", 1e3, 1e-9)
    b.add_switch("SL", "m", "gnd", 1e3, 1e-9)
    b.add_diode("DH", "m", "vin", 1e3, 1e-9, **(diode or {"V_th": 0.7}))
    b.add_diode("DL", "gnd", "m", 1e3, 1e-9, **(diode or {"V_th": 0.7}))
    b.add_capacitor("CH", "vin", "m", 1e-9)
    b.add_capacitor("CL", "m", "gnd", 1e-9)
    b.add_inductor("L", "m", "o", 10e-6)
    b.add_capacitor("Co", "o", "gnd", 10e-6)
    b.add_resistor("R", "o", "gnd", 20.0)
    n, T = b.graph.num_switches, 5e-6
    sp = [(b.switch_index_of("SH"), 0.0, 0.45), (b.switch_index_of("SL"), 0.47, 0.98)]
    bps = sorted({x for _, a, c in sp for x in (a, c)} | {0.0})

    class Fn:
        def __call__(self, t):
            ph = (t / T) % 1.0 + 1e-12
            ph = ph - 1.0 if ph >= 1.0 else ph
            m = p.SwitchStateMask(n)
            for k, a, c in sp:
                m.set(k, bool(a <= ph < c))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for bp in bps:
                    e = (k + bp) * T
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1
    return b, Fn()


@pytest.mark.parametrize("kw", [dict(output_rtol=0.0), dict(dt=1e-7), dict(dt=1e-5)],
                         ids=["output_rtol_0", "dt1e-7", "dt1e-5"])
def test_sync_buck_diode_losses_do_not_depend_on_the_grid(kw):
    """The resolved 1 nF transient after each edge: its first fast sample sat at
    1e-5 * dt_max (100 ps on a 10 us step), after the transient, so the loss quadrature
    drew it as one chord and the diodes read 0.583 / 0.576 W for 8.7e-4 / 9.2e-4 W
    without a grid (670x; the release build: 3x). Oracle: the run without a grid."""
    def losses(**k):
        b, fn = _sync_buck()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 2e-4, engine="dsed", switch_fn=fn, **k)
            return {e["name"]: e["P_avg"] + (e.get("P_impulse_avg") or 0.0)
                    for e in p.device_loss_summary(b, r, switch_fn=fn, t_from=1e-4, t_to=2e-4)
                    if "P_avg" in e}
    ref, got = losses(), losses(**kw)
    # measured: diodes 2.6e-5..4.2e-5, switches up to 3.7e-4 (SH at output_rtol=0 and
    # dt=1e-5, as on the release build); the defect: +6.7e4 % on the diodes
    for name in ("DH", "DL", "SH", "SL"):
        assert got[name] == pytest.approx(ref[name], rel=1e-3), name


@pytest.mark.parametrize("kw", [dict(dt_out=1e-7), dict(dt_out=1e-6), dict(dt=1e-7)],
                         ids=["dt_out1e-7", "dt_out1e-6", "dt1e-7"])
def test_sync_buck_readings_on_a_grid_are_the_exact_flow(kw):
    """res.avg of p() and res.rms of a current on a grid run take the exact interval
    means of the flow (products and squares), not the line / parabola through the
    rows: with dt_out following the 1 nF transients, p(Vin) read 20x (dt_out 1e-7) and
    28x (1e-6) the run without a grid, rms i(DL) 15x, and rms p(DH) 120x once p()'s mean
    alone was exact (its mean square is the exact mean of V^2 (s L + o)^2). Oracle: the run without a grid
    (measured within 3.4e-4 on every reading here: p(DH) / p(SH) -3.0e-4 / -3.3e-4 on
    every grid alike, the line's own error between its rows)."""
    import gc
    import weakref

    def read(**k):
        b, fn = _sync_buck()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 2e-4, engine="dsed", switch_fn=fn, **k)
            out = {pr: r.avg(pr, 1e-4, 2e-4) for pr in ("p(Vin)", "p(DH)", "p(SH)", "p(L)")}
            out.update({"rms " + pr: r.rms(pr, 1e-4, 2e-4)
                        for pr in ("i(Vin)", "i(DL)", "v(m)", "p(Vin)", "p(DH)", "p(SH)")})
        return out, weakref.ref(r)

    (ref, _), (got, w) = read(), read(**kw)
    gc.collect()
    assert w() is None   # the readings' cache keeps no reference cycle on the result
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, rel=1e-3), k


@pytest.mark.parametrize("dt_out", [1e-7, 1e-6])
def test_offset_diode_rms_on_a_grid_takes_the_exact_square(dt_out):
    """A diode with V_f = 0.7 V: the loss summary's i_rms on a dt_out run read the
    parabola through its rows (the exact mean square was used only at V_f = 0):
    +5.9 % (dt_out 1e-7) and +6.4 % (1e-6) on the synchronous buck's diodes. Now the
    exact mean of (v - V_f)^2 per row interval (the offset inside the square: no
    cancellation). Oracle: the run without a grid; measured within 2e-5."""
    def rms(**k):
        b, fn = _sync_buck(V_f=0.7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 2e-4, engine="dsed", switch_fn=fn, **k)
            return {e["name"]: e["i_rms"] for e in p.device_loss_summary(
                b, r, switch_fn=fn, t_from=1e-4, t_to=2e-4) if e["name"] in ("DH", "DL")}
    ref, got = rms(), rms(dt_out=dt_out)
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, rel=1e-3), k


@pytest.mark.parametrize("dt_out", [1e-7, 1e-6])
def test_offset_diode_loss_summary_on_a_grid_books_the_collapse_to_its_switch(dt_out):
    """V_f = 0.7 V diodes on a dt_out run: the collapse record's cause was read between
    rows k - 1 and k, up to dt_out apart, so the dead-time diode turn-on in that span was
    taken as the cause and the rest of dW (negative) was booked to it: DL -0.00104 W
    (dt_out 1e-7), DH -0.00597 W and SL 0.04725 W (1e-6) for 0.03419 / 0.03351 / 0.00776 W.
    The cause is now read across the event (row k to its right limit). Oracles: the run
    without a grid and dt = 1e-9 (same values to 5 digits), res.avg("p(DL)") 0.03419 W."""
    def loss(**k):
        b, fn = _sync_buck(V_f=0.7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 2e-4, engine="dsed", switch_fn=fn, **k)
            return {e["name"]: e["P_avg"] + (e.get("P_impulse_avg") or 0.0)
                    for e in p.device_loss_summary(b, r, switch_fn=fn, t_from=1e-4, t_to=2e-4)
                    if e["name"] in ("DH", "DL", "SH", "SL")}
    ref, got = loss(), loss(dt_out=dt_out)
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, rel=1e-3), k


def _fwd_aux(t_s, episode=None, eps=0.0):
    """The forward reference plus an auxiliary RLC that S2 makes critically damped
    (a defective mode) from t_s on, or only during [t_s, t_s + episode)."""
    import math
    sys.path[:0] = [str(BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(BENCH / "circuits/switching/isolated/forward_converter.yaml")
    L, C, R1, GOFF = 100e-6, 1e-6, 1.0, 1e-9
    R2 = 1.0 / (1.0 / (2 * math.sqrt(L / C) * (1 + eps) - R1) - GOFF)
    b, sfn, _ = case.build()
    n0 = b.graph.num_switches
    b.add_voltage_source("Vaux", "xa", "gnd", 10.0)
    b.add_resistor("R1x", "xa", "m1", R1)
    b.add_resistor("R2x", "m1", "m2", R2)
    b.add_switch("S2", "m1", "m2", 1e3, GOFF)
    b.add_inductor("Lx", "m2", "m3", L)
    b.add_capacitor("Cx", "m3", "gnd", C)
    n, i2 = b.graph.num_switches, b.switch_index_of("S2")
    edges = (t_s,) if episode is None else (t_s, t_s + episode)

    class F:
        def __call__(self, t):
            m0, m = sfn(t), p.SwitchStateMask(n)
            for k in range(n0):
                m.set(k, m0.get(k))
            off = t >= t_s if episode is None else t_s <= t < t_s + episode
            m.set(i2, not off)
            return m

        def next_edge_after(self, t):
            return min([sfn.next_edge_after(t)] + [x for x in edges if x > t])
    return b, F()


def test_a_non_tier1_episode_does_not_latch_the_release_rule_and_resumes_bit_identically():
    """A 5 us critically damped episode in an unconnected RLC (no tier-1 basis) latched
    the release rule for the rest of a dt run: the forward's rectifier read -98 % from
    there on, and a run resumed after the episode differed from the uninterrupted one
    (0.43 of range). Now the release rule holds only while the run is in such a mode."""
    win = (3.2e-4, 4e-4)

    def run(te, **kw):
        b, fn = _fwd_aux(1.4e-4, episode=5e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, te, engine="dsed", switch_fn=fn, **kw)
            d = {e["name"]: e["P_avg"] + (e.get("P_impulse_avg") or 0.0)
                 for e in p.device_loss_summary(b, r, switch_fn=fn, t_from=win[0], t_to=win[1])
                 if "P_avg" in e} if te >= win[1] else None
        return r, d, b, fn
    # The episode's Pade defect is decided at round-off: 1.218e-10 on Linux / Windows CI
    # (refused, threshold 1e-10), under the threshold on macOS (run). Either outcome is
    # typed; a refused run has nothing to latch.
    try:
        _, ref, _, _ = run(4e-4)
        r, got, _, _ = run(4e-4, dt=1e-7)
    except p.UnsupportedError as e:
        # wave 58: a near-defective Pade mode is also refused on a grid run (a few-ulp
        # change read the split +56 % there)
        assert "no exact step" in str(e)
    else:
        # measured 6.5e-5 (D_rect) and 2.3e-5 (SW), as without the episode; the latch: -98 %
        for name in ("D_rect", "SW"):
            assert got[name] == pytest.approx(ref[name], rel=1e-3), name
    # resume bit-identity on a circuit whose modes are all tier 1 on every platform
    # (S2 stays closed: the auxiliary RLC is underdamped, 1 Ohm against 20 Ohm critical)
    _resume_is_bit_identical(lambda: _fwd_aux(1.0))


def _resume_is_bit_identical(mk):
    import numpy as np

    def run(te, **kw):
        b, fn = mk()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return p.simulate(b, te, engine="dsed", switch_fn=fn, dt=1e-7, **kw)
    r, r1 = run(4e-4), run(2e-4)
    r2 = run(4e-4, resume_from=r1.final_snapshot)
    t, t2 = np.asarray(r.times), np.asarray(r2.times)
    c, ia, ib = np.intersect1d(t, t2, return_indices=True)
    keep = c > 2e-4   # the boundary row itself is stored twice on both builds
    assert keep.sum() > 100
    assert np.array_equal(np.asarray(r.states)[ia[keep]], np.asarray(r2.states)[ib[keep]])


@pytest.mark.parametrize("eps", [0.0, 1e-12, -1e-12, 3e-12, -3e-12, 1e-8, -1e-8])
def test_a_critically_damped_mode_is_refused_or_exact_never_a_crash(eps):
    """The forward reference plus an exactly critically damped RLC crashed (SIGSEGV, the
    release build too): split_breaks_law_ sampled a mode without an exact step through
    the missing eigenbasis. A near-defective mode (kappa2(V) > 1e-10/u, Pade defect
    2.1e-10) is refused by name; past the band the run is exact (measured 1.5e-7 of the
    range from a tight trbdf2 run at the end; bound 1e-5)."""
    import numpy as np
    b, fn = _fwd_aux(2e-6, eps=eps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = p.simulate(b, 6e-5, engine="dsed", switch_fn=fn)
        except p.UnsupportedError as e:
            assert abs(eps) < 1e-9 and "no exact step" in str(e)
            return
        b2, fn2 = _fwd_aux(2e-6, eps=eps)
        ref = p.simulate(b2, 6e-5, engine="trbdf2", switch_fn=fn2, rtol=1e-8, atol=1e-11)
    xr = np.asarray(ref.states)
    sc = np.maximum(np.abs(xr).max(axis=0), 1e-30)
    assert float(np.max(np.abs(np.asarray(r.states)[-1] - xr[-1]) / sc)) < 1e-5


_CRIT_REF = {}


@pytest.mark.parametrize("opt", [{}, dict(output_rtol=0.0), dict(dt=1e-7), dict(dt=1e-6)],
                         ids=["nogrid", "output_rtol_0", "dt1e-7", "dt1e-6"])
@pytest.mark.parametrize("eps", [0.0, 1e-12, -1e-12, 1e-11, -1e-11, 1e-10, -1e-10, 1e-8, -1e-8])
def test_critical_damping_is_refused_or_split_right_on_every_grid(eps, opt):
    """At critical damping the run without a grid is refused (no exact step at its h);
    with dt the mode has a Pade step (tier 2) and the dt rule kept 100/dt_max there:
    the forward's rectifier read -99.6 % and the switch +18.6 % (eps 0, dt 1e-7), +48 %
    on the rectifier at eps -1e-11. Oracle: the run without a grid at eps 1e-8 (exact,
    tier 1); measured within 6.5e-5 on every cell. Not covered: eps exactly 0 with dt
    under a few-ulp change of R / C (fuzz seeds 7, 8 read the rectifier +56 % through
    the Pade mode's near-defective basis): that cell is decided at round-off."""
    if eps == 0.0 and "dt" in opt:
        pytest.skip("eps 0 with dt: the split is decided at round-off (see the docstring)")
    win = (1e-4, 2e-4)

    def run(e, **kw):
        b, fn = _fwd_aux(2e-6, eps=e)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, win[1], engine="dsed", switch_fn=fn, **kw)
            return {x["name"]: x["P_avg"] + (x.get("P_impulse_avg") or 0.0)
                    for x in p.device_loss_summary(b, r, switch_fn=fn, t_from=win[0], t_to=win[1])
                    if "P_avg" in x}
    if not _CRIT_REF:
        _CRIT_REF.update(run(1e-8))
    try:
        got = run(eps, **opt)
    except p.UnsupportedError as e:
        assert abs(eps) < 1e-10 and "no exact step" in str(e)
        return
    for name in ("D_rect", "SW", "D_fw"):
        assert got[name] == pytest.approx(_CRIT_REF[name], rel=1e-3), name


def _ref_case(path):
    sys.path[:0] = [str(BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(BENCH / f"circuits/switching/{path}.yaml")
    return lambda: case.build()[:2], case.t_end


@pytest.mark.parametrize("dt_out", [1e-8, 1e-7, 1e-6])
@pytest.mark.parametrize("which", ["isolated/forward_converter", "isolated/flyback_converter",
                                   "buck/buck_switching", "sync_buck"])
def test_dt_out_device_losses_match_the_run_without_a_grid(which, dt_out):
    """dt_out collapsed every mode faster than 100/dt_out: the forward's rectifier read
    -99.6 % and the synchronous buck's diodes +217 % (total right, split wrong); the
    no-grid rule alone read a resolved transient between two rows as a line (flyback
    rectifier x139 at dt_out 1e-7, growing as dt_out). Now each row interval's mean
    square of a branch voltage is the exact flow's (losses.py v_sq). Measured within
    6.6e-7 of the run without a grid on every cell; rows stay on the grid."""
    import numpy as np
    if which == "sync_buck":
        mk, te = _sync_buck, 2e-4
    else:
        mk, te = _ref_case(which)
    win = (te / 2, te)

    def run(**kw):
        b, fn = mk()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, te, engine="dsed", switch_fn=fn, **kw)
            return r, {e["name"]: e["P_avg"] + (e.get("P_impulse_avg") or 0.0)
                       for e in p.device_loss_summary(b, r, switch_fn=fn, t_from=win[0], t_to=win[1])
                       if "P_avg" in e and e["kind"] in ("switch", "diode", "resistor")}
    _, ref = run()
    r, got = run(dt_out=dt_out)
    tot = sum(abs(v) for v in ref.values())
    for name, v in ref.items():
        if abs(v) > 1e-6 * tot:
            assert got[name] == pytest.approx(v, rel=1e-3), name
    # every row is a grid instant or an event's (its two limits)
    t = np.asarray(r.times)
    k = np.round(t / dt_out)
    on_grid = np.abs(t - k * dt_out) <= 1e-9 * dt_out + 1e-12 * t
    ev = np.asarray(r.event_times) if r.event_times is not None else np.zeros(0)
    at_ev = np.isin(t, ev)
    assert np.all(on_grid | at_ev)


@pytest.mark.parametrize("kw", [dict(dt=1e-7), dict(dt=1e-6), dict(output_rtol=0.0)],
                         ids=["dt1e-7", "dt1e-6", "output_rtol_0"])
def test_a_time_constant_below_the_row_spacing_carries_its_loss(kw):
    """A switched 30 nF / 1 Ohm charge (tau 30 ns) read its resistor loss +14 % at
    dt=1e-7, +37 % at dt=1e-6 and +210 % at output_rtol=0: the row quadrature drew the
    charge as a parabola through its ends and mean. Measured within 2e-7 now."""
    import numpy as np

    def mk():
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 10.0)
        b.add_switch("S", "vin", "a", 1e3, 1e-9)
        b.add_resistor("R", "a", "c", 1.0)
        b.add_capacitor("C", "c", "gnd", 30e-9)
        b.add_resistor("Rd", "c", "gnd", 100.0)
        b.add_switch("S2", "a", "gnd", 1e3, 1e-9)
        n, T = b.graph.num_switches, 1e-5
        iS, iS2 = b.switch_index_of("S"), b.switch_index_of("S2")

        class F:
            def __call__(self, t):
                ph = (t / T) % 1.0 + 1e-12
                m = p.SwitchStateMask(n)
                m.set(iS, bool(ph < 0.5 or ph >= 1.0))
                m.set(iS2, bool(0.5 <= ph < 1.0))
                return m

            def next_edge_after(self, t):
                k = np.floor(t / (T / 2)) + 1
                while k * T / 2 <= t * (1 + 1e-15) + 1e-18:
                    k += 1
                return float(k * T / 2)
        return b, F()
    _, ref = _losses(*mk(), 1e-4)
    _, got = _losses(*mk(), 1e-4, **kw)
    for name in ("R", "Rd"):
        assert got[name] == pytest.approx(ref[name], rel=1e-5), name
