"""simulate(live_stream=, progress=) on both time-stepping engines
(refactor-unified-transient-stepper 9.3, add-probes-and-recorders 8.5): the
consumer reads exactly the rows the result holds, on the fixed grid (every
step or store_every) and on the variable-step engine's accepted grid; a stop
from the consumer ends the run at a step boundary with the same rows on both
sides."""
import warnings

import numpy as np
import pytest

import pulsim as p

F_SW, DUTY = 50e3, 0.4


def _rectifier():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", 0.0, 100.0, 50.0)
    for nm, a, c in (("D1", "s", "dp"), ("D2", "gnd", "dp"),
                     ("D3", "dn", "s"), ("D4", "dn", "gnd")):
        b.add_diode(nm, a, c, 1e3, 1e-9)
    b.add_resistor("RL", "dp", "dn", 100.0)
    b.add_resistor("Rtie", "dn", "gnd", 1e6)
    b.add_capacitor("C", "dp", "dn", 10e-6)
    return b


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    return b


def _sw():
    return p.make_pwm_switch_fn(frequency=F_SW, duty=DUTY, switch_idx=0,
                                num_switches=2)


CASES = {
    "rect-pwl": (_rectifier, 20e-3, dict(engine="pwl", dt=1e-6)),
    "rect-pwl-store7": (_rectifier, 20e-3, dict(engine="pwl", dt=1e-6, store_every=7)),
    "rect-trbdf2": (_rectifier, 20e-3, dict(engine="trbdf2", rtol=1e-6, atol=1e-9)),
    "buck-pwl": (_buck, 1e-3, dict(engine="pwl", dt=1e-7, switch_fn=_sw())),
    "buck-trbdf2": (_buck, 1e-3, dict(engine="trbdf2", switch_fn=_sw())),
}


def _run(make, t_end, kw, **extra):
    st = p.NativeLiveStream(capacity=1_000_000, decimate=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(make(), t_end, live_stream=st, **kw, **extra)
    t, x = st.get_new_samples()
    return res, t, x


def _same_rows(res, t, x):
    np.testing.assert_array_equal(t, np.asarray(res.times))
    np.testing.assert_array_equal(x, np.asarray(res.states))


@pytest.mark.parametrize("case", list(CASES))
def test_consumer_reads_exactly_the_stored_rows(case):
    make, t_end, kw = CASES[case]
    res, t, x = _run(make, t_end, kw)
    _same_rows(res, t, x)
    if kw["engine"] == "trbdf2":   # the accepted grid is not uniform
        assert np.ptp(np.diff(res.times)) > 1e-3 * np.diff(res.times).max()
    if kw.get("store_every"):
        assert res.times.size == (round(t_end / kw["dt"]) // 7) + 1


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_a_stop_on_a_gate_edge_leaves_the_same_rows(engine):
    # the stop comes from a tick at a gate edge (k / F_SW: the turn-on); the
    # run ends at the next step boundary, the result keeps the rows up to it
    # and the consumer has read exactly those
    st = p.NativeLiveStream(capacity=1_000_000, decimate=1)
    n_tick = [0]

    def tick(t, x):
        n_tick[0] += 1
        if n_tick[0] == 6:
            st.stop()

    kw = dict(engine=engine, switch_fn=_sw(), step_observer=tick,
              controller_period=1.0 / F_SW)
    if engine == "pwl":
        kw["dt"] = 1e-7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(_buck(), 1e-3, live_stream=st, **kw)
    t, x = st.get_new_samples()
    _same_rows(res, t, x)
    T = np.asarray(res.times)
    assert np.all(np.diff(T) > 0)
    # stopped near the 6th tick (t = 5 / F_SW = 100 us), far before t_end;
    # a missed stop would run to 1 ms
    assert 5 / F_SW - 1e-6 <= T[-1] <= 5 / F_SW + 20e-6, T[-1]


def test_trbdf2_store_every_with_live_stream_is_refused():
    # Decimate{n} picks its rows after the run: they cannot be streamed live
    with pytest.raises(p.UnsupportedError, match="after the run"):
        _run(_rectifier, 5e-3, dict(engine="trbdf2", store_every=3))


def test_trbdf2_progress_prints_each_quarter(capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.simulate(_rectifier(), 20e-3, engine="trbdf2", progress=25)
    pcts = [int(ln.split()[1].rstrip("%")) for ln in capsys.readouterr().out.splitlines()
            if ln.strip().startswith("progress:")]
    assert pcts == [25, 50, 75, 100], pcts


def _island():
    # The island (1 mF between x and y) floats once Sx opens at 20 us: every draw aborts
    # there after >= 116 rows (fuzz seeds 0..60: 51 at the diode probe at 20 us, 10 one
    # step later). The subject before, g_off = 1e-12 from t = 0, had 2C/h x eps = 2e-9 S
    # against g_off = 1e-12 S at the 2e-10 s probe: rounding decided whether the probe
    # factored, and 51 of 61 draws aborted at t = 0 with no row to stream.
    from . import test_trbdf2_robustness as rb
    b, pwm, t_end = rb._buck_with_island(True, c_f=1e-3, g_off_island=0.0)
    b.add_switch("Sx", "x", "gnd", 1e3, 0.0, form="conductance")
    n, kx = b.graph.num_switches, b.switch_index_of("Sx")

    def fn(t):
        m0, m = pwm(t), p.SwitchStateMask(n)
        for i in range(n):
            if i != kx and m0.get(i):
                m.set(i, True)
        m.set(kx, bool(t < 20e-6))
        return m
    return b, t_end, dict(engine="trbdf2", switch_fn=fn)


def _newton_stall():
    from . import test_partial_results as pr
    return pr.failing_rectifier(), 1.7e-2, dict(
        engine="pwl", dt=2e-4, enable_nonlinear_refresh=True, max_dt_halvings=0,
        # an abort is the subject: restart-less fixed step, as test_partial_results._fail
        # (under the release default the restart rule converges here)
        discontinuity_restart=False)


@pytest.mark.parametrize("make", [_island, _newton_stall])
def test_an_aborted_run_streams_the_rows_of_partial(make):
    # a SimulationAborted carries .partial; the consumer has read exactly
    # those rows (trbdf2 used to keep the last one back: 1 of 2 on the island)
    b, t_end, kw = make()
    st = p.NativeLiveStream(capacity=1_000_000, decimate=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.SimulationAborted) as ei:
            p.simulate(b, t_end, live_stream=st, **kw)
    t, x = st.get_new_samples()
    assert len(ei.value.partial.times) >= 2
    _same_rows(ei.value.partial, t, x)


def test_auto_routes_store_every_with_live_stream_to_the_fixed_step():
    # trbdf2 cannot stream store_every rows (it picks them after the run):
    # 'auto' routes the pair to pwl, which needs a dt like every routed run
    st = p.NativeLiveStream(capacity=1_000_000, decimate=1)
    with pytest.raises(p.UnsupportedError, match="pass dt="):
        p.simulate(_rectifier(), 5e-3, live_stream=st, store_every=3)
    res, t, x = _run(_rectifier, 5e-3, dict(dt=1e-6, store_every=3))
    _same_rows(res, t, x)
    assert res.times.size == 5000 // 3 + 1
