"""steady_state_stats: memory held while it reads (wave 64a-7 item 7)."""
import pytest


def test_the_two_limit_view_is_released_before_the_results_own_readers(monkeypatch):
    """wave 64a-7 item 7: steady_state_stats kept its with_event_limits view (every restart
    sub-step a row) alive while res.avg / res.rms built theirs: RSS 0.64 -> 2.4 GB on a
    50k-step run with 1.28 M sub-steps (1.x GB after)."""
    import gc
    import weakref

    import pulsim as p
    from pulsim import _result_views, stats

    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    sw = p.make_pwm_switch_fn(frequency=50e3, duty=0.4, switch_idx=0, num_switches=2)
    res = p.simulate(b, 4e-4, dt=1e-7, switch_fn=sw, engine="pwl")
    views, alive = [], []
    real_view, real_rms = _result_views.with_event_limits, stats.time_rms

    def view(result, **kw):
        v = real_view(result, **kw)
        views.append(weakref.ref(v))
        return v

    def rms(first, *a, **kw):
        if first is res:   # the result's own reader is about to run
            gc.collect()
            alive.extend(r() is not None for r in views)
        return real_rms(first, *a, **kw)

    monkeypatch.setattr(_result_views, "with_event_limits", view)
    monkeypatch.setattr(stats, "time_rms", rms)
    st = p.steady_state_stats(res, "out", last=2e-4)
    assert views and alive == [False]
    assert st.mean == pytest.approx(res.avg("v(out)", 2e-4), rel=1e-12)
