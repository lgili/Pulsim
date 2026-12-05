"""F-5-10: the exact engine reports an interrupted inductor current.

48 V into 1 mH, a switch (g_on 1e3, g_off 1e-9) to ground, 10 kHz 50 %:
at each turn-off 2.4 A is cut into g_off (tau = L·g_off = 1 ps). Under the
output rule (the release default) the event's projection collapses that
transient; before, the state lost ½·L·i² = 2.88 mJ per turn-off with no
record and no warning. Now each cut is an impulse record in the fixed
engine's restart-rule terms, counted by impulse_losses, honoured by on_impulse, and
the run's energy ledger closes with it.
"""

import math
import warnings

import numpy as np
import pytest

import pulsim as p

VIN, L, G_ON, G_OFF = 48.0, 1e-3, 1e3, 1e-9


def _cut():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", VIN)
    b.add_inductor("L", "in", "sw", L)
    b.add_switch("S", "sw", "gnd", G_ON, G_OFF)
    return b


def _run(**kw):
    b = _cut()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 3e-4, switch_fn=p.make_pwm_switch_fn(1e4, 0.5, 0, 1),
                       engine="exact", output_rtol=1e-5, **kw)
    return b, r


def test_each_turn_off_is_an_impulse_record_with_its_energy():
    b, r = _run()
    recs = list(r.reinit_records)
    assert [rec.t for rec in recs] == pytest.approx([5e-5, 1.5e-4, 2.5e-4], rel=1e-9)
    iL = np.asarray(r.i("L"))
    for rec in recs:
        assert (rec.kind, rec.devices, rec.states) == ("cut_set", ["S"], ["L"])
        i_pre = iL[rec.sample]                     # the stored left limit
        assert r.times[rec.sample] == pytest.approx(rec.t, rel=1e-12)
        assert i_pre == pytest.approx(2.39994, rel=1e-6)
        assert rec.dW == pytest.approx(0.5 * L * i_pre ** 2, rel=1e-6)
        assert rec.lambda_ == pytest.approx(-L * i_pre, rel=1e-6)
    imp = p.losses.impulse_losses(b, r)
    assert imp["S"]["n_impulses"] == 3
    assert imp["S"]["E_impulse_total"] == pytest.approx(sum(x.dW for x in recs), rel=1e-12)


def _segment_energy(i0, R, h):
    """Source in and dissipated over h for L di/dt = VIN - R i from i0."""
    tau, iinf = L / R, VIN / R
    a = i0 - iinf
    e1 = -math.expm1(-h / tau) * tau            # ∫ e^{-t/τ}
    e2 = -math.expm1(-2 * h / tau) * tau / 2    # ∫ e^{-2t/τ}
    int_i = iinf * h + a * e1
    int_i2 = iinf ** 2 * h + 2 * iinf * a * e1 + a * a * e2
    return VIN * int_i, R * int_i2


def test_the_energy_ledger_closes_with_the_impulse_records():
    """source in = stored + dissipated + the impulse records, segment by
    segment in closed form from the stored rows (right limit at an event)."""
    _, r = _run()
    t = np.asarray(r.times)
    iL = np.asarray(r.i("L"))
    sw = np.asarray(r.switch_states)[:, 0]
    col = list(r.states.shape)[1]
    rl = {int(k): j for j, k in enumerate(r.right_limit_index)}
    i_col = [k for k in range(col) if np.allclose(np.asarray(r.states)[:, k], iL)][0]
    e_in = e_diss = 0.0
    for k in range(len(t) - 1):
        i0 = r.right_limit_states[rl[k], i_col] if k in rl else iL[k]
        R = 1 / G_ON if sw[k + 1] else 1 / G_OFF   # the left limit's mode
        ein, ed = _segment_energy(i0, R, t[k + 1] - t[k])
        e_in, e_diss = e_in + ein, e_diss + ed
    stored = 0.5 * L * iL[-1] ** 2
    e_imp = sum(rec.dW for rec in r.reinit_records)
    assert e_imp == pytest.approx(3 * 2.879856e-3, rel=1e-6)
    # without the records the ledger misses 8.6 mJ of 8.7 mJ in
    assert e_in == pytest.approx(stored + e_diss + e_imp, rel=1e-6)


def test_on_impulse_warn_and_error_hold_for_the_cut():
    b = _cut()
    fn = p.make_pwm_switch_fn(1e4, 0.5, 0, 1)
    with pytest.warns(UserWarning, match=r"3 impulsive re-initialisation.*S made L dependent \(cut_set"):
        p.simulate(b, 3e-4, switch_fn=fn, engine="exact", output_rtol=1e-5, on_impulse="warn")
    with pytest.raises(p.UnsupportedError) as ei:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.simulate(_cut(), 3e-4, switch_fn=fn, engine="exact", output_rtol=1e-5,
                       on_impulse="error")
    assert ei.value.feature == "impulse"


def test_an_ordinary_commutation_writes_no_record():
    """A DCM buck's diode turn-off at i ~ 0 (a located zero, µA left) and its
    freewheel commutations are no interruption: no record, on_impulse='error'
    runs. (Stored arrays of such runs are bit-identical to before the record:
    the record reads the projection, it never writes the state.)"""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", G_ON, G_OFF)
    b.add_diode("D1", "gnd", "sw", G_ON, G_OFF, 0.0)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 50.0)
    fn = p.make_pwm_switch_fn(1e5, 0.3, b.switch_index_of("S"), b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 5e-4, switch_fn=fn, engine="exact", output_rtol=1e-5,
                       on_impulse="error")
    assert list(r.reinit_records) == []
    assert r.diagnostics["event_projections"]["n_projections"] > 0   # it did project


def test_voltage_sanity_detector_runs_on_the_exact_engine():
    """Ported from the release branch's parked test (engine='auto' there
    routes here with the output rule; this line's default is the rule off).
    Rule off the right limit holds the spike (i_L / g_off) and the detector
    warns; under the rule the projection removes it and the cut is the
    impulse record above (on_impulse='record' is silent, as documented)."""
    b = _cut()
    n = b.graph.num_switches

    def sf(t):
        m = p.SwitchStateMask(n)
        m.set(0, (t % 100e-6) < 50e-6)
        return m

    with pytest.warns(UserWarning, match="largest voltage"):   # rule off: the release default is on
        p.simulate(b, t_end=3e-4, switch_fn=sf, engine="exact", output_rtol=0)


def test_the_loss_port_books_the_cut_energy_as_the_fixed_engine_does():
    """With set_device_losses on S, each turn-off's dW is booked to S as
    device_energy('S')['E_impulse'] (its junction's heat), as the fixed
    engine's restart rule books it: 3 turn-offs of 2.8799 mJ each."""
    fn = p.make_pwm_switch_fn(1e4, 0.5, 0, 1)
    got = {}
    for eng, kw in (("exact", dict(engine="exact", output_rtol=1e-5)),
                    ("pwl", dict(engine="pwl", dt=1e-7, discontinuity_restart=True))):
        b = _cut()
        b.set_device_losses("S", Tj=25.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 3e-4, switch_fn=fn, **kw)
            row = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=fn)}["S"]
        recs = [x for x in r.reinit_records if x.kind == "cut_set"]
        assert len(recs) == 3
        E = r.device_energy("S")["E_impulse"]
        assert E == pytest.approx(sum(x.dW for x in recs), rel=1e-9)
        assert row["E_impulse_total"] == pytest.approx(E, rel=1e-9)
        assert row["impulse_in_junction"] is True
        got[eng] = E
    assert got["exact"] == pytest.approx(got["pwl"], rel=1e-6)
    assert got["exact"] == pytest.approx(3 * 0.5 * L * (VIN * 50e-6 / L) ** 2, rel=1e-3)
