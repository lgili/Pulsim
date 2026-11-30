"""The MRAS ``filter_adaptive_model`` state (``_psi_f_alpha`` / ``_psi_f_beta``)
through the state-capture paths.

* snapshot / resume: a Python library block's state is its ``__dict__``,
  deep-copied (``_control_state._save_part``), so the private filter
  fields travel with it; a split run equals the unsplit one bit for bit
  (the same build continuing its own run).
* periodic steady state: a Python library block is refused by name
  (``hidden_controller_state``), with or without the option.
* the YAML chain's C++ adapter: the filter fields sit in the captured
  POD (``chain.capture``), so ``save_state`` / ``restore_state`` replays.
"""

from __future__ import annotations

import math
import pickle
import warnings

import numpy as np
import pytest

import pulsim as p

_MOTOR = dict(Rs=2.46, Ls=0.0948, Lr=0.0948, Lm=0.0874, Rr=1.23)


def _build(rate=True):
    b = p.CircuitBuilder()
    # a rotating (v, i) pair at 30 Hz: only signals for the observer
    for name, amp, ph in (("va", 100.0, 0.0), ("vb", 100.0, -90.0),
                          ("ia", 7.0, -30.0), ("ib", 7.0, -120.0)):
        b.add_sine_voltage_source(name.upper(), name, "gnd", 0.0, amp, 30.0, ph)
        b.add_resistor("R" + name, name, "gnd", 1e3)
    ch = p.MixedDomainBlockChain()
    mras = p.FluxMRASObserver(**_MOTOR, filter_adaptive_model=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ch.add("mras", mras,
               inputs=dict(v_alpha="node:va", v_beta="node:vb",
                           i_alpha="node:ia", i_beta="node:ib", dt="dt"),
               output=("w_hat", "psi_a", "psi_b"),
               **(dict(rate=p.Rate(1e-5)) if rate else {}))
    ch.record_channel("w_hat")
    # With a Rate; a chain with no Rate resumes exactly too
    # (test_a_chain_without_a_rate_resumes_exactly).
    return b, ch, mras, (ch.make_step_observer(b) if rate
                         else ch.make_step_observer(b, dt=1e-5))


def _run(made, t_end, **kw):
    b, _ch, _m, obs = made
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end, dt=1e-5, step_observer=obs, **kw)


@pytest.mark.parametrize("rate", [True, False])
def test_resumed_run_with_the_mras_filter_is_the_uninterrupted_run(rate):
    full = _build(rate)
    _run(full, 0.04)
    first = _build(rate)
    snap = pickle.loads(pickle.dumps(_run(first, 0.0213).final_snapshot))
    assert first[2]._psi_f_alpha != 0.0    # the filter state is live at the split
    second = _build(rate)
    _run(second, 0.04, resume_from=snap)
    wf = full[1]._cxx_chain.get_channel_history("w_hat")
    ws = second[1]._cxx_chain.get_channel_history("w_hat")
    assert ws.tobytes() == wf.tobytes()
    assert (second[2]._psi_f_alpha, second[2]._psi_f_beta) == (
        full[2]._psi_f_alpha, full[2]._psi_f_beta)


def test_periodic_steady_state_refuses_the_mras_block_by_name():
    b, _ch, _m, obs = _build()
    with pytest.raises(p.UnsupportedError) as ei:
        p.periodic_steady_state(b, period=1.0 / 30.0, engine="pwl", dt=1e-5,
                                step_observer=obs)
    assert ei.value.feature == "hidden_controller_state"
    assert "FluxMRASObserver" in str(ei.value)


def test_yaml_mras_filter_state_is_in_the_saved_chain_state():
    rc = ("circuit:\n  devices:\n"
          "    - {type: resistor, name: R1, from: a, to: gnd, R: 1.0}\n")
    spec = "\n".join(["- type: flux_mras_observer"]
                     + [f"  {k}: {v}" for k, v in _MOTOR.items()]
                     + ["  filter_adaptive_model: true",
                        "  omega_hat_channel: w"])
    chain = p.wire_chain_from_yaml(p.load_yaml_string(rc), spec)
    dt, w = 1e-4, 2 * math.pi * 30.0
    obs = chain.make_step_observer(dt)

    def step(k):
        th = w * k * dt
        for n, val in (("v_alpha", 100 * math.cos(th)), ("v_beta", 100 * math.sin(th)),
                       ("i_alpha", 7 * math.cos(th - 0.5)),
                       ("i_beta", 7 * math.sin(th - 0.5))):
            chain.set_channel(n, val)
        obs(k * dt, np.zeros(1))
        return chain.get_channel("w")

    for k in range(500):
        step(k)
    saved = chain.save_state()
    a = [step(k) for k in range(500, 900)]
    chain.restore_state(saved)
    assert [step(k) for k in range(500, 900)] == a
