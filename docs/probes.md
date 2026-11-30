# Probes

A probe is a reading named the way the result accessors are typed.
Index a result by one to get it at every stored sample:

```python
res = pulsim.simulate(b, t_end=2e-4, dt=1e-7, switch_fn=sf)
res["v(out)"]        # node voltage            (= res.v("out"))
res["v(sw,out)"]     # voltage difference      (= res.v("sw") - res.v("out"))
res["i(L1)"]         # device current          (= res.i("L1"))
res["i(R1.to)"]      # current INTO the device at its `to` terminal
res["p(D1)"]         # absorbed power v(from, to) * i(into from)
res["S1.on"]         # 1.0 / 0.0: the mode the solver stamped (recorded mask)
res["C1.power"]      # a channel of a recorded device trace (res.device_output)
```

Every name is resolved by the kernel (`record::ProbeSet`) onto a reading
it already has: a solved branch unknown (inductor, transformer winding,
voltage-source family, branch-form switch), the law the solver stamped
(resistor, PWL switch / diode under each row's mode, current sources,
VCCS, CCCS, gyrator) or a static Newton device's law. `res.i` takes the
same readings, so `res["i(X)"]` and `res.i("X")` are equal bit for bit.

Two errors:

- An unknown node, device, pin or channel, or a name outside the
  grammar, raises `NetlistError` naming the probe and the nearest valid
  names (`no device "RL1"; nearest: RL`).
- A reading the run did not record raises `UnsupportedError` naming what
  to declare. A capacitor's current and power are the companion current
  the integrator committed, recorded only when the run names it:
  `simulate(..., record_currents=["C1"])` (pwl and trbdf2).

`S1.on` is the recorded bit of every row, an unsolved one included (a
seeded `initial_state` row: `res.switch_states_unsolved`), whereas a
switched branch's current and power there hold the next solved row.

Pins are `from` and `to` (the first and second terminal of the branch).
A current source, VCCS or CCCS reads `res.i` OUT of its `n_pos`
terminal, so its `i(I1.from)` is `-res.i("I1")`. A gyrator's (and a
winding's) two ports are read with `res.i(name, port=1|2)`; its `p(G)` is
the sum over both ports (zero to round-off: it is lossless). A
`power_mosfet` composite reads `i(M)` (its drain) and refuses pin forms.

`res[...]` returns a plain NumPy array; on a variable-step grid average it
with `res.avg(probe)` (time-weighted), not `.mean()`.
