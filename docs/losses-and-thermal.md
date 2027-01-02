# Losses & junction temperature

Pulsim ships a **PSIM-equivalent loss panel** that walks every relevant
branch of a simulation result and returns per-device dissipation
metrics, plus a Foster-network helper that pipes those losses through a
datasheet thermal impedance to produce `T_j(t)`. The whole pipeline is
post-hoc — you run the electrical simulation once with the kernel, then
call two pure-Python helpers on the result.

> **TL;DR**
>
> ```python
> res = p.simulate(b, t_end=..., dt=..., switch_fn=pwm)
> loss = p.device_loss_summary(b, res, switch_fn=pwm,
>                                switch_specs={...},
>                                diode_specs={...},
>                                core_loss_specs={...})
> therm = p.device_thermal_summary(b, res,
>                                    thermal_specs={
>                                      "M1": {"stages": [FosterStage(...), ...],
>                                             "T_ambient_C": 40.0},
>                                    },
>                                    # same loss kwargs forwarded:
>                                    switch_fn=pwm,
>                                    switch_specs={...},
>                                    diode_specs={...})
> ```

## What you get per device

`device_loss_summary` returns a list with one dict per branch it
recognises. Common fields:

| Field | Type | Where it appears |
|---|---|---|
| `branch_id`, `kind`, `name` | int / str / str | every device |
| `i_avg`, `i_rms`, `i_peak` | float | every device |
| `t_i_peak` | float [s] | every device: the instant of `i_peak` |
| `P_avg`, `E_total` | float | resistor / diode / switch |
| `duty_conducting` | float ∈ [0, 1] | diode |
| `duty_closed` | float ∈ [0, 1] | switch |
| `t_window_start`, `t_window_end` | float [s] | every device |

A Shockley diode (`add_shockley_diode`, kind `shockley_diode`) gets
`i_avg`, `i_rms`, `i_peak`, `P_avg` and `E_total` from the kernel's
exponential law at the recorded `v_D` (the parameters are kept on the
builder when the diode is added); `result.i()` returns the same current.
Against a 1 mOhm sense resistor in series it agrees to 3e-12 A.

**A peak is taken over the stored rows AND the event limits.** A row
stored at an event is its left limit; when the right limit is larger (a
diode turning on into the DC-link capacitor) that right limit is the
peak, so `i_peak` can exceed the largest stored row. On a 325 V bridge
rectifier with `engine='exact'`, `BR__D1` reports `i_peak = 466.66420 A`
at `t_i_peak = 1.37117804e-05 s`, an event instant, while with
`output_rtol=0` the largest stored row of `res.i("BR__D1")` is 254 A
(the default output rule also stores the flow 2 ps after the event: 466.7 A). The value is attained:
`pulsim.with_event_limits(res)` holds it one ulp after `t_i_peak`. On
`engine='trbdf2'` the peak of a resistor, diode or switch also reads the
right limits stored at diode events, which start no step (see below):
on the V_th = 0.7 bridge, `BR__D2` read 462.28 A from the rows and now
reads 466.665 A, the value `with_event_limits` holds (the exact engine:
466.664 A; 466.656 A before the right limit was the state at the instant,
[Unreleased]). On a 325 V three-phase bridge the change was 169.44 → 175.009 A
(the exact engine: 175.000 A; 175.007 A when the right limit was the probe
h_p past the turn-on). An inductor's `B_peak` carries `t_B_peak`,
taken over its stored rows only.

### Steady state: `t_from` / `t_to`

Every figure covers the whole run, start-up included, unless you pass a
window in seconds (both `device_loss_summary` and
`device_thermal_summary`):

```python
rows = p.device_loss_summary(b, res, conduction_specs=cond, t_from=0.08)
```

On a 230 V bridge rectifier (0.1 Ω, 470 µF ‖ 1 kΩ, `t_end = 0.1` s) a
diode's `V_f0 = 0.7, r_on = 0.02` conduction loss is 2.338 W over the
run and 0.1359 W over 80–100 ms. A bound inside a step cuts that step's
own model: the line of its current and, on a step that flips a switch or
diode, the trapezoid of its end powers. Adjacent windows therefore add
up to rounding wherever the cuts fall, a bound inside a flip step reads
like either end of it, and a variable-step grid gives the same answer
as a fine fixed one. Gate edges
and diode turn-offs are found on the whole run and count when their step
starts inside the window. The thermal summary still runs the Foster
network from t = 0 (`T_j_trace` covers the run); its averages and peaks
cover the window, and the constant switching offset is the window's
`P_sw_avg`.

Switch and diode states are not inferred. Every engine records, with
each stored sample, the switch / diode mask it **stamped** for the solve
that produced it (`result.switch_states`, one bool column per
`builder.switch_index_of(name)`), so a switched branch's current is
exactly `(g_on if closed else g_off) · v` (for an ON PWL diode with a
forward drop, `g_on · (v − V_f)`). A PWL diode needs this: its ON
state is `V_f + i/g_on`, so a diode carrying 48 A at `g_on = 1e3`
sits at `V_f` + 48 mV — inside `V_f < v_D < V_th`, where the voltage
alone cannot say whether it conducts. Its loss is `V_f·i + i²/g_on`, so
`P_avg` already contains the drop: a `conduction_specs` `V_f0` for the
same diode is a separate estimate, not an addition. The gated PWL
devices (`add_igbt(reverse_blocking=True)`, `add_gto`, `add_thyristor`,
`add_triac`) are diode rows with the same law: an IGBT's conduction loss
is `V_ce0·I_avg + R_on·I_rms²` (10 A DC at `V_ce0 = 0.9 V`,
`R_on = 10 mΩ`: 10.0 W; the bidirectional switch read 1.0 W). `switch_fn=` is only needed for a result built
without the record (it is then re-evaluated, with a warning). Duties are
time-weighted per step, so a variable-step grid does not bias them.

Row `k` of the record is the mask in force over the step
`(t[k-1], t[k]]`, and the sample's state is the solve under it. At a
commutation the stored sample is therefore the state just BEFORE the
switch flips (a TR-BDF2 landing, a DSED event), and the new mode appears
from the next sample on. A sample 0 seeded with `initial_state` was not
solved in the run (`result.switch_states_unsolved`): its recorded bits
are the mask carried in, which say nothing about the solve that produced
its state, so a switched branch has no defined current there.
`result.i()` returns the first solved sample's value for a switch or
diode on that row (a real current one step late, never a guessed
`g_on·V`; every `i0=` / `c0=` run has such a row), and the loss
and thermal summaries start at the first solved sample (one step less
than the run on a fixed grid; every entry's `t_window_start` is then
`t[1]`, and an energy or charge total leaves out `[t[0], t[1]]`). A `resume_from` sample 0 is the previous
run's last sample and records the mask it was solved under
(`SolverSnapshot.stamped_mask`); it is flagged only when the snapshot
lacks that field (hand-built, or pickled before it existed).

Time integrals (`i_avg`, `i_rms`, `P_avg`, `E_total`, the conduction
model, the forward charge of a recovery) integrate each step as the line
from its START to its end sample, exactly: `h·(a + c)/2` for a current,
`h·(a² + a·c + c²)/3` for a square. The start of a step is the sample
before it, except at a DSED event: the stored sample is the left limit
there, and `engine='dsed'` also stores the right limit the next step
starts from (`result.right_limit_index` / `right_limit_states` /
`right_limit_switch_states`). Without it a freewheel diode's turn-on
jump was drawn as a ramp over the whole next step, and a DCM boost
diode's `i_avg` read 0.0234 A against 0.0535 A (−56 %), with no warning.
The same right limit gives a switch's `E_on` its current AT the edge.
Integrating `np.trapezoid(result.i(name), result.times)` yourself on a
DSED result keeps that error (first order in the step); read the summary,
or start each step from the right limit. A step whose two ends carry
different conductances (a fixed-step commutation step, which has no
stored right limit) keeps the trapezoid of its two end powers. So does
the step after a TR-BDF2 diode event: that engine stores the event's
right limit for the trace (`pulsim.with_event_limits`, `res.at`), but the loss,
thermal and diode-state readers keep starting the step from its stored
row. Started from the right limit, `diode_bridge_rectifier`'s D1 `P_avg`
moved from 2.2e-5 to 7.6e-5 relative to the exact engine at its defaults (re-measured with the right limit at the instant, [Unreleased]: unchanged). Right limits stored at TR-BDF2 gate edges
are still used as step starts. The peaks (`i_peak`, `t_i_peak`) are the one
exception: they read the diode-event right limits too.

!!! warning "A plain trapezoid over the stored rows reads a jump as a ramp"
    Every engine stores the LEFT limit at an event, so averaging or
    integrating `res.states` / `res.i(...)` / `res.v(...)` with a plain
    trapezoid across an event draws the jump as a ramp to the next stored
    row. Measured on a bridge rectifier's window-average diode current:
    −0.21 % on `engine='exact'` with the output rule off (`output_rtol=0`;
    below 1e-8 with it), +0.18 % on the fixed engine at `dt` = 1 µs. The right
    ways are the recorders, `device_loss_summary`, or
    `pulsim.time_average(res, "i(D1)")` / `pulsim.time_rms(res, "i(Q1)")`
    (`res.avg` / `res.rms`): they start each step where the engine did,
    including the restart rule's quadrature starts. A trapezoid over
    `pulsim.with_event_limits(res)` (the trajectory) agrees with them on a
    mean or a charge without the restart rule. With the rule it reads +3.25e-4 on a bridge's
    diode charge at `dt` = 1 µs, and +10.5 % / +15.4 % on a snubbed boost's
    diode charge (100 nF / 1 nF across the diode: the 700 A right limit at
    turn-on collapses inside the step; see [Solvers](solvers.md)). Use the
    view for plots and peaks, not for integrals.

With `store_every > 1` a recorded row is the mask of the LAST solve
before the sample, not of the whole stored interval, so duties and
integrals alias on a decimated grid (a buck switch's duty read 0.554
instead of 0.500 at `store_every = 67`). Keep `store_every = 1` for loss
work.

PSIM-style datasheet annotations add:

| Field | Source |
|---|---|
| `E_sw_total`, `P_sw_avg`, `n_turn_off_events`, `n_turn_off_events_dropped`, `E_sw_dropped`, `n_turn_off_events_capped`, `n_turn_off_events_unresolved`, `f_sw_estimate`, `t_rr` | diode + `diode_specs` |
| `n_possible_chatter_gaps` | every diode (see below) |
| `t_window_start`, `t_window_end` | every entry: the window the statistics were taken over |
| `E_sw_on_total`, `E_sw_off_total`, `n_turn_on_events` | switch + `switch_specs` |
| `P_core_avg`, `E_core_total`, `B_peak` | inductor + `core_loss_specs` |

## Resistor

`P_avg = v_R² / R` reconstructed from node voltages. Zero new kwargs.

```python
import pulsim as p
b = p.CircuitBuilder(); b.add_voltage_source("V", "vout", "gnd", 12.0)
b.add_resistor("R_load", "vout", "gnd", 4.0)
res = p.simulate(b, t_end=1e-3, dt=1e-5)
loss = p.device_loss_summary(b, res)
print(next(e for e in loss if e["name"] == "R_load")["P_avg"])
```

## Capacitor ESR, inductor DCR and AC-resistance ladder

`b.add_capacitor(..., esr=)` and `b.add_inductor(..., esr=)` add a series
resistor named `{name}.esr`; its row in `device_loss_summary` is the
`i²·esr` loss (1 A rms through 50 mΩ: 50.000 mW). An inductor built with
`rac=p.passives.fit_rac_ladder(f, R_ac, L=...)` dissipates in `{name}.esr`
(`R_dc`) and the cell resistors `{name}.rac_r{k}`, so every harmonic of
the current is charged at its own `R_ac`: 1 A peak at 1 kHz plus 1 A
peak at 100 kHz through `R_dc` = 10 mΩ and one 90 mΩ ∥ 143.24 nH cell
dissipates 32.50 mW. ESR is one number: read it at the switching
frequency.

## Switch — PSIM-style E_on / E_off

```python
import pulsim as p
b = p.CircuitBuilder(); b.add_voltage_source("Vin", "vin", "gnd", 48.0); b.add_resistor("RL", "vin", "ds", 4.8)
b.add_switch("M1", "ds", "gnd", g_on=1e3, g_off=1e-9)
pwm = p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("M1"), b.graph.num_switches)
res = p.simulate(b, t_end=1e-4, dt=1e-8, switch_fn=pwm)

switch_specs = {"M1": {
    "E_on_ref":  120e-6,    # 120 µJ from datasheet
    "E_off_ref": 180e-6,
    "V_ref":     48.0,      # datasheet test condition
    "I_ref":     10.0,
}}
loss = p.device_loss_summary(b, res, switch_fn=pwm,
                                switch_specs=switch_specs)
```

Pulsim detects turn-on / turn-off edges from your `switch_fn` mask and
scales the datasheet energy linearly by the actual blocking voltage and
load current at each edge:

```
E_on_event  = E_on_ref · (|V_blocking| / V_ref) · (|I_load| / I_ref)
E_off_event = E_off_ref · ...
```

Edges are transitions of the switch's recorded trace, so a switch that is already on at
`t = 0` has no turn-on there. A window that starts with the gate on holds N − 1 turn-ons and
N turn-offs over N periods, and `P_sw_avg` is one turn-on short of the periodic average:
a 100 V / 10 Ω switch at 10 kHz, D = 0.5, `E_on_ref = E_off_ref = 1 mJ` at 100 V / 10 A,
pwl `dt = 1 µs`, reads 99 / 100 edges and 19.898 W over `[0, 100 T]` (periodic: 20 W). For
the periodic value, take a window of whole periods that starts just before an edge:

```python
import pulsim as p
T, dt = 1e-4, 1e-6                       # 10 kHz, pwl dt = 1 µs
b = p.CircuitBuilder(); b.add_voltage_source("Vin", "vin", "gnd", 100.0); b.add_resistor("RL", "vin", "ds", 10.0)
b.add_switch("M1", "ds", "gnd", g_on=1e3, g_off=1e-9)
pwm = p.make_pwm_switch_fn(1 / T, 0.5, b.switch_index_of("M1"), b.graph.num_switches)
switch_specs = {"M1": {"E_on_ref": 1e-3, "E_off_ref": 1e-3, "V_ref": 100.0, "I_ref": 10.0}}
res = p.simulate(b, t_end=101 * T, dt=dt, switch_fn=pwm)
loss = p.device_loss_summary(b, res, switch_fn=pwm, switch_specs=switch_specs,
                             t_from=T - dt / 2, t_to=101 * T - dt / 2)   # run to 101 T
```

which reads 100 / 100 edges and 19.998 W there.

Honest errors: `V_ref` or `I_ref` ≤ 0 → `ValueError`. Unknown name in
`switch_specs` → `KeyError`.

## Diode — Q_rr or E_rr_ref

Two equivalent entry points:

```python
# Raw recovery charge (hard-recovery diodes):
diode_specs = {"D1": {"Q_rr": 50e-9}}

# Datasheet energy + reference voltage (fast/soft recovery):
diode_specs = {"D1": {"E_rr_ref": 30e-6, "V_R_ref": 600.0}}

# Either form takes the recovery time (default 100 ns):
diode_specs = {"D1": {"Q_rr": 50e-9, "t_rr": 35e-9}}
```

A turn-off is the end of a conducting stretch of the diode's recorded
state, at `t_off` (the end of its last conducting step). Pulsim reads
the reverse voltage `V_R = max(−v_D, 0)` one recovery time later, at
`t_off + t_rr` — a physical instant, the same on every engine and step
size — and accumulates `E_rr = Q_rr · V_R` or
`E_rr = E_rr_ref · (V_R / V_R_ref)`. `v_D` is read from the blocking
samples paired into step midpoints, which cancels the fixed engine's
trapezoidal alternation around a node held only by `g_off`. A
hard-switched diode blocks its full voltage at once; a naturally
commutated one (a line rectifier, a DCM turn-off) recovers against the
little voltage that has built up after its current zero, so its `E_rr`
is small — as it is in hardware.

When the step that carries a turn-off is longer than `t_rr`, the grid
cannot show how `v_D` rose inside it and `E_rr` depends on the step size.
Those turn-offs are counted in `n_turn_off_events_unresolved` and a
`RuntimeWarning` names the diode. The exception is a FORCED turn-off
(another switch flips on the same step while the diode still carries
current) whose blocking voltage is flat after the step: the voltage
jumped at the turn-off, so the reading is the plateau. Use a step no
longer than `t_rr` around the turn-offs (`engine='pwl'` with
`dt <= t_rr`, or a smaller `dt_max`), or pass the datasheet `t_rr`.

Every recorded conduction stretch counts: turn-offs, `f_sw_estimate`,
`Q_F` and `E_rr` are read from the record as the solver stamped it.
That includes numerical chatter. The fixed engine produces it with
`discontinuity_restart=False` (the 2.x step; the restart rule, the default,
does not reflect the ON step: the boost below records 299 at `T/400`) on a
`V_th > 0` diode with a capacitor across it (or in a tight loop with
it): for `dt > 2·τ`, `τ = C·(1/g_on + R_loop)`, the trapezoidal rule
reflects each ON step from `+V_th` to about `−V_th`, the stamp drops to
OFF, and the circuit recharges the capacitor to `V_th` within a few
steps, over and over. A 100 kHz boost with 100 nF across D1 records 4580
turn-offs at `dt = T/400` (15887 at `T/2000`) instead of 299; a 100 µF
transformer rectifier (`τ = 0.5 µs`) records 360 instead of 5 at
`dt = 2 µs`, with gaps of 40 to 187 steps.
`n_possible_chatter_gaps` counts the gaps that look like it: the
reflected ON step lasts one step, so a gap counts when at least two of
the three runs around it (the conducting stretch before, the gap, the
stretch after) last at most 2 steps, and no step average of `v_D` in it
falls below `−2·V_th` (with a forward drop, `v_D − V_f` against
`−2·(V_on − V_f)`). The gap length is not used: chatter gaps measured
1 to 237 steps, and real short blocking intervals are as short (a
100 kHz pulsed charger blocking 0.5 V: 5 steps at 1 µs, between
conducting stretches of 5 steps, not reported). On the fixed-step engine
a `RuntimeWarning` fires when they are at least half the turn-offs and
cover 1 % or more of the conducting time; it says the gaps MAY be
chatter and that, if they are, `n_turn_off_events`, `f_sw_estimate` and
`E_sw_total` are inflated. A smaller `dt` removes the chatter only once it is about
`2·τ` or less (a 1000 µF rectifier capacitor, `τ = 5 µs`: chatter at
`dt >= 16 µs`, none at `<= 12 µs`); for a snubber directly across the
diode `τ = C/g_on` is 1 ns per µF at `g_on = 1e3`, out of reach, and a
smaller `dt` multiplies the gaps. To check, compare with
`engine='trbdf2'` (or `engine='auto'` without `dt`; with `dt` it runs
the fixed-step engine), which does not reflect this mode, and treat a
disagreement as unresolved rather than taking either as the reference:
TR-BDF2 has had errors of its own on a stiff snubbed circuit (that same
boost ended at 27.6 V on 2.0's `'auto'` against 54.5 V on `'pwl'` at
`T/400` and `T/4000`; 3.0 reads 54.48 V on both).

Two guards keep immaterial conduction out, and both are reported:

* a stretch whose forward charge `Q_F` is below `1e-3` of the recovery
  charge the spec asks for (`Q_rr` or `E_rr_ref / V_R_ref`) is not a
  recovery
  (`n_turn_off_events_dropped`; excluded from `n_turn_off_events`,
  `f_sw_estimate` and the total) — the fixed engine's trapezoidal stiff
  mode can turn a reverse-biased diode ON for single ~µA steps. With the
  cap below, a dropped stretch could add at most 1e-3 of one event's
  energy; `E_sw_dropped` reports what they would add together, and a
  `RuntimeWarning` fires if that exceeds 1 % of `E_sw_total`. The test
  is the stretch's own charge, not the run's peak current: a 4 kA
  start-up inrush made the old `1e-3 · i_peak` rule drop all 237 light-
  load recoveries of a boost (each above `Q_rr`), `E_sw` 4.9× and
  `f_sw_estimate` 5× low. An `E_rr_curve` is judged on its own current
  axis instead: a stretch whose peak forward current is below `1e-3` of
  the curve's smallest tabulated positive current is dropped. (E_rr is
  read off the same axis, at the current the diode carries when it is
  cut off; the charge a curve asks for scales with that current, so a
  curve through the origin would have asked a 36 µA chatter blip for
  1e-12 C and counted all of them.) A spec without any recovery (counts
  only) judges the peak forward current against `1e-3` of the median
  peak of the stretches that reach `1e-3` of the run's peak current;
* no event recovers more than its own forward charge: `E_rr` is capped
  at `Q_F · V_R` (`n_turn_off_events_capped`). Capped events usually
  are one-step re-conductions from a ringing the grid does not resolve
  (a snubber faster than `dt`), which also inflate `n_turn_off_events`
  and `f_sw_estimate`, so a `RuntimeWarning` reports them.

The `SwitchedDiode` kernel model has no physical recovery charge — this
is a datasheet annotation pass, matching the LTspice "ideal-diode-with-Qrr"
option and the PSIM diode loss panel.

## Magnetic core loss

```python
core_loss_specs = {"L1": {
    "material": "N87",       # built-in catalogue (or CoreMaterial obj)
    "N_turns":  20,
    "A_core":   1.0e-4,      # m²
    "V_core":   5.0e-6,      # m³
    "use_igse": True,        # default; falls back to Steinmetz if trace
                              #   is shorter than one period
}}
```

Internally:

1. Reconstruct `B(t) = L · i(t) / (N · A_core)` from the kernel state
   trace.
2. Apply iGSE (Venkatachalam 2002) or classic Steinmetz at the
   FFT-estimated dominant frequency.
3. Multiply by `V_core` to get watts.

Inline `{"K": ..., "alpha": ..., "beta": ...}` is accepted in place of
`material`. Non-positive `N_turns` / `A_core` / `V_core` → `ValueError`
(no silent zeros).

### In-loop core loss in a magnetic network

The Steinmetz / iGSE estimate above runs after the transient: it reads
`B(t)` from the trace and never changes the circuit. In a magnetic
network (tutorial 09), `b.add_magnetic_resistance(name, a, b, R_m)`
between two magnetic nodes dissipates `R_m·(dΦ/dt)²` inside the solve,
so the loss damps the circuit. It is classical eddy loss
(`P ∝ f²·B²`); `device_loss_summary` lists it with
`kind="magnetic_resistance"`, `category="core_loss"` and its `R_m`.
`b.add_excess_loss(name, a, b, c, eps)` adds Bertotti's excess loss,
`F = c·u/(u² + eps²)^¼` for the flux rate `u` (`P ∝ (f·B)^1.5`); it is
listed with `kind="excess_loss"`, `category="core_loss"`, `c` and `eps`.
Under a sine flux rate of amplitude `Û` its loss is
`c·Û^1.5·0.556418` (the mean of `|cos|^1.5`) less `(3/4)·(eps/Û)²` of
it: `eps ≤ 1.15e-3·Û` keeps it within 1e-6. It does not feed a thermal
node: the kernel's loss port belongs to switching devices (a junction);
a core temperature is not modelled.

| | Steinmetz / iGSE (post-hoc) | magnetic elements (in loop) |
|---|---|---|
| frequency law | `f^α·B^β`, fitted | eddy `f²·B²`, excess `(f·B)^1.5`, JA loop |
| changes the waveform | no | yes |
| hysteresis, excess loss | inside the fit | `add_hysteretic_permeance`, `add_excess_loss` |

`R_m` is fitted to a loss figure, not predicted; neither model is
validated against measurement here.

## Junction temperature — `device_thermal_summary`

Same kwargs as `device_loss_summary`, plus per-device Foster networks:

```python
foster_M1 = [
    p.FosterStage(R_th_K_per_W=0.30, tau_s=2e-3),   # die-to-case
    p.FosterStage(R_th_K_per_W=1.20, tau_s=80e-3),  # case-to-heatsink
]

therm = p.device_thermal_summary(
    b, res,
    thermal_specs={
        "M1": {"stages": foster_M1, "T_ambient_C": 40.0},
        "D1": {"stages": [p.FosterStage(R_th_K_per_W=2.0,
                                            tau_s=1e-3)]},
    },
    T_ambient_C=25.0,        # fallback default
    # everything below is forwarded into device_loss_summary:
    switch_fn=pwm,
    switch_specs=switch_specs,
    diode_specs=diode_specs,
    core_loss_specs=core_loss_specs,
)
```

Per-device output:

| Field | Meaning |
|---|---|
| `P_cond_avg` | Average conduction loss (W) |
| `P_sw_avg` | PSIM-style switching loss (W) — constant offset over the run |
| `P_core_avg` | Steinmetz / iGSE core loss (inductor only) |
| `P_total_avg` | `P_cond_avg + P_sw_avg + P_core_avg` |
| `T_j_trace` | `np.ndarray` — full `T_j(t)` (°C): one value per `result.times` sample on `engine='pwl'` and `'dsed'` (DSED computes it with the step-start (right-limit) power inserted, so it agrees with `P_cond_avg`, and samples it back for every device), on a uniform resample of the run on `'trbdf2'` / `'auto'` |
| `T_j_avg`, `T_j_peak` | scalars (°C); `T_j_avg` is a time average, on a variable grid over a linear resample of the power (−0.50 K of a 182 K rise on a DSED boost, +0.83 K on `'auto'`, against the exact single-stage value) |
| `T_ambient_C` | from spec or top-level default |
| `R_th_total` | `Σ R_th_i` over the Foster stages (K/W) |
| `t_window_start`, `t_window_end` | the window the network ran over (from the first solved sample) |

The switching-loss and core-loss contributions are layered on the
conduction trace as a **constant offset** (thermal time constants ≫
nanosecond switching transitions, so the impulse energy is smeared
across the cycle — standard PSIM convention).

## Event losses and T_j on the periodic orbit (design evaluator)

On the exact steady-state route (`pulsim.design.Evaluator`,
`steady=SteadySpec(method="pss")`, engine `dsed`) the loss tables are
read at every commutation of the steady period, from the period map's
left and right limits at the event, by one rule:

| Event | Blocking voltage | Current | Temperature |
|---|---|---|---|
| turn-on | `|v(x⁻)|`, before | `|i(x⁺)|`, after | `T_j` |
| turn-off | `|v(x⁺)|`, after | `|i(x⁻)|`, before | `T_j` |

* Switches: `switch_specs={"Q1": {"E_on_table": LossTable, "E_off_table":
  LossTable, "Tj": 125}}`. On a three-phase SPWM inverter (10 kHz, 1 µs
  dead time, 600 V, 200 edges each way per 20 ms period) the kernel's
  `E_on` / `E_off` equal `device_loss_summary`'s on a settled `dsed`
  period within 1.8e-13 (test, tolerance 1e-9).
* Diodes: `switch_specs={"D1": {"E_off_table": LossTable, "Tj": 125}}`
  is the recovery energy, read at each turn-off by the turn-off row
  (`v` after, `i` before); it is the record's `recovery` loss. Its count
  equals the diode's turn-off count in the period. This is the exact
  route only: `device_loss_summary` refuses a diode in `switch_specs` by
  name (it used to ignore it) and takes recovery through `diode_specs`.
* The junction: `ThermalSpec(r_th={"Q1": 2.5}, t_amb=40)` on this
  route defaults to `mode="kernel"`: the orbit is fixed, `P(T_j)` is the
  device's fixed loss plus its table energies over the period, and
  `T_j = t_amb + r_th P(T_j)` is solved in C++ segment by segment
  between the tables' `T_j` knots (exact where the tables are linear;
  residual below 1e-9 K, `counters["thermal_residual"]`). It is the
  smallest root above `t_amb`, where the physical iteration settles; no
  root (`r_th dP/dT_j >= 1`) is `infeasible` / `thermal_runaway`, with
  the slope in the reason. `mode="fixed_point"` keeps the damped loop
  (and `loss_at=`, `temperature_dependent=`); on the buck example's best
  design (SYN-B, 60.5 kHz, r_th 3 K/W) `T_j(Q1)` is 43.27175 °C against
  43.27162 °C, 1.3e-4 K apart (test: 0.1 K).
* Conduction: by default the circuit's own dissipation (the closed-form
  period integrals). `ThermalSpec(conduction={"Q1": {"i": [...], "tj":
  [...], "v_on": [[...]]}})` heats the junction with `V_on(|i|, T_j)·|i|`
  over the on-state current instead, in closed form when the table is
  linear in `i` (one or two current knots; more knots, a current that
  changes sign, or a table clamped at 0 in range are refused by name).
  It is reported as `p_cond_table.<device>`; the record's `conduction`
  loss stays the circuit's, so the energy balance still closes.

The tables in the tests and the examples are SYNTHETIC, as are the parts
Pulsim ships (`allow_synthetic=True`); they illustrate the reading, not
a device. Not covered: the event energy is not drawn from the circuit
(the PWL switch is ideal, as in PLECS), and `T_j` does not feed back
into the electrical solution in kernel mode.

## Event losses inside the transient (`set_device_losses`)

The summaries above are post-hoc: the run ends, then the tables are
read. `CircuitBuilder.set_device_losses` reads them inside the time loop
of `engine="pwl"` and deposits the heat into a node of a thermal network
built in the same circuit (°C is a node voltage, W a current):

```python
b.add_voltage_source("Vamb", "amb", "gnd", 40.0)      # ambient, °C
b.add_resistor("Rth", "tj", "amb", 1.0)               # K/W
b.add_capacitor("Cth", "tj", "amb", 0.01)             # J/K
b.set_device_losses("Q1", junction="tj",              # closed loop
                    E_on=LossTable(...), E_off=LossTable(...),
                    V_on=ConductionTable(...), conduction="table")
res = p.simulate(b, 0.1, dt=1e-6, switch_fn=pwm)
res.v("tj")                    # junction temperature, °C
res.loss_events("Q1")          # t, kind, v, i, Tj, E (structured array)
res.device_energy("Q1")        # E_on, E_off, E_cond_electrical, E_cond_table, n_on, n_off
```

* Temperature: `junction="tj"` reads the tables at the junction node's
  temperature before each event and heats that node (closed loop);
  `Tj=125` reads at a fixed temperature, and with `heat_node="tj"` still
  heats that node (open loop), without it only records.
* Reading rule: the table on the left of "Event losses on the periodic
  orbit" below, the same function (`thermal::commutation_point`) on both
  routes. On `pwl`, `x⁻` / `x⁺` are the samples before and after the
  step that changed the mask, the samples `device_loss_summary` reads:
  on a three-phase VSI at `Tj = 125` the kernel's `E_on` / `E_off` per
  switch equal `device_loss_summary(switch_specs=...)` within 1e-9.
  A diode's `E_off` is its recovery, read at each natural turn-off.
* Deposition: the heat of a step is a rectangular power over the next
  step; the trapezoid rule's capacitor history passes half of it on, so
  the network receives it over two steps (h/2 + h/2), exactly in sum
  while every step is trapezoidal (`discontinuity_restart=False`). A
  backward-Euler / SDIRK step (the restart rule, the default, or a
  commutation split) keeps no capacitor current, so it injects
  `(2/3)·(E/h + S/2)` in place of `E/h` (`S` the power the last step
  left in the capacitors' current; a split step's trapezoidal first
  piece enters the same balance): the network then receives the booked
  heat however restart and trapezoidal steps are chained, the heat of
  an edge spread over the restart window and the step after it. Since
  [Unreleased]; before, up to half a step's heat was lost or delivered
  twice at each switch between step kinds (tutorial 11 at `dt` = 1 µs:
  0.114 W of 30.69 W short, the junction 0.13 K low). Measured: the
  10 kHz chopper of the tests (20 ms, 1200 restart steps) matches
  `heat_injected` within 3.7e-10 (2.5e-13 without restarts); tutorial
  11's network intake matches the booked heat less `heat_pending`
  within 1.0e-8 at 1 µs and 4.6e-10 at 0.2 µs. A restart step's stored
  sample of a heat current (the ambient source's branch current, for
  instance) reads that delivery power, not the step's booked power.
  Ten 1 mJ events into 0.01 J/K with no leak raise the junction
  1.000 K (1e-6). `res.heat_injected + res.heat_pending` equals the
  recorded event and conduction energy within 1e-12 (the last step's
  heat is still pending when the run ends).
* Conduction: `conduction="electrical"` (default) heats with the device's
  own electrical dissipation per step, as `device_loss_summary` reads it
  (energy balance closes); `"table"` with `V_on(|i|, T_j)·|i|` over the
  on-state ends of the step, trapezoidal. Both are reported.
* `engine="trbdf2"` runs the same tracker: conduction with the
  integrator's stage quadrature (TR-BDF2 weights `(w, w, d)` at
  `(0, γh, h)`, SDIRK `(1-γs, γs)`, trapezoid on landings and probes), a
  commutation from the engine's left and right limits at the landed
  instant (the same reading rule and table call as `pwl`). Conduction heat
  is a power over the next step, consumed in proportion to the committed
  length (a landing keeps the rest owed). A commutation's energy is an
  impulse at the next step's start, the edge instant: the junction's
  capacitors jump by their share of it (as on `dsed`), so it does not
  depend on how long the step after the edge is. Delivered over that step,
  a 2.65e-7 s or a 7e-11 s step (decided at round-off) left T_j 5e-4 K
  apart at rtol 1e-8; now T_j reads within 2e-6 K of `dsed`. A deposit
  node whose capacitors reach a switch, a diode, or (through a resistor) a
  node that is neither fixed nor in that capacitor network, such as a Cauer
  ladder's second stage, still takes the energy as a power over the next
  step.
* Impulsive re-initialisation (an ideal switch closing a capacitor loop,
  opening a cut-set): the record's `dW` is booked to the device it names
  (`cause`) as `device_energy(...)["E_impulse"]` and heats its junction;
  that step's conduction is its end power only, as `device_loss_summary`
  reads the pulse step.
* A switch turning on across its charged C_oss (a capacitor with no
  resistance of its own): on `pwl` with `discontinuity_restart=False` the
  discharge collapses inside one step and its ½·C·v² is booked nowhere
  (numerical damping; one edge at dt 1e-8: 3.3e-8 J of 7.98e-7 J). With
  the restart rule (the default since 3.0, with or without the commutation
  split) the turn-on is a `capacitor_loop` record caused by the switch and its `dW`
  is booked as `E_impulse` (1 nF at 48 V: 1.1520e-6 J for ½·C·v² =
  1.1522e-6 J; the nonlinear C_oss 7.7634e-7 J for E_oss 7.7649e-7 J), so
  the switch's heat agrees with `trbdf2` (3.94127e-3 J against 3.94121e-3
  J). `device_loss_summary` reports it as `E_impulse_total` beside
  `E_total`. `engine="trbdf2"` resolves the discharge in its steps (the
  booked energy converges as `rtol` tightens: +5.8e-4 / +2.1e-4 / +1.2e-5
  at the defaults / 1e-6 / 1e-8 for a linear 1 nF C_oss).
* A resumed run (`resume_from=`) continues the tracker: the heat in flight,
  the ledgers and the events travel in the snapshot (pickle field 17).
* Refusals by name (`UnsupportedError` / `ValueError`, naming the
  device): `dsed` / `exact`, `bdf1`, and `auto` when it resolves to
  `dsed`, refuse a circuit with a loss port; an unknown device, a device that is not a PWL switch or
  diode, both or neither of `junction` / `Tj`, `conduction="table"`
  without `V_on`, and a deposit node without a capacitor on it.
* YAML: a `losses:` block on a `switch`, `diode`, `mosfet`,
  `mosfet_with_body_diode` or `igbt` (`junction`, `Tj`, `heat_node`,
  `e_on`, `e_off`, `v_on`, `conduction`; unknown keys refused).
* Parts: `part.attach_losses(b, "Q1", T_amb=40)` builds the part's
  Foster or Cauer chain from a node `Tj_Q1` and hands its tables over
  unreduced (a PLECS XML part through `lib.import_plecs_xml`); a
  synthetic part needs `allow_synthetic=True`.

Not covered: the event energy is not drawn from the circuit (the PWL
switch is ideal); `T_j` does not change `V_f` or `g_on` unless
`electrical_feedback=True` (below); a device that
flips twice inside one outer step (a commutation split) records no
event, since only the step's end masks are compared; a thermal
capacitor to ground starts at 0 °C from a zero initial state, and the
first events read that (tie the capacitors to the ambient node, as
above, or start from a DC operating point).

### Electrical-thermal feedback (`electrical_feedback=True`)

By default the junction temperature changes the *heat* a device books
but not its electrical behaviour: the device keeps the `(V_f, g_on)` it
was built with. Since 3.1.0 a device with an on-state table can follow
its temperature.

| Keyword | Default | Meaning |
|---|---|---|
| `electrical_feedback` | `False` | re-fit the on-state from `V_on` as `T_j` moves |
| `dT_refresh` | `5.0` (K) | how far `T_j` must move from the last fit before the next |

How it works:

- `T_ref` is the junction temperature at the first accepted step. Until
  `|T_j − T_ref| > dT_refresh`, the device runs on its built values.
- After each accepted step past that threshold, the kernel re-fits the
  on-state from `V_on` at the present `T_j`, sets `T_ref = T_j` and
  refactors. The next steps use the new values.
- A diode gets a least-squares line `V_f + |i|/g_on` over the table's
  positive currents. A switch has no `V_f`: it gets `g_on` only, from a
  line through the origin.
- Heat follows the refit device: with `conduction="electrical"` (the
  default) the heat is the device's own `v·i`.

Two paralleled switches with a positive temperature coefficient share
current by temperature with the feedback on (the hotter one takes less);
without it they split evenly:

```python
import pulsim as p

def build(feedback):
    b = p.CircuitBuilder()
    b.add_current_source("I", "a", "gnd", 20.0)          # 20 A shared by S1, S2
    b.add_resistor("Rs1", "a", "n1", 1e-3)
    b.add_switch("S1", "n1", "gnd", 10.0, 1e-9)          # g_on = 10 S
    b.add_resistor("Rs2", "a", "n2", 1e-3)
    b.add_switch("S2", "n2", "gnd", 10.0, 1e-9)
    b.add_voltage_source("Vamb", "amb", "gnd", 25.0)     # ambient, °C as volts
    b.add_resistor("Rth1", "tj1", "amb", 1.0)            # S1: 1 K/W
    b.add_capacitor("Cth1", "tj1", "amb", 5e-3)
    b.add_resistor("Rth2", "tj2", "amb", 5.0)            # S2: 5 K/W, runs hotter
    b.add_capacitor("Cth2", "tj2", "amb", 1e-3)
    # V_on(i, Tj): 0.1 Ohm at 25 °C, 0.2 Ohm at 125 °C (positive tempco)
    v_on = p.ConductionTable([0.0, 10.0, 20.0], [25.0, 125.0],
                             [0.0, 0.0, 1.0, 2.0, 2.0, 4.0])
    for dev, tj in (("S1", "tj1"), ("S2", "tj2")):
        b.set_device_losses(dev, junction=tj, V_on=v_on,
                            electrical_feedback=feedback, dT_refresh=5.0)
    return b

on = p.SwitchStateMask(2)
on.set(0, True)
on.set(1, True)
for fb in (False, True):
    res = p.simulate(build(fb), 0.03, dt=1e-4, engine="pwl",
                     switch_fn=p.make_constant_switch_fn(on))
    print(f"feedback={fb!s:5}  i(S1)={res.i('Rs1')[-1]:.2f} A  "
          f"i(S2)={res.i('Rs2')[-1]:.2f} A  "
          f"Tj2={res.v('tj2')[-1]:.1f} °C  "
          f"refits(S2)={res.device_energy('S2')['electrical_refreshes']}")
```

```text
feedback=False  i(S1)=10.00 A  i(S2)=10.00 A  Tj2=74.9 °C  refits(S2)=0
feedback=True   i(S1)=11.57 A  i(S2)=8.43 A  Tj2=78.7 °C  refits(S2)=10
```

- **Engines.** Only `engine='pwl'` honours it; `engine='auto'` picks
  `pwl` when `dt` is given. `trbdf2`, `dsed` / `exact` and `auto`
  without `dt` raise `UnsupportedError` (feature `electrical_feedback`,
  the device named).
- **Refused at `set_device_losses`** (`OptionsError`): the feedback
  without `junction=` (or with a fixed `Tj=`), the feedback without
  `V_on`, and a `dT_refresh` that is not finite and `> 0`, or is a bool.
- **YAML.** The same keys go under a device's `losses:` block:
  `electrical_feedback: true`, `dT_refresh: 5.0`, next to `junction:`
  and `v_on:`.
- The builder is not modified; a second run starts from the built values.
- `res.device_energy("S1")["electrical_refreshes"]` counts the refits.
- A smaller `dT_refresh` follows the table more closely and refits more
  often; each refit refactors the device's stamps.
- `resume_from` continues the fitted values and the refit count. A
  snapshot written with the feedback on is refused by 3.0.0 and 3.0.1.

## Device-level switching energy — `add_power_mosfet`

To simulate the switching transient itself instead of annotating it,
build the device with `CircuitBuilder.add_power_mosfet` (channel, C_gs,
C_gd(v), C_ds(v), R_g, body diode) and measure it with
`p.double_pulse_test(device_kwargs, V_dd=, I_load=, R_g_ext=, V_drive=,
L_load=)`, which returns E_on, E_off, the Miller plateau, dv/dt, di/dt
and I_rr as time-weighted integrals, starting from the off-state bias
(an all-zero start turns the device on through C_gd before the gate
command). Use `engine="trbdf2"`; on `pwl`
the step must resolve the gate transient (0.2 ns for a 60 ns plateau).
The datasheet fitters are in `pulsim.datasheet`. The default composite
is not in `device_loss_summary`. With `fq_device=True` (opt-in) the
channel, C_gd, C_ds and the body diode are one f/q device: `res.i("Q1")` is its
drain-terminal current and `device_loss_summary` lists it (`kind =
"power_mosfet"`, `v_DS · i_D` of the external pins, gate drive
excluded). A measured output characteristic replaces the Level-1 law
with `channel=p.ChannelTable(v_gs, v_ds, I)` (needs `fq_device=True`) (monotone, `I(V_GS, 0) =
0`, third quadrant by terminal swap). The interpolation reproduces the nodes, is non-decreasing in
`V_GS` and `V_DS` everywhere (never generates power), falls to 0 at `t.v_off` below the lowest row
and saturates above the top row.

## What's *not* covered

The kernel runs at fixed `dt`. We don't resolve sub-`dt` switching
waveform shapes — the PSIM annotations capture the right *energy* per
event, not the *instantaneous* voltage/current trajectory through the
nanosecond transition. For waveform-level accuracy on a single
switching edge, drop `dt` ≪ T_sw or use a sub-step Newton step.

If you need a custom `E_on(I, T_j)` curve that doesn't fit the linear
`*_specs` shape, fall back to a state-aware `step_observer` driving
`LossAccumulator.add_sample(...)` + `add_switching_event(E_sw)` —
documented in `KNOWN_LIMITATIONS.md`.

## End-to-end example

[`examples/scripts/run_device_loss_to_thermal.py`](https://github.com/lgili/Pulsim/blob/main/examples/scripts/run_device_loss_to_thermal.py)
ships a 130-line buck → losses → `T_j(t)` pipeline with an optional
`--plot` flag that overlays the steady-state Foster asymptote.
