## Context
`update-3.0-follow-ups` 13.15 and 13.16 measured the defect. At `trbdf2` defaults, a gate-ramp
commutation at an algebraic (capacitance-free) switch node is crossed in one or two steps. On an
IGBT half-bridge leg, the upper switch's turn-on energy reads +281 %.

The circuit may have other reactive state, and that does not help. The third-lot review's
48 V buck shows this (Level-1 MOSFET high side with a gate RC, Shockley freewheel, L and C, no
capacitance at the switch node). It reads −14.0 % on one turn-off and +4.4 % on one turn-on,
although its gate capacitor and its L and C are all in the error norm. This document has three parts:

- what the step controller does today, read from the code (file:line, at the head this change
  was written on);
- the candidate fixes, emulated from Python against fine references;
- the recommendation, with its cost on circuits that are fine today.

Paths are relative to `core/include/pulsim/`.

All probes are in `probes/`:

| Probe | What it does |
|---|---|
| `circuits.py` | The four circuits and the energy helpers. |
| `posthoc.py` | The emulation. |
| `designs.py CASE` | The per-design tables. |
| `leg_resolution.py` | Why the leg is hard. |
| `cost.py NAME...` | The cost on today's fine circuits. |
| `kinds.py` | Device kinds not covered elsewhere. |

Run them with the build's `python` dir and `benchmarks/` on `PYTHONPATH`. Each runs in under
100 s.

## Current behaviour (read from the code)

### 1. What enters the error norm
The truncation-error test is `tb_error` (`solver/trbdf2_transient.hpp:4784`).

**History entries.** Its loop runs over `history.entries()` (`:2138`, `:4797`). These are the
capacitors and the inductors only. For each entry:

- The unknown is the capacitor's voltage or the inductor's current (`:4851`–`:4882`).
- The estimate is `step::TrBdf2::lte(h, f_n, f_g, f_1)`. It is built from the derivatives at
  the step start, at the stage point and at the step end (`solver/step/integrators.hpp:90`).
- The scale is `atol + rtol·max(|y_old|, |y_new|)` (`:4876`). The defaults are rtol 1e-5 and
  atol 1e-8 (`sim/defaults.hpp:17`).

The norm over these entries is an RMS (`:4916`–`:4920`).

**Charge rows.** The stateful kinds' q rows join as their own RMS (`:4922`–`:5005`). Their scale
is `atol·s + rtol·max|q|`. The two RMS values are combined by max (`:5006`–`:5014`).

**What is not in the norm.** Node voltages, branch currents and stateless devices have no
estimate. That covers the Level-1 MOSFET and IGBT, PWL switches, and Shockley diodes without
junction charge. A circuit whose only nonlinearity is a Level-1 switch on a gate ramp has an
error norm that cannot see its commutation.

### 2. What bounds the step besides the error test
1. **The ceiling `h_max`** (`:556`–`:645`). It starts at span/1000. It is lowered to period/20
   for every PWM, sine and pulse source, and to pulse_width/3 for every pulse source. The
   user's `dt` replaces it (`:643`). A transmission line also bounds it by its delay. The
   controller's accept factor caps the next step at `h_max` (`solver/step/stepper.hpp:184`).
   The accept factor is clamped to [0.2, 5]; the reject factor to [0.1, …]
   (`solver/step/controllers.hpp:80`–`:86`).
2. **Source breakpoints** (`:557`–`:616`, oracle `:2403`, landing `:4465`–`:4472`). For a pulse
   source the corners are t_start, +rise, +width and +fall, per period. A step is clamped to
   land on the next corner. After the landing, the step returns to the size it had before the
   clamp (`h = max(h, h_pre_bp)`, `:6656`), and a probe restart follows (`:6663`).
3. **Events.** These are gate edges from `switch_fn` and diode crossings. Each is located and
   followed by a restart step: SDIRK(2,2), L-stable, with no trapezoidal stage.

### 3. Does a gate ramp create breakpoints at its two ends only?
Yes. A pulse source contributes the two ends of each ramp and nothing inside it (`:600`–`:610`).
Nothing marks a source as gate-driving.

Example: the leg's ramps last 100 ns and its ceiling is span/1000 = 0.2 µs (200 µs run). Each
ramp is therefore one landed step. The stateless reproducer's 1 µs ramp is five 0.2 µs steps.

### 4. Is the TR-stage solution available at accept time?
Yes. `tb_error` reads the stage-point unknowns `x_g` (the full vector at t + γh, γ = 2 − √2)
for every entry (`:4798`). The test below needs no extra solve.

On an SDIRK restart step there is no trapezoidal stage: the two stages are backward Euler.

## The defect, located (`probes/leg_resolution.py`)
The reference is `trbdf2` with dt 0.2 ns. Q1's reference energies are 14.988 µJ (turn-on
window 150.2–151.5 µs), 15.583 µJ (turn-off window 174.8–176.5 µs) and 1385.6 µJ (whole run).
A cap of 0.5 ns is within 0.23 % / 0.48 % of it, and the error falls by about 4× per halving.

**Why the leg is harder than the stateless ramp.** In the leg, the load current is clamped by the
freewheel diode. Q1's current moves from 2 % to 98 % of the load current within 6.2 ns of the
100 ns ramp, at both edges. During that time the voltage is held at the rail by the diode, and
the power peaks at 1.75 kW (on) and 3.71 kW (off). Then the diode commutates and the voltage
collapses. That interval holds 2.50 µJ of the turn-on window and 5.36 µJ of the turn-off window.

At turn-on, the square law gives the length: i = κ(v_GE − V_T)², with load current 4.39 A,
κ = 4 A/V² and a 0.15 V/ns gate slew. That makes 5.9 ns for 2–98 %, against 6.2 ns measured.

In the stateless circuit, the current is set by the resistor. The power is a smooth parabola in
the current, with a peak of 14.4 W, and no kink. So a ramp/N cap scales with the ramp, but
the leg's energy is in a 6 % sub-interval with a kink in it.

| Global cap | Rows | Q1 turn-on | Q1 turn-off | Q1 whole run |
|---|---|---|---|---|
| 5 ns (ramp/20) | 40072 | +9.66 % | +18.80 % | +1.31 % |
| 2 ns | 100055 | +2.69 % | +8.95 % | +0.53 % |
| 1 ns | 200052 | +0.85 % | +2.19 % | +0.14 % |
| 0.5 ns | 400053 | +0.23 % | +0.48 % | +0.03 % |

The summary and the trapezoid agree to two decimals on every row. So the targets are:

- 2 % needs about 1 ns inside the commutation, which is 6 steps across 6.2 ns;
- 0.5 % needs about 0.5 ns, which is 12 steps.

A uniform cap gets there only at 200 to 400 thousand rows. The designs below place those steps
only inside the commutation.

## Candidate designs
**(a) Truncation estimate over the node voltages.** The same `TrBdf2::lte` and the same scale,
extended to every node voltage. Cost: one derivative per node per stage. It needs the node
derivatives, which the algebraic rows do not carry, so they must come from differences.

**(b) Stage-point interpolation test.** Accept a step only if, for every unknown j:

  |x_g[j] − (x_n[j] + γ·(x_1[j] − x_n[j]))| ≤ τ · S_j

That is, the stage solution must lie within τ·S_j of the chord between the step's ends. Cost:
one pass over the unknowns. No solve, and no derivative.

- **Unknowns.** Over every unknown, it sees the voltage sources' branch currents. This is what
  catches the leg: the rail source's current is Q1's current.
- **Scale.** Three scales were emulated:
  - S_j = the unknown's whole-run range. This is not causal, so it is the emulation's ideal.
  - S_j = the unknown's running range. Rejected, see Cost.
  - S_j = the largest |value| seen so far among the unknowns of S_j's kind (node voltages,
    or branch currents). This one is recommended.

**(c) Step bound inside a gate-driving ramp,** ramp/N. Cost: N steps per ramp per period, on
every pulse source, whether or not its ramp drives anything that commutates. Nothing in the
code marks a source as gate-driving (see §3), so the bound would apply to all pulse sources.

**(d) Device error signal.** The interpolation test applied to each switching device's power.
It needs a device-power reading in the step loop, per kind.

### Emulation
`probes/posthoc.py` replays each default run's accepted steps against the reference:

- **The test.** It is evaluated at the reference's values at the step ends and at the stage
  point.
- **Failing steps.** A failing step is replaced by the greedy partition that an ideal
  controller obeying the test would take (the largest passing sub-step, found by bisection).
- **Energies.** They are read from the reference sampled on the predicted grid, with the
  summary's line-product rule and with the trapezoid.
- **Fidelity check.** On the default grid, the emulation reproduces the real run's readings to
  0.3 % on the leg (+280.90 % emulated against +281.21 % run).
- **Exemptions.** A step under 1e-3 of the median step is exempt as an event's restart step. A
  step with no reference row inside it is not judged.

Errors are shown as summary / trapezoid, against the reference.

**Stateless gate ramp** (`gate_ramp`, reference dt 1 ns: 10.777 / 10.777 / 187.543 µJ)

| Design | Steps | vs today | Turn-on | Turn-off | Whole run |
|---|---|---|---|---|---|
| today (run) | 1006 | 1.00 | +20.82 / +11.35 % | +10.01 / −3.66 % | +1.77 / +0.44 % |
| (c) ramp/20 | 1044 | 1.04 | +1.51 / +0.30 % | +1.86 / +0.23 % | +0.19 / +0.03 % |
| (c) ramp/100 | 1204 | 1.20 | +0.07 / +0.00 % | +0.08 / −0.00 % | +0.01 / +0.00 % |
| (a) LTE over nodes | 1171 | 1.16 | +0.01 / +0.00 % | +0.01 / +0.00 % | +0.00 / +0.00 % |
| (b) τ 1e-2, range | 1020 | 1.01 | +0.81 / +0.46 % | +0.90 / +0.57 % | +0.10 / +0.06 % |
| (b) τ 1e-3, range | 1056 | 1.05 | +0.09 / +0.05 % | +0.09 / +0.05 % | +0.01 / +0.01 % |
| **(b) τ 1e-3, kind scale** | **1196** | **1.19** | **+0.04 / +0.02 %** | **+0.09 / +0.05 %** | **+0.01 / +0.00 %** |
| (d) power τ 1e-3 | 1087 | 1.08 | +0.05 / +0.02 % | +0.05 / +0.03 % | +0.01 / +0.00 % |

**`mos_l1` chopper** (reference dt 1 ns: 69.257 / 1.1807 / 1093.41 µJ)

| Design | Steps | vs today | Turn-on | Turn-off | Whole run |
|---|---|---|---|---|---|
| today (run) | 3133 | 1.00 | +0.64 / −0.53 % | +0.12 / −0.28 % | +0.46 / −0.39 % |
| (c) ramp/20 | 3893 | 1.24 | +0.32 / −0.27 % | +0.18 / −0.30 % | +0.28 / −0.12 % |
| (c) ramp/100 | 7092 | 2.26 | +0.03 / +0.01 % | +0.06 / −0.28 % | +0.03 / +0.01 % |
| (a) LTE over nodes | 5212 | 1.66 | +0.07 / −0.03 % | +0.06 / −0.20 % | +0.06 / −0.00 % |
| (b) τ 1e-3, range | 3298 | 1.05 | +0.22 / −0.32 % | +0.24 / −0.34 % | +0.19 / −0.25 % |
| **(b) τ 1e-3, kind scale** | **3335** | **1.06** | **+0.21 / −0.32 %** | **+0.24 / −0.34 %** | **+0.18 / −0.23 %** |
| (b) τ 1e-4, kind scale | 4478 | 1.43 | +0.03 / −0.16 % | +0.17 / −0.23 % | +0.03 / −0.07 % |
| (d) power τ 1e-3 | 3604 | 1.15 | +0.11 / +0.04 % | +0.24 / −0.32 % | +0.12 / +0.04 % |

**IGBT leg** (reference dt 0.2 ns: 14.988 / 15.583 / 1385.61 µJ; summary = trapezoid here)

| Design | Steps | vs today | Q1 turn-on | Q1 turn-off | Whole run |
|---|---|---|---|---|---|
| today (run) | 1113 | 1.00 | +281.2 % | +32.4 % | +17.2 % |
| (c) ramp/20 | 1417 | 1.27 | +17.4 % | +13.3 % | +1.37 % |
| (c) ramp/100 | 2697 | 2.42 | +1.00 % | +1.89 % | +0.13 % |
| (a) LTE over nodes | 1726 | 1.55 | +0.05 % | +0.09 % | +0.01 % |
| (b) nodes only, τ 1e-3 | 1272 | 1.14 | +102.4 % | +27.3 % | +6.01 % |
| (b) nodes only, τ 1e-4 | 1431 | 1.29 | +102.3 % | +27.2 % | +5.99 % |
| (b) τ 1e-2, range | 1195 | 1.07 | +6.43 % | +3.24 % | +0.48 % |
| (b) τ 1e-3, range | 1414 | 1.27 | +0.58 % | +0.47 % | +0.05 % |
| **(b) τ 1e-3, kind scale** | **1419** | **1.27** | **+0.52 %** | **+0.48 %** | **+0.05 %** |
| (b) τ 1e-4, kind scale | 1730 | 1.55 | +0.06 % | +0.07 % | +0.01 % |
| (d) power τ 1e-3 | 1391 | 1.25 | +0.65 % | +0.48 % | +0.05 % |

**48 V buck, capacitance-free switch node** (`buck_l1`; reference `trbdf2` dt 0.1 ns: 2.7842 /
1.1440 / 2.0315 / 129.394 µJ for turn-on at 90 µs, turn-off at 94 µs, turn-off at 74 µs and
the last five periods. pwl at 0.1 ns gives 2.7737 / 1.1440 / 2.0315 / 129.424 µJ, so the two
references differ by up to 0.38 %.)

| Design | Steps | vs today | On @90 | Off @94 | Off @74 | Last 5 periods |
|---|---|---|---|---|---|---|
| today (run) | 3803 | 1.00 | +4.35 % | −14.02 % | −11.18 % | +0.12 % |
| today (emulated) | 3803 | 1.00 | +4.36 % | +3.01 % | −11.17 % | +0.27 % |
| (c) ramp/20 | 4183 | 1.10 | +2.82 % | +2.31 % | −1.68 % | −0.15 % |
| (c) ramp/100 | 5783 | 1.52 | +0.25 % | +1.02 % | +0.57 % | +0.03 % |
| (a) LTE over nodes | 4670 | 1.23 | +0.09 % | +0.24 % | +0.21 % | +0.03 % |
| (b) nodes only, τ 1e-3 | 3872 | 1.02 | +0.32 % | +1.97 % | +1.23 % | +0.14 % |
| (b) τ 1e-3, range | 4085 | 1.07 | +0.09 % | +0.26 % | +0.17 % | +0.03 % |
| **(b) τ 1e-3, kind scale** | **4093** | **1.08** | **+0.09 %** | **+0.26 %** | **+0.18 %** | **+0.03 %** |
| (b) τ 1e-4, kind scale | 4958 | 1.30 | +0.01 % | +0.03 % | +0.03 % | +0.00 % |
| (d) power τ 1e-3 | 4081 | 1.07 | +0.10 % | +0.27 % | +0.18 % | +0.03 % |

(Summary rule shown; the trapezoid is within 0.03 points of it on every (b) row.)

**The emulation misses one of today's errors.** Turn-off at 94 µs reads −14.0 % in the run but
+3.0 % when the reference is sampled on the run's grid. So there the run's own solution
departs from the reference, not only its sampling. The emulation's predictions assume that, on
a grid that resolves the edge, the engine matches the reference.

The dt caps support that assumption, and so does a tighter `rtol`
(`probes/buck_check.py`):

- **With the capacitances.** With Cgd 100 pF and Cds 200 pF added, defaults agree with
  `trbdf2` at dt 0.1 ns (same circuit) to +0.05 / +0.20 / +0.19 / +0.04 %, at 5477 rows.
- **Capacitance-free, `rtol` 1e-6.** Against the reference: +0.15 / −0.75 / +0.22 / +0.04 %,
  at 6069 rows (1.6×).
- **Capacitance-free, `rtol` 1e-7.** −0.37 / −0.23 / +0.11 / −0.03 %, at 9804 rows.

Notes:

- On node voltages alone, (b) misses the leg. The switch node is clamped while the current
  commutates, so no voltage bends. The branch currents carry it: the rail source's current is
  Q1's current.
- (a) is emulated with the reference's finite-difference derivatives. Near jumps it reads them
  as error, so its step counts are an upper bound (see Cost).

### Shockley / Level-1 devices without a gate ramp
(b) and (a) do not depend on a source; they see any bend in the unknowns. (c) does nothing
there. (d) needs a power reading per kind.

`probes/kinds.py` checks, at defaults against pwl and `trbdf2` at a fine step:

| Circuit | Device | Error at defaults | Rows |
|---|---|---|---|
| Shockley rectifier (10 V, 50 Hz, 1 mF ‖ 20 Ω) | D | −0.011 % (whole run), −0.013 % (last cycle) | 1155 |
| PWL switch + PWL diode buck (24 V, 100 kHz) | S, D1 | −0.001 % | 1248 |
| f/q power MOSFET with a Lauritzen body diode (13.16 (a)) | DUT | +0.03 % | — |

So the defect is specific to a stateless switch whose commutation no state sees. The
Shockley junction's own curvature already moves the capacitor voltage it feeds.

## Cost on circuits that are fine today (`probes/cost.py`)
The reference is `trbdf2` capped at a quarter of the default run's median step. Below that
spacing it is a straight line, so finer default steps pass, and the counts are lower bounds
there. Factors are against today's accepted steps.

| Case | Unknowns | Steps today | (a) | (b) τ 1e-3 range | (b) τ 1e-3 running range | **(b) τ 1e-3 kind** | (b) τ 1e-4 kind |
|---|---|---|---|---|---|---|---|
| buck_trbdf2 | 5 | 3291 | 1.53 | 1.03 | 1.04 | **1.03** | 1.04 |
| vsi_trbdf2 | 12 | 3946 | 1.91 | 1.00 | 1.00 | **1.00** | 1.17 |
| rlc152_trbdf2 | 152 | 1877 | 1.23 | 1.00 | 1.27 | **1.01** | 1.04 |
| rlc1502_trbdf2 | 1502 | 2546 | 1.11 | 1.00 | 2.93 | **1.01** | 1.03 |
| shockrect51_trbdf2 | 51 | 1664 | 1.01 | 1.00 | 1.16 | **1.02** | 1.04 |
| shockrect483_trbdf2 | 483 | 1043 | 1.01 | 1.01 | 3.12 | **1.11** | 1.20 |
| shockbuck_trbdf2 | 5 | 2321 | 1.67 | 1.03 | 1.06 | **1.03** | 1.06 |
| mosl1_trbdf2 | 7 | 3133 | 1.28 | 1.04 | 1.05 | **1.04** | 1.27 |
| xfmr_trbdf2 | 6 | 1094 | 1.00 | 1.00 | 1.07 | **1.02** | 1.09 |
| ll08 | 8 | 2154 | 1.15 | 1.01 | 1.04 | **1.01** | 1.04 |
| ll12 | 11 | 8118 | 1.17 | 1.00 | 1.02 | **1.02** | 1.03 |
| ll14 | 7 | 21686 | 1.46 | 1.02 | 1.02 | **1.02** | 1.04 |

Notes:

- **The running range is rejected.** Early in a run, a deep ladder node's range is tiny, so the
  test bites on start-up curvature that is not error (2.9× and 3.1× on the large ladder and
  bridge).
- **The kind scale.** It takes the largest |value| of its kind seen so far, which is causal and
  bounded below by the sources. It stays at or below 1.11× on every case.
- **(a)'s figures are pessimistic.** Its finite-difference derivatives read every switch jump as
  error. What can be said is that it is more expensive than (b) on switching circuits and
  needs per-node derivatives.

## Recommendation
Design (b), the stage-point interpolation test:

- over every unknown, node voltages and branch currents;
- τ = 1e-3, relative to the largest |value| seen so far among the unknowns of the same kind;
- exempt on an event's SDIRK restart step;
- joined to the truncation-error test as a separate reject, which can only shrink a step.

The emulation predicts:

| Circuit | Step factor | Energy error |
|---|---|---|
| IGBT leg | 1.27× | +0.52 % on, +0.48 % off, +0.05 % whole run |
| Stateless ramp | 1.19× | ≤ 0.09 % |
| 48 V buck | 1.08× | ≤ 0.26 % on every edge, against −14.0 % today |
| `mos_l1` chopper | 1.06× | today's 0.64 % becomes 0.21 % |
| Every golden and ll case | ≤ 1.11× | — |

Its cost is one pass over the unknowns per step.

On the line-product rule of `device_loss_summary` (13.15): at (b)'s grid it adds +0.02–0.04 %
on the stateless ramp (summary +0.04 % against trapezoid +0.02 %). Keep the rule.

Rejected:

- (c) costs 2.4× on the leg for 1–2 % and 2.3× on `mos_l1`, and it needs a gate-driving
  marker the code does not have.
- (d) works, but needs a per-kind power reading inside the step loop, and it is no better than
  (b).
- (a) is the most accurate, but it is the most expensive (1.55× leg, 1.66× `mos_l1`) and
  needs node derivatives.

## Acceptance numbers (proposed)
The references are the probes' fine runs. The bands come from the emulation's prediction,
with about 4× margin.

| Circuit | Requirement |
|---|---|
| IGBT leg, Q1 | turn-on and turn-off within 2 % of the dt 0.2 ns reference (predicted 0.52 / 0.48 %); whole run within 0.5 % (predicted 0.05 %) |
| Stateless gate ramp | turn-on and turn-off within 1 % (predicted 0.04 / 0.09 %; 13.15's done-when) |
| 48 V buck (`buck_l1`) | each of the three edge windows within 2 % of the dt 0.1 ns reference (predicted ≤ 0.26 %; the pwl and `trbdf2` references differ by up to 0.38 %); last five periods within 0.5 % |
| `mos_l1` chopper | turn-on, turn-off and whole run no worse than today (+0.64 / +0.12 / +0.46 %) |
| Step count | at most 1.3× today on each of the nine `trbdf2` golden cases and ll08, ll12, ll14 (predicted ≤ 1.11×); at most 1.5× on the IGBT leg (predicted 1.27×) and on the buck (predicted 1.08×) |

The 0.5 % level on the leg's switching windows needs τ 1e-4 (predicted 0.06 / 0.07 % at 1.55×
on the leg). That is up to 1.27× on the goldens (`mosl1_trbdf2`), so it is left as an option
value, not the default.

## Risks / open questions
- **Stiff modes at the stage point.** The trapezoidal stage is A-stable, not L-stable. A stiff
  mode, such as L·g_off around an open switch, makes x_g ring about the chord. For the same
  reason the truncation estimate is filtered with W⁻¹ (Hosea–Shampine,
  `trbdf2_transient.hpp:4884`–`:4914`). The emulation reads the reference, not the engine's x_g,
  so it cannot see this. The first implementation task measures `n_interp_rejects` on the
  goldens. If stiff-mode rejects appear, the same filter is applied to the chord deviation, or
  the test is restricted to rows outside the stiff subspace.
- **Scale floor.** With the kind scale, a 1 mV sense node in a 400 V circuit is tested at
  0.4 V, so it is effectively untested. That is intended: the test protects the energies. A
  per-unknown option may be needed later.
- **The Newton circuits' x_g.** On a Newton circuit the stage solve converges to the Newton
  tolerance. The deviation must exceed that tolerance by a margin, or the test reads Newton
  noise. A floor of 10× the Newton tolerance on |x_g − chord| is proposed, to be measured.
- **The first commutation of a run.** The kind scale is the largest value so far. Before the
  first commutation, the current scale may be only the initial load current (5 A in the leg).
  That only tightens the test.

## On the engine (tasks 1.1 and 1.4, measured 2026-12-11)

Scripts: `/Users/lgili/pulsim_wt/triage/.scratch/cr/` (not committed): `cost.py` (step counts),
`edges.py` (per-edge energies against trbdf2 capped at 0.2 ns / 0.1 ns / 0.1 ns), `gold_err.py`
and `ll_err.py` (each mover against trbdf2 capped at a tenth of its median step), `dbr.py`.

### 1.1 Exceedances, trace only (no reject), on steps the truncation test accepted
A temporary trace printed every step whose deviation exceeded the test (τ 1e-3, kind scale),
split by kind and by why: *stiff* = the stage x_g lies outside both ends (the trapezoidal stage
ringing on a stiff mode), *bend* = inside them.

| Case | v bend | v stiff | i bend | i stiff |
|---|---|---|---|---|
| buck_trbdf2 | 0 | 0 | 0 | 0 |
| vsi_trbdf2 | 1 | 0 | 0 | 0 |
| rlc152_trbdf2 | 0 | 0 | 19 | 0 |
| rlc1502_trbdf2 | 0 | 0 | 16 | 0 |
| shockrect51_trbdf2 | 0 | 0 | 37 | 0 |
| shockrect483_trbdf2 | 0 | 0 | 32 | 0 |
| shockbuck_trbdf2 | 0 | 0 | 0 | 0 |
| mosl1_trbdf2 | 133 | 8 | 0 | 0 |
| xfmr_trbdf2 | 0 | 0 | 16 | 0 |
| ll08 | 124 | 0 | 0 | 0 |
| ll12 | 2 | 1 | 32 | 0 |
| ll13, ll14, ll15, ll16 | 0 | 0 | 0 | 0 |
| gate ramp | 1 | 0 | 6 | 0 |
| IGBT leg | 20 | 0 | 4 | 1 |
| 48 V buck | 30 | 0 | 112 | 0 |

Stiff-mode exceedances are 9 of 591 on the goldens and ll cases (mosl1 8, ll12 1), all on
node voltages, and the test retakes them like a bend: neither the W⁻¹ filter nor an
exclusion was added. The branch-current exceedances on rlc152/rlc1502/shockrect/xfmr are the
source current rising from 0 A in the first steps (19 of rlc152's at t < 0.2 µs), where the
kind's scale is still the current itself; they cost 1–4 % steps.

### What the engine needed beyond the emulated design
Each was found on the engine; the measurement is what decided it.

- **The ratio bounds the next step's growth** (`accept_factor(ratio, −1/2)`, min with the
  truncation test's). Without it each bend took a grow–reject cycle: leg 599 rejects (566 by
  the test) against 137, mos_l1 1025 against 618, at the same accuracy.
- **A jump stands the test down.** A bend's deviation falls as h²; one still above half its
  first ratio after h shrank 100× inside the first rejected step's span is a jump. Seen: the
  48 V buck's first step (ratio 6.63 from h = 1e-9 s to 4e-13 s) and its MOSFET turning off
  inside a step (v(sw) 45 V → −0.7 V, ratio 312 down to h = 5e-15 s, then a Newton abort at
  h_min). The threshold: 0.5 (h halved) stood down on real bends and the leg read +62 % on;
  1e-2 and 1e-4 both resolve the leg and the buck (1e-4: buck worst edge −0.15 %, 4362 steps;
  1e-2: −0.01 %, 4219). A Newton failure inside that chain stands it down too (at 1e-4 the
  buck aborted at 94 µs without it).
- **A reject chain that reaches the step floor stands down** and retakes its first step. Found
  after the merge of `feat/3.2-finish` (2026-12-11): a single-phase bridge with V_f 0.7 V
  (`test_mode_trbdf2.py`, `bridge1_vf07`) turns on into a stiff loop where the source current
  jumps 0 → 10 A; the ratio fell 38.6 → 4.05 and then rose to 5.47 at h_lo, where the test is
  exempt, and the floor step read −0.24 A: a spurious off/on pair 1.3 µs before the true
  turn-on (42 mask changes against 40). With the rule the default's mask sequence is the
  LCP's again; the nine goldens, the leg, the buck, the ramp and `mos_l1` do not move (digests
  identical, same step counts).
- **A Newton failure at the end of a creeping run stands down too.** A non-passive smooth
  diode (`test_newton_device_currents.py`, `nonlinear_diode`) has a fold at 5.21 µs: each step
  was rejected and its retake accepted, the next rejected again, h falling 2.1e-8 s → h_min
  in 16 rejects as t crept up to the fold, then Newton was lost. The first-reject chain does
  not see it (each reject starts after the step before). The run's first step size is kept,
  and a Newton failure inside the run retakes the step at that size with the test off over
  it: 1003 → 1097 steps, the test's currents within its 1e-6 band. Rising-ratio detection
  was tried instead (stand down on the fourth reject whose ratio rose while h fell) and
  broke the 48 V buck's turn-off (−12 %): resolvable edges also read a rising ratio.
- **Steps below 1e-7 of `span_ref` are exempt.** A Shockley buck's diode turn-on was chased
  to 5e-14 s (shockbuck 1.34×, ll14 1.30×). At 1e-6 the buck's turn-off read +1.47 %; at
  1e-5 −15 %; 1e-7 costs nothing measurable on either.
- **The run's first step is exempt.** Its start state need not be consistent: a source node
  at 0 V read 5 V at every h (shockley_op: 3 rejects against a frozen 0).
- **A deviation within the solve's round-off is no bend** (`4·eps·J⁻¹(|J||x| + |b|)` per
  unknown, the truncation floor's own estimate, linear steps only). A capacitor loop's switch
  current, 2e-11 A of noise at atol 1e-12, was chased to 5e-12 s and v(x) drifted 8.5e-9 V
  against a 1e-12 V test.

### The scale (the coordinator's first concern)
Three scales were run on everything above.

- **The step's two ends only.** Fails on a quantity rising from zero: the scale shrinks with
  h, so the ratio does not fall. A diode bridge's source current after each turn-on: 1.29×
  steps; hard_switched_rc 1.27× and its closed-form error 2.598e-6 over the 2.5e-6 ceiling.
- **A window of the last 256–512 accepted steps.** Same accuracy as the running max
  everywhere measured; 4 % more steps on the bridge (1307 against 1253).
- **The running max (kept).** A spike does blunt it: ll13 (unsnubbed active-clamp forward)
  reaches 1e6–3.4e8 V at every turn-off, so after the first the voltage test is off. Against
  pwl at 1 ns at the smooth instants, ll13 reads the same with the test (the running max
  leaves it bit for bit at 1522 steps) and 10 % worse with the step ends' scale (1592 steps,
  e.g. Lout 2.60e-6 → 2.88e-6 of its span), so the run lost nothing the test would resolve.
  ll13's 4913-draw grid (C_clamp, Cout, Rload ± 8 ulp, rtol 1e-8, atol 1e-12): 4913 run.

### All branch currents (the coordinator's second concern)
Kept. On node voltages alone the leg is not resolved (the emulation's +102 %). No current
that jumps at an event next to a non-restart step was found firing the test: a jump stays at
its ratio as h shrinks and the jump rule stands the test down. What the currents did fire on:
the source current rising from 0 A at start (above) and a diode bridge's source current after
each turn-on (2 rejects per turn-on), where the result is 12× closer to a fine run (source
current 1.76e-3 → 1.41e-4 of its span at the run's rows, v(out) 7.4e-6 → 6.0e-7).

### 1.4 On the engine, defaults
Energies against the references above; steps against base c7150555.

| Circuit | Steps | Worst edge | Whole run / last 5 periods |
|---|---|---|---|
| IGBT leg (11 Q1 edges) | 1074 → 1445 (1.35×) | +396 % → +0.18 % | +17.2 % → +0.02 % |
| 48 V buck (20 edges) | 3764 → 4208 (1.12×) | −14.0 % → +1.00 % | +0.12 % → −0.01 % |
| stateless gate ramp | 1003 → 1191 (1.19×) | +20.8 % → +0.04 % | +1.77 % → +0.00 % |
| `mos_l1` (on / off / all) | 3054 → 3314 (1.09×) | +0.64 / +0.12 % → +0.12 / +0.12 % | +0.46 % → +0.09 % |
| 48 V buck with Cgd + Cds (rows) | 5477 → 5647 (1.03×) | +0.05 / +0.20 % → +0.02 / +0.07 % | +0.04 % → +0.01 % |

Goldens and ll cases (accepted steps; error = time-mean |error| / span, worst state, against
trbdf2 capped at a tenth of the base run's median step):

| Case | Steps | Error before → after |
|---|---|---|
| buck_trbdf2 | 2463 → 2463 (rows identical) | 5.28e-5 → 5.28e-5 |
| vsi_trbdf2 | 2347 → 2350 | 2.485e-5 → 2.484e-5 |
| rlc152_trbdf2 | 1877 → 1908 | 4.708e-5 → 4.711e-5 |
| rlc1502_trbdf2 | 2546 → 2584 | 3.397e-5 → 3.400e-5 |
| shockrect51_trbdf2 | 1664 → 1701 | 5.881e-6 → 5.841e-6 |
| shockrect483_trbdf2 | 1043 → 1089 (1.04×) | 9.945e-5 → 9.914e-5 |
| shockbuck_trbdf2 | 2122 → 2122 | 9.962e-6 → 9.962e-6 |
| mosl1_trbdf2 | 3054 → 3314 (1.09×) | 2.941e-5 → 2.952e-5 |
| xfmr_trbdf2 | 1094 → 1120 | 4.564e-6 → 4.565e-6 |
| ll08 | 1990 → 2142 (1.08×) | 3.424e-7 → 3.114e-7 |
| ll12 | 7469 → 7494 | 1.014e-6 → 1.014e-6 |
| ll13, ll14, ll15, ll16 | 1522, 20684, 55540, 7446 (unchanged) | — |

What moved the wrong way, measured: on `diode_bridge_rectifier` the diodes' `P_avg`
against the exact engine reads −5.4e-5 / −1.07e-4 relative (D1 / D2) against −3.0e-5 /
+6.1e-5 before; trbdf2 capped at 20 ns reads +1.3e-5 / +1.5e-5, so both are within a few
times the references' own spread. The six-junction VSI of `test_trbdf2_junction_feed.py`
(rtol 1e-9) takes 405 rejects against 86 (372 the test's), and its junction temperatures
moved from 0.046 K off a 50 ns run to 1.4e-5 K.

One ratchet does not hold: the counter gate's `diode_bridge_rectifier / trbdf2` (frozen
n_accept 1144, n_reject 20, n_solves 2522, slack 1.02) reads 1253 / 39 / 2756 — the bridge
above, 12× closer to the fine run. Not re-frozen here.
