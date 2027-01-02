# Induction Motors

Pulsim ships a three-phase squirrel-cage **induction motor** (IM): a
5th-order stationary-frame model solved inside the circuit matrix
(`add_induction_machine_mna`). The v1.5 Python observer
(`add_induction_motor`) is deprecated and is removed in 4.0.

## Quick start: the MNA-native machine (`add_induction_machine_mna`)

`b.add_induction_machine_mna(...)` solves the machine INSIDE the circuit
matrix: no one-step lag, second order on `pwl` (a three-phase start
needs the restart rule, the default since 3.0; below) and adaptive on `trbdf2`, and the machine is a device the
engine conformance matrix knows (`InductionMachineMna`; `dsed` and the AC
sweep refuse it by name). Use it for new work.

```python
import math
import pulsim as p

b = p.CircuitBuilder()
for k, n in enumerate(("ua", "ub", "uc")):
    b.add_sine_voltage_source(f"V{n}", n, "gnd", 0.0, 100 * math.sqrt(2),
                              60.0, -2 * math.pi / 3 * k)
b.add_induction_machine_mna("M", "ua", "ub", "uc", "nn", "w",
                            R_s=0.5, L_ls=2e-3, R_r=0.4, L_lr=2e-3,
                            L_m=60e-3, pole_pairs=2, J=0.01)
res = p.simulate(b, t_end=0.2, dt=2e-5, engine="pwl")
speed = res.v("w")               # mechanical speed [rad/s]
i_a = res.i("M_a")               # stator phase current [A]
torque = res.signal("M.T_em")    # [N·m]
```

Model: stationary αβ0 frame, amplitude-invariant Clarke, rotor referred
to the stator, rotor currents eliminated. Stator branches `M_a/_b/_c`
(phase → neutral) carry `λ_abc = L·i + M·λ_r` with a CONSTANT `L` (σL_s in
αβ, L_ls in the zero sequence); the rotor flux `λ_rα`, `λ_rβ` [Wb] are the
voltages of the internal nodes `M_psi_ra`, `M_psi_rb` (1 F capacitors);
`T_em = 1.5·pp·(L_m/L_r)·(λ_rα·i_sβ − λ_rβ·i_sα)` enters the speed node,
which carries `J` (capacitor) and `1/B` (resistor). A load is any element
on the speed node; a voltage source on it holds the speed.

Verification, `pwl` at `dt = 50 µs` for the held-speed rows (declared test machine 0.5 Ω, 2 mH, 0.4 Ω, 2 mH, 60 mH,
pp = 2, 100 V rms, 60 Hz — not a real machine):

| Check | Reference | Measured |
|---|---|---|
| Locked rotor, 57.88 A rms, 19.97 N·m | equivalent circuit | −2.0e-5, −2.7e-4 |
| Synchronous speed, 4.277 A rms | equivalent circuit | −6.3e-5; mean torque 0.011 N·m |
| Slip 0.05, 12.29 A rms, 16.12 N·m | equivalent circuit | +4.5e-4, +4.4e-4 |
| Free acceleration, speed at 5 instants | SciPy Radau/DOP853, rtol 1e-12 | `pwl` 1.0e-5 at 20 µs (error ratio 4.00 per halving, `discontinuity_restart=True`); `trbdf2` 1.6e-5 at rtol 1e-8, 2.1e-4 at the default rtol |
| Energy `∫p_in = ∫copper + ∫T·ω + ΔW` | — | residual 1.3e-7 of 690 J at 10 µs (second order) |

On `pwl` the start of a three-phase run is first order without the
restart rule (`discontinuity_restart=False`, the 2.x default: 7.3e-4 at
20 µs): phases b and c are at ±86.6 V at `t = 0` with zero current; a
plain RL load shows the same.

YAML: `type: induction_machine` (keys `phase_nodes`, `neutral_node`,
`omega_node`, `R_s`, `L_ls`, `R_r`, `L_lr`, `L_m`, `pole_pairs`, `J`,
optional `B`, `T_load`, `omega0`), or the legacy `type: induction_motor`
with `model: mna` (it keeps `L_s`, `L_r` and needs `omega_node`,
`pole_pairs`, `J`). Without `model`, `type: induction_motor` still loads the
observer's topology (per-phase R, σL and a back-EMF source that a Python
chain block drives); write `type: induction_machine` for new netlists.

## The observer (deprecated)

For existing scripts only: it warns from 3.2 and is removed in 4.0.

```python
import pulsim as p

# 4 kW / 400 V / 50 Hz / 4-pole nameplate → starting parameter set.
kw = p.im_parameters_from_nameplate(P_rated_W=4_000.0,
                                          V_LL_V=400.0, f_Hz=50.0,
                                          pole_pairs=2)
diag = kw.pop("_diagnostics")
print(f"Synchronous speed: {diag['omega_sync_rad_s']:.2f} rad/s")

b = p.CircuitBuilder()
# ... 3-φ source + R_leak on the star point ...

motor = p.add_induction_motor(
    b, name="IM",
    phase_nodes=("a", "b", "c"),
    neutral_node="n",
    T_load=0.0,
    **kw,
)

obs, b_extra = p.make_induction_motor_observer(b, motor, dt=DT)
res = p.simulate(b, t_end=1.5, dt=DT,
                  switch_fn=lambda t: p.SwitchStateMask(0),
                  step_observer=obs, b_extra_fn=b_extra)

print(f"Final mechanical speed: {motor.mech.omega_rad_s:.2f} rad/s")
print(f"Final rotor flux: |ψ_r| = {math.hypot(motor.psi_r_alpha_Wb, motor.psi_r_beta_Wb):.3f} Wb")
```

End-to-end runnable example (on `add_induction_machine_mna` since 3.2):
`examples/scripts/run_im_direct_online_start.py`. A 4 kW machine fed with
230 V rms at 50 Hz reaches the synchronous speed of 1500 rpm (157.08 rad/s,
0 % slip, no load) in 1.5 s of simulated time.

## Model

Stationary-frame αβ rotor-flux state equations (Krause §6.6):

$$
\begin{aligned}
\frac{d\psi_{r\alpha}}{dt} &= -\frac{1}{T_r}\psi_{r\alpha} + \frac{L_m}{T_r}i_{s\alpha} - \omega_e\psi_{r\beta} \\
\frac{d\psi_{r\beta}}{dt}  &= -\frac{1}{T_r}\psi_{r\beta} + \frac{L_m}{T_r}i_{s\beta} + \omega_e\psi_{r\alpha} \\
T_e &= \frac{3}{2}p\frac{L_m}{L_r}\left(i_{s\beta}\psi_{r\alpha} - i_{s\alpha}\psi_{r\beta}\right)
\end{aligned}
$$

where $T_r = L_r/R_r$ is the rotor time constant, $\omega_e = p \cdot \omega_m$
is the electrical speed, and $p$ is the number of pole pairs.

## Topology decomposition

Each phase contributes $R_s + \sigma L_s$ in series with a modulated
"back-EMF" source between the phase terminal and the star neutral, where
$\sigma = 1 - L_m^2/(L_s L_r)$ is the **leakage factor** and $\sigma L_s$
is the **stator transient inductance**. The mutual-coupling dynamics live
inside the observer (the $L_m/L_r \cdot d\psi_r/dt$ term injected via
`b_extra`); the MNA matrix sees only the linear $\sigma L_s$.

This split lets us reuse the existing linear-inductor path in the kernel
without adding a coupled-inductor device — the same architectural trick
the PMSM / BLDC observers use for back-EMF injection.

## Parameter identification

`im_parameters_from_nameplate(P_rated_W, V_LL_V, f_Hz, ...)` derives a
starting `(R_s, L_s, R_r, L_r, L_m, J)` set from the motor nameplate using
NEMA-B rules of thumb. The split is approximate (R_s : R_r : X_σs : X_σr :
X_m ≈ 0.10 : 0.05 : 0.08 : 0.08 : 0.95 of the rated per-phase impedance);
precise design requires a locked-rotor + no-load test or a manufacturer-
provided equivalent-circuit.

The returned dict also carries `_diagnostics` with the synchronous speed,
rated torque, rated current, and per-phase impedance for sanity checks.

## Operating modes covered

| Mode | What works | Showcase |
|---|---|---|
| **DOL start** (direct-on-line) | ✅ — drives by 3 sine sources at nominal V/f | `run_im_direct_online_start.py` |
| **V/f open-loop ramp** | ✅ — 0 → 50 Hz in 1 s with a low-frequency boost, then a 0.5 s hold; ends at 157.08 rad/s | `run_im_vf_open_loop.py` |
| **IFOC closed-loop** | ✅ — sensored indirect FOC as a `MixedDomainBlockChain` (Clarke / Park / PI + dq decoupling / inverse Park / inverse Clarke) on ideal phase sources: magnetise at i_d = 8 A, then a step to rated torque, i_q 0 → 13.16 A (T_em 10–90 % rise 3.05 ms, |ψ_r| within 1.75 %, steady 25.47 Nm against 25.465 Nm, on `add_induction_machine_mna`; peak |v_dq| 252 V of 327 V) | `run_im_ifoc_closed_loop.py` |
| **Sensorless MRAS speed observer** | ✅ — sensorless IFOC on the `FluxMRASObserver` speed (`filter_adaptive_model=True`), I-f start, hand-over at 5 % ± 1 % rated, 10–100 % rated under a 50 % load: speed-estimate error ≤ 0.834 % rated ([Sensorless observers](motors-sensorless.md)) | `run_im_ifoc_sensorless_mras.py` |

## Known limitations (v1.5)

1. **No C++ port** — the observer is pure-Python. Performance is fine at
   v2's typical sub-µs `dt` (the IM observer adds ~5 µs / step on M-series),
   but a port is queued for v1.6.0 if profiling shows a hotspot.

2. **No YAML support** — the `device_type: induction_motor` parser entry
   is queued for v1.6.0. Use the Python API meanwhile.

3. **Synchronous-speed singularity** — at exactly slip = 0 the rotor flux
   dynamics decay with no driving term. In practice this is fine because
   any load forces a non-zero slip, but the helper's `s_floor = 1e-6`
   clamp is documented in the docstring.

## See also

- [Tutorial 07 — DC Machine](tutorials/07-dc-machine.md): the MNA-native
  DC machine.
- MNA-native machines, solved in the matrix (second order, no
  one-step lag): `CircuitBuilder.add_induction_machine_mna` (this
  machine; YAML `induction_machine`), `add_pmsm_mna` (PMSM, salient or
  round rotor, PM-flux harmonics; YAML `pmsm`) and `add_bldc_mna`
  (trapezoidal back-EMF; YAML `bldc`). The observers on this page
  (`add_induction_motor`, `add_pmsm`, `add_bldc`) are deprecated in
  their favour; see `docs/known-limitations.md` for the engine table.

- [Motors — Sensorless Observers](motors-sensorless.md)
- `python/pulsim/motors.py` — source.
- `openspec/changes/archive/2026-11-30-add-induction-motor-squirrel-cage/` — proposal + spec.
