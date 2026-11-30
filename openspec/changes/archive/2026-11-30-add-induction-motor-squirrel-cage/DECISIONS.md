# Decisions — add-induction-motor-squirrel-cage

1. **The IFOC showcase (task 4.3) is in scope for the coming release
   (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** It was deferred with the sensorless-observer change.

## 2026-11-30 (after archiving; base spec `openspec/specs/motor-models` edited directly)

- **The "PMSM-FOC Template" requirement is restored.** This change's delta
  REPLACED the whole requirement and dropped its two scenarios ("FOC
  template current decoupling", "FOC template speed step"); the proposal
  never mentions the PMSM, so that was unintended. The base spec now has
  the original requirement sentence and both scenarios back (text from
  the spec before commit 5f8243d6), and keeps the "PMSM-FOC current
  step" scenario the delta added (a consistent current-step check;
  dropping it would be another unrecorded removal).
- **The IFOC torque-step example now steps to rated.** The scenario
  "Indirect FOC torque step response" asks a step to rated i_q; the
  example stepped to 6 A. The bus allows the rated step (13.163 A for
  25.465 Nm at i_d_ref = 8 A; peak |v_dq| 252.1 V of 326.6 V), so the
  example and its claims moved and the scenario text stands. Measured:
  10-90 % rise 3.05 ms, 90 % at 3.30 ms (one electrical cycle 295 ms),
  |ψ_r| within 1.81 % of L_m·i_d_ref.
