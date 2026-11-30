# Decisions — add-sensorless-motor-observers

1. **The showcases (group 3) are in scope for the coming release
   (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** They were "deferred to v1.5.0 final".

2. **PMSM sensorless showcase: I-f below 10 % rated, rotor parked at
   start (2026-11-30, motor-observers pass).** A back-EMF observer
   cannot give the angle at standstill (E = pp·ψ·ω_m = 0); measured, the
   SMO's angle error exceeds 18.2° (95 % torque per amp) only at
   |ω| <= 23.6 rad/s (7.5 % rated). The showcase runs I-f (a 5 A current
   vector turned at the reference) while |ω*| < 10 % rated and hands
   over to the SMO above, bumpless both ways (a script supervisor block:
   no built-in block holds a re-synchronised open-loop angle). The I-f
   start does not find an unknown rotor angle (fails from θ_e = 160°,
   measured); the showcase starts from θ_e = 0 and says so. Signal
   injection for standstill is out of scope.
   Found on the way: the SMO output was 180° off at negative speed
   ((E, θ) and (−E, θ+π) give the same ê); it now adds π when its PLL
   frequency is negative (no change at positive frequency). Added the
   opt-in `compensate_lpf_lag` (default False: outputs unchanged).

3. **IM sensorless showcase: hand-over below the lowest plateau
   (2026-11-30).** Task 2.4 asks the MRAS from 10 % rated, so the I-f
   start hands over at 5 % ± 1 % rated (a comparator with a 2 % band),
   not at 10 %. The leaky integrator's phase advance made the estimate
   3.7 % rated off at 10 % under load; the new opt-in
   `filter_adaptive_model` filters the adaptive flux alike and gives
   0.30 %. Default left False so existing outputs do not move.

4. **Spec delta amended to what the showcases test (2026-11-30).**
   Before archiving, the scenarios were made literal: `.update(...)` (the
   block convention; `.step` never existed); SMO lock at 25-100 % rated
   with the documented tuning (with the default 500 Hz filter the angle
   lags 11.3° at 50 % rated, so "default gains, < 5°" was false); the
   reversal keeps orientation by I-f below the hand-over speed (the SMO
   alone loses the angle near zero, as any back-EMF observer must); low
   speed = `low_speed_flag` + no non-finite value (the "2× torque
   oscillation" clause had no defined steady-state amplitude and no
   test); MRAS "under any load" -> unloaded and 50 % rated load; MRAS
   start-up = I-f with the hand-over at 5 % ± 1 % rated. Each scenario
   is now checked by `test_examples_claims.py` or
   `test_sensorless_observers.py`.

5. **Base spec `motor-observers` narrowed after the review (2026-11-30,
   edited in `openspec/specs/` directly).** A fresh-context review found
   three scenarios wider than the tests: SMO lock "25-100 %" (the
   showcase peaks at 50 %: now 25-50 %); MRAS "unloaded and under 50 %
   load" (only the 10 % plateau sees the unloaded part, through the load
   step: now said so); the wiring scenario named `theta_hat` for the MRAS,
   which has none (now each observer's own outputs). It also found the
   negative-speed fix is in the Python block only: the YAML chain's C++
   adapter (`core/include/pulsim/observers/sensorless.hpp`) still locks
   180° off at negative speed and lacks the two new options (no C++ in
   this line; recorded in `docs/known-limitations.md`).
   Closed later the same day (fix/core-small-items): the C++ adapter
   carries the fix and both options as YAML keys, checked against the
   Python blocks forward and reverse by `test_yaml_observer_parity.py`.
