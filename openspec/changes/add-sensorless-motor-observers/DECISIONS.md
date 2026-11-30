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
