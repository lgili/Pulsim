## 1. Implementation
- [x] 1.1 Triangle leg thresholds, state and edge search in `pwm_leg.hpp`
- [x] 1.2 `carrier` parameter on both helpers (C++ default Sawtooth) and the bindings (keyword `carrier`, string)
- [x] 1.3 Stubs, API reference, AI guide, VSI tutorial, `add_three_phase_vsi` docstring

## 2. Verification
- [x] 2.1 Edges against the closed form (M = 0 exact, M = 0.8 on the threshold to round-off), C++ and Python
- [x] 2.2 VSI diode split: triangle 1.000 +- 0.003, sawtooth 1.083 +- 0.005, pwl and trbdf2
- [x] 2.3 Phase-current THD lower with the triangle, each within 2 % of an independent integration of the ideal law
- [x] 2.4 Default bit for bit: the masks and edges of the default equal `carrier="sawtooth"`; digests of both engines unchanged
- [x] 2.5 Fuzz seeds 0..60 on the new tests
