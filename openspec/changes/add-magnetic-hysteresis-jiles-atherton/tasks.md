# Tasks — add-magnetic-hysteresis-jiles-atherton

> Status (Phase 2.2 — v1.5.0 RC):
> **Post-processing** Jiles-Atherton path is COMPLETE — the
> ``hysteresis.py`` module was already present but unexported.
> This change adds the missing ``fit_ja_from_bh_curve`` helper,
> exposes the full surface via ``pulsim.*``, and ships pytest
> coverage. The **kernel-coupled C++ device** (Task 1.x) — which
> would let the JA equation drive the MNA matrix directly so the
> hysteresis voltage drop participates in KCL — is intentionally
> deferred. For most circuits the hysteresis drop is small vs ωL
> (it matters mostly for ferrorresonance / inrush / saturable
> reactor); the post-processing path quantifies the LOSS, which
> is the dominant engineering deliverable.

## 1. Kernel device — in scope for the coming release (decided 2026-11-29, DECISIONS 1; was "deferred to a follow-up release")

- [x] 1.1 Create `core/include/pulsim/magnetics/hysteretic_inductor.hpp` with `HystereticInductor` device.
  (Reconciled 2026-11: the device is a Newton device,
  CircuitBuilder.add_hysteretic_core_inductor; law in
  core/include/pulsim/models/jiles_atherton.hpp. The old
  magnetics/hysteretic_inductor.hpp chain block was deleted 2026-11-30,
  DECISIONS 3.)
- [x] 1.2 Implement simplified Jiles-Atherton `dM/dB` ODE with parameters `Ms`, `a`, `alpha`, `k`, `c`.
  (Reconciled 2026-11: JilesAthertonModel, parameters Ms, a, alpha, k,
  c.)
- [ ] 1.3 (not doing: the engine's own rule on the flux branch and RK4 on `M` (≤ 0.04 % of a fine-step reference, DECISIONS 3); no separate BDF1 path, DECISIONS 4) Tustin integrator (default) + BDF1 path for stiff regimes near saturation. — partial (2026-11-29): the in-loop device's flux branch is integrated by the engine's own rule (trapezoidal on pwl, TR-BDF2) and `M` by RK4 sub-stepping on |dH| (DECISIONS 3, 2026-11-30: the device law is RK4 and the Python `JilesAthertonModel` now uses it; the unreachable forward-Euler C++ class in `magnetics/hysteretic_inductor.hpp` was deleted with that header on 2026-11-30); no separate BDF1 path near saturation (an engine change)
- [x] 1.4 Stamp through the existing inductor branch — flux state already in MNA; magnetization `M` is the extra device state. — DONE (2026-11-29, DECISIONS 1): one Newton flux branch on the saturable-inductor history, JA state `(H, M)` kept per entry (`pwl/interface_stamps.hpp` `accept_ja` / `capture_ja`), no dummy source; `python/tests/test_hysteretic_core_in_loop.py` (`test_handle_and_topology`: `bemf_source_id == -1`) passes on this head
- [x] 1.5 Output channels: `M`, `B`, `H`, `dM/dH` (instantaneous permeability). — partial (2026-11-29): `H`, `M`, `B` come from `HystereticInductor.bh_loop(res)` (a replay of the kernel's integrator), not as result channels; `dM/dH` is not exposed; 2026-12-11 (`feat/3.2-finish`): `bh_loop(res).dM_dH` is now the device law's slope at each sample in the direction H moves (`test_hysteretic_core_in_loop.py::test_the_replay_reports_the_laws_differential_susceptibility`: its step trapezoid matches the replayed ΔM/ΔH, median 1.6e-7, p99 5.1e-6, max 5.9e-3 at the turning points, at dt 5 µs; fuzz seeds 0..20 pass; flipping the direction fails it at 0.83). Still open: `M`, `B`, `H`, `dM/dH` as result channels (`res.v`/recorder rows), which is kernel recorder work; done 2026-12-11, narrowed by the maintainer under the owner's delegation of 2026-12-10 (the audit of 2026-12-10 asked the done criterion to say which is wanted): the channels are the replay's `bh_loop(res).H`, `.M`, `.B`, `.dM_dH`, one value per stored sample. A kernel recorder row would carry the same numbers (the replay runs the kernel's own integrator on the run's current) at a per-step cost on every run with the core, so it is not added
- [ ] 1.6 GoogleTest unit tests: linear-regime equivalence vs plain `Inductor`, analytical major-loop match within 5 %.
  (Reconciled 2026-11: core/tests/layer2/test_jiles_atherton_core.cpp
  tests monotonicity, inversion and parameter refusal, not equivalence
  with Inductor or a major-loop match.)

## 2. Python bindings + helpers

- [x] 2.1 No `add_hysteretic_inductor` binding needed for the post-processing path — `JilesAthertonModel` consumes the inductor current already in the state vector.
- [x] 2.2 `JilesAthertonParams` + material-name lookup (4 materials: `annealed_iron`, `si_steel_m19`, `ferrite_n87`, `permalloy`) shipped in `python/pulsim/hysteresis.py`.
- [x] 2.3 `fit_ja_from_bh_curve(B, H, p0=None, max_iter=400)` least-squares helper — uses `scipy.optimize.least_squares` with box constraints; falls back to a coordinate-descent loop when scipy is unavailable.
- [x] 2.4 Pre-fitted JA parameter sets for 4 representative materials shipped in `_REFERENCE_MATERIALS`. (Extending to all 6-8 Steinmetz-catalog materials is deferred — out-of-the-box parameters are typical only; precision design needs a refit.)
- [x] 2.5 pytest covering catalog lookup, state advancement, settled-loop sanity, high-c → reduced-loss monotonicity, fit round-trip — 7/7 pass locally in 1.5 s.

## 3. YAML support — deferred (waiting on the C++ device)

- [x] 3.1 Extend the YAML parser for `device_type: hysteretic_inductor`.
  (Reconciled 2026-11: loader type hysteretic_inductor (1.5.0).)
- [x] 3.2 Round-trip test: YAML → builder → simulate → expected hysteresis loop within 5 %. — checked 2026-12-05 (spec cleanup): `python/tests/test_hysteretic_core_in_loop.py::test_yaml_builds_the_in_loop_device` (the YAML run equals the builder run to 1e-9 of the peak; the builder run is held to a fine-step reference in `test_converges_with_dt_toward_a_fine_reference`)
  (Reconciled 2026-11, superseded 2026-12-05: at that date no test
  simulated a loop from YAML; the test above does. It compares the YAML
  run with the builder run and the builder run with a finer step of the
  same model within 2 %, not with an independent expected loop.)

## 4. Examples — deferred to v1.5.0 final

- [x] 4.1 `examples/scripts/run_saturable_reactor_hysteresis.py` — 50 Hz mains transformer with JA core; demonstrates residual-flux-driven inrush and B-H loop family. — done 2026-12-11 (`feat/3.2-finish`): the transformer's no-load primary (its magnetising branch: 230 V, 50 Hz, 350 turns on 20 cm² of `si_steel_m19`, 0.5 Ω winding) on the in-loop JA core; part 1 the loop family at 25/50/75/100/115 % of rated (rated: B_pk 1.48 T, loop 2052 J/m³; 115 %: magnetising current +71 % for +15 % voltage), part 2 the zero-crossing inrush from a demagnetised core (296.80 A) and from a +0.8 M_s remanence (533.04 A); five values guarded in `test_examples_claims.py` (a 1.48 → 1.38 T claim fails it); loop areas move 0.13 % at dt 5 µs. Review 2026-12-11: at the first 5 Ω the inrush was resistance-limited (V_pk/R = 65.05 A, remanence case at 99.6 % of it); at 0.5 Ω the cap is 650 A and the peaks sit at 46 % and 82 % of it, set by the core. The docstring says the `si_steel_m19` set gives μ_r ≈ 217 at rated flux (illustrative, not a datasheet M19)
  (Reconciled 2026-11: the inrush half ships as
  examples/scripts/run_saturable_reactor_inrush.py: 50 Hz, JA core,
  80 % residual M, inrush ratio 45.9x, B-H trace to CSV. It shows
  one loop settling, not a loop family.)
- [ ] 4.2 `examples/scripts/run_psfb_with_ja_transformer.py` — PSFB with JA transformer; compares average loss to Steinmetz / iGSE prediction.
  (Reconciled 2026-11: examples/scripts/run_psfb_ja_loss_analysis.py
  replays JA on a linear PSFB's magnetising current after the run and
  prints an iGSE figure from the circuit's B(t) beside it; the
  transformer is not hysteretic in the loop.)
  Tried 2026-12-11 (`feat/3.2-finish`, not shipped): that PSFB with an ideal 2:1 transformer
  and the in-loop JA core (ferrite N87 set, N = 6 on ETD49) across its primary, 1 ms. J-A loop
  loss 6.55 W at dt 50 ns, 6.89 W at dt 25 ns (5 % apart); iGSE on the run's B(t) 5.66 W
  (J-A / iGSE 1.16); B_pk 0.062 T. Not shipped because every variant prints warnings a shipped
  script may not: on the fixed engine 70 (dt 50 ns) / 11 (dt 25 ns) current cuts of `L_leak`,
  Newton re-steps, roundoff acceptances and "diode event iteration failed to settle"; a
  100 Ω / 1 kΩ damper across `L_leak` does not clear them; `engine='trbdf2'` aborts at t = 0
  ("Newton failed at t = 0.000000 with h already at h_min", worst at pri_pos). The v_m·i_m
  sample trapezoid read 7.16 W against the loop's 6.55 W: a switched-node sample integral,
  not a loss figure. Open: a warning-free in-loop PSFB (the trbdf2 start first)
- [x] 4.3 `examples/yaml/hysteretic_inductor_demo.yaml` — depends on YAML support.
  (Reconciled 2026-11: shipped as examples/hysteretic_inductor_demo.yaml;
  it loads and simulates as its header says: 0.06 s at dt = 2e-5,
  3001 samples.)

## 5. Docs — deferred to v1.5.0 final

- [x] 5.1 Extend `docs/v2/magnetic-models.md` with a JA section.
  (Done 2026-11-30: there is no `docs/v2/`; the page is `docs/magnetic-models.md` (in the mkdocs
  nav): the law, parameters, accuracy against a fine-step reference, a loop family whose block
  runs in test_doc_snippets.py with its expected output, limits.)
- [x] 5.2 Update the "magnetics" tutorial index page to link to the new section.
  (Done 2026-11-30: `docs/tutorials/09-magnetic-networks.md`, "Core loss in the loop", links
  `../magnetic-models.md#the-law`.)

## 6. Validation + release

- [x] 6.1 `openspec validate add-magnetic-hysteresis-jiles-atherton --strict` clean.
- [x] 6.2 Local pytest passes (7/7). Cross-platform CI pending PR.
- [x] 6.3 Ship in the 1.5.0 release (bundled with the other Phase 2 changes).
  (Reconciled 2026-11: the 1.5.0 CHANGELOG entry lists it (item 2.2).)
- [ ] 6.4 Archive: `openspec archive add-magnetic-hysteresis-jiles-atherton --yes`.
