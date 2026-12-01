# Decisions — add-long-simulation-stress

1. **Tasks 6.1 / 6.2 struck (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** There is no
   `closed_loop_dashboard.py` (no `*dashboard*` file in the tree) and none
   is built; the long cases stay behind the slow marker. No stored
   baselines: every check compares with a closed form or an invariant.

## 2026-11-30 (after archiving; base spec `openspec/specs/benchmark-suite` edited directly)

- **"Many-Device Scalability" names what exists.** The spec named an
  `mmc_8cell_chain` benchmark with a manifest runtime budget; neither
  exists (task 4.1's YAML was never created: the case is the pytest
  `test_mmc_8cell_chain_mean_current_and_determinism`). Wall-clock
  assertions are banned in the suite, so the requirement now names the
  pytest case (exact mean-current identity, bit-identical rerun) and
  cites the executed `probes/mmc_scaling.py` table in FINDINGS.md as the
  scaling evidence.
