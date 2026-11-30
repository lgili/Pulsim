# Decisions — add-magnetic-hysteresis-jiles-atherton

1. **Group 1 (the kernel device) is in scope for the coming release
   (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** It was "deferred to a follow-up release". The
   in-loop device already exists (`add_hysteretic_inductor`, one Newton
   flux branch with JA state `(H, M)`); task 1.4 is ticked on that
   evidence and `test_hysteretic_core_in_loop.py`. 1.3 (no BDF1 path) and
   1.5 (`H`, `M`, `B` only by `bh_loop` replay, no `dM/dH`) are partial.
