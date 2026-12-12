## 1. Implementation
- [x] 1.1 Record a gate edge's right limit on every restart path of a circuit without a stateful device (back-substitution, short-probe fallback)
- [x] 1.2 Record it at a step-boundary or tick edge (no post-edge row) for stateful circuits too
- [x] 1.3 `probe_rows` in the C++ result, kept by `decimate_accepted` and the dropped-sample path; bound as a per-row bool
- [x] 1.4 The Python views carry `probe_rows`
- [x] 1.5 Start-settle and chatter-break right limits
- [x] 1.6 `edge_limits` keyword (opt-out; the cost is above 2 % of wall)
- [x] 1.7 Tests: `python/tests/test_trbdf2_event_limits.py` (the reviewer's five gaps, equality with dsed on six circuits, every mask change of the reference runs reported)
- [x] 1.8 Docs (`docs/solvers.md`), stubs, CHANGELOG
