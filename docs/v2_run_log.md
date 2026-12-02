# v2 run log — `nonmarkov_qec` 0.2.0 (correlation-aware decoder)

Branch: `v2-correlation-aware`. Runner prompt: `~/supporting_docs_projects/nonmarkov_qec/nonmarkov_qec_v2_runner_prompt.md`.
Design note: `docs/v2_design_note.md`.

## ESCALATIONS

_None._

## FLAGS

- **F1 (framing, v1 docs; not a code defect).** `CLAUDE.md`, `docs/results.md`, and the README describe the v1
  placement as "data-gate dephasing … with uncorrelated readout" and say the correlated-syndrome structures lie
  "outside v1's noise placement". In code, `DATA_GATES` is a *gate-type* set (H, CX, …): `Z_ERROR` is appended to
  **every target of those gates, ancillas included**. Verified: at d=3, 96 of 177 trajectory-modulated `Z_ERROR`
  sites sit on ancilla qubits. An ancilla Z between the two Hadamards of an X-stabilizer extraction flips the `MR`
  outcome, so v1 already contains per-qubit-independent, temporally correlated *effective* measurement errors on
  X-ancillas. The readout flip probability `p_meas` itself is constant. v1 numbers are unaffected. Handled in the v2
  design note (§1, §3) and to be corrected in `results_v2.md` / README / `CLAUDE.md` at P6.
- **F2 (stale docs).** `run_point` docstring says trajectory rows are "data qubits" and that the index-0 column is
  dropped; the code uses all `n_qubits` rows and keeps column 0. `benchmarking.md` §2 step 3 says "d^2 data qubits".
  `noise_model.md` (draft) still describes the constant-`p_0` baseline. Docstring fix lands with P3 (no behavior change).
- **F3 (units).** The harness clock is one circuit *moment* (TICK interval, `dt = 1`), not one QEC round. A d=5,
  rounds=5 patch spans 37 moments (≈7.2 per round); d=3 spans 23. v1 prose ("3–5-cycle patch depth") and the v1
  notebook ("1 / QEC cycle") conflate the two. v2 docs use "moment" explicitly.

## Phase log

| Date | Phase | Commit | Result | Notes |
|---|---|---|---|---|
| 2026-12-01 | §2 context | — | Done | Quotes + discrepancies posted in chat. HEAD at handoff `d5877f4` (CLAUDE.md says `a2fbf15`); untracked `Claude outputs/` left alone; `.venv` is Python 3.12.13 (CLAUDE.md says 3.13); stim 1.16.0, pymatching 2.4.0. |
| 2026-12-01 | P0 baseline | `d5877f4` | Green | `uv sync --all-extras`; ruff clean; mypy clean (17 files); pytest 74 passed (5.7 s). Timing: one d=5 `run_point` (OU τ_c=10, p_0=3.3e-3, shots=4000, n_traj=150) = **0.80 s** wall. 10 cores (4 performance). |
| 2026-12-01 | P1 spikes | — | Done | (i) Per-shot matching rebuild at d=5 via `Matching.from_check_matrix`: 0.03 ms; DEM build 0.3 ms; single decode 2 µs. (ii) `stim.Circuit.explain_detector_error_model_errors` exposes `noise_tag` → exact site→edge map via tagged analysis circuits. (iii) pymatching 2.4.0 exposes `enable_correlations` on `from_detector_error_model` / `decode_batch` (D3 feasible; 2.3 µs/shot at d=5). |
