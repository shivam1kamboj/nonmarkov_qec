# v2 run log — `nonmarkov_qec` 0.2.0 (correlation-aware decoder)

Branch: `v2-correlation-aware`.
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
  rounds=5 patch spans 37 moments (≈7.2 per round); d=3 spans 23. v1 prose ("3–5-cycle patch depth")
  conflates the two. v2 docs use "moment" explicitly.
- **F4 (packaging floor, pre-existing in 0.1.0).** `pymatching>=2.1` is not a working floor on Python 3.12:
  2.1.0 has no cp312 wheel and fails to build, and 2.2.0 installs alongside numpy 2 and fails in `decode_batch`
  ("resize only works on single-segment arrays"), breaking v1's own `test_sweep.py` (24 failures). Verified in a
  clean venv: pymatching 2.2.1 / 2.2.2 / 2.3.0 with `stim==1.15.0` → 141/141 pass. Fix: raise the floor to
  `pymatching>=2.2.1` for 0.2.0 (no behaviour change; the dev env runs 2.4.0).

- **F5 (design-note arithmetic).** The locked note calls the 5th point of `geomspace(0.55, 1.45, 9)` "multiplier 1.0
  (nearest the white-D0 threshold)". Its multiplier is 0.893; the 6th point (1.008) is the nearest to 1.0. The analysis
  uses the 5th point, as written. C3 is FAIL (NULL) under either reading (7 or 8 evaluable primary points, smallest
  one-sided p = 0.022, none significant after Holm). The locked note is left unedited.

## Phase log

| Date | Phase | Commit | Result | Notes |
|---|---|---|---|---|
| 2026-12-01 | §2 context | — | Done | Quotes + discrepancies posted in chat. HEAD at handoff `d5877f4` (CLAUDE.md says `a2fbf15`); untracked `Claude outputs/` left alone; `.venv` is Python 3.12.13 (CLAUDE.md says 3.13); stim 1.16.0, pymatching 2.4.0. |
| 2026-12-01 | P0 baseline | `d5877f4` | Green | `uv sync --all-extras`; ruff clean; mypy clean (17 files); pytest 74 passed (5.7 s). Timing: one d=5 `run_point` (OU τ_c=10, p_0=3.3e-3, shots=4000, n_traj=150) = **0.80 s** wall. 10 cores (4 performance). |
| 2026-12-01 | P1 spikes | — | Done | (i) Per-shot matching rebuild at d=5 via `Matching.from_check_matrix`: 0.03 ms; DEM build 0.3 ms; single decode 2 µs. (ii) `stim.Circuit.explain_detector_error_model_errors` exposes `noise_tag` → exact site→edge map via tagged analysis circuits. (iii) pymatching 2.4.0 exposes `enable_correlations` on `from_detector_error_model` / `decode_batch` (D3 feasible; 2.3 µs/shot at d=5). |
| 2026-12-01 | P1 lit check | — | Done | Literature verification (subagent), report in `scratch/lit_check.md` (gitignored). Key facts: Kam et al. correlations are **event-based** (pairwise / streaky), not rate modulation; their detrimental classes are syndrome-qubit and two-qubit-gate streaks; they test no correlation-aware decoder. PyMatching `enable_correlations` arrived in 2.3.0 (static DEM hyperedges only). Closest D2 antecedents: Huo & Li 2017 (GP), Nayak et al. 2026 (EM latent density); Aitchison et al. 2026 did oracle-vs-blind at matched mean. Gap is narrow: spectrum-informed **within-shot** smoother. |
| 2026-12-01 | P1 design note r1 | `4a74f41` | Committed | Draft for the verifier gate. |
| 2026-12-01 | P1 verifier gate | — | APPROVE WITH REQUIRED CHANGES | Independent verifier (fresh context), report in `scratch/verifier_design_note_review.md`. 0 blocking, 9 required, 9 suggestions. Resolutions in the table below; r2 committed next. |

### Verifier gate: resolution of required changes (r2)

| # | Finding | Resolution in r2 |
|---|---|---|
| 1 | ZZ-after-CX is graphlike, so D3 ≡ D0 (0/20,000 differences) | Confirmed analytically: CX·(I⊗Z)·CX = Z⊗Z, so `Z_cZ_t` after the CX equals `Z_t` before it. A2 is redefined as coupler-driven, **rate-correlated** two-qubit dephasing: two `Z_ERROR` sites per CX on the coupler row. D3 is dropped (no pymatching floor change), and a test asserts there are no hyperedges. |
| 2 | Clip-to-zero removes edges, which breaks V-c/V-d | Locked ε=1e-12 floor on edge probabilities for D1 and D2. `test_clip_policy` added. |
| 3 | V-d "exact" across two graph paths is fragile | D1 and D2 now share the `SiteEdgeMap` path, so V-d is exact by construction. The DEM-route comparison (V-c) asserts weights at rtol 1e-9 plus ≥ 99.9% prediction agreement. |
| 4 | E1–E3 were undefined | Experiment table added to §2. |
| 5 | Final MX data measurements were missing from the site table | All `MEASUREMENT_GATES` targets are now sites (α=0 except ancilla MR under A1). |
| 6 | C1 NaN loophole (never-crossing curves) | Locked mechanical grid extension (+3 geometric points, once) and `p_th < p_min` recording. Pilot re-run and escalation rule added. |
| 7 | C3 ill-conditioned | Evaluable requires denominator ≥ 4 se. Decision is the paired numerator test with Holm correction. R CI is reported as effect size. FAIL is split into NULL / PARTIAL. |
| 8 | Matched-marginal test was only statistical | `test_site_template_arm_independent` added (byte-identical template across arms, exact autocovariance(0) = σ²). |
| 9 | stim floor | `stim>=1.15` at P2. |

Suggestions adopted: edge-level LMMSE observation model; restated uniform-shift reasoning; Δp_th CI for C1(b) and a ρ-matched white comparator; sign-test fallback for sparse points; sparse G·y; E3 cut order; integer spawn keys and separate pilot seed; E4(ii) failure halts production; V-b chain length; `DeviceCalibration.from_series`.

| Date | Phase | Commit | Result | Notes |
|---|---|---|---|---|
| 2026-12-01 | P1 r2 re-check | `2cbdb89` | **GATE: APPROVED** | Same verifier: all nine findings RESOLVED. New text items N1 (a Z-check-ancilla Z is not a no-op except after the last CX; 24/36 sites at d=3, 140/200 at d=5 flip detectors), N2 (leftover r1 "ZZ" / per-site y_s text), N3 (two Z channels per CX target), N4 (Bernoulli edge-covariance MC test). All four applied in r3; no grid, criterion or test was relaxed. |
| 2026-12-01 | P1 r3 | `0fa64ae` | Committed | N1–N4 applied; design note locked. |
| 2026-12-01 | P2 placements | `94af12e`, `f24208f` | Green | `autocovariance` on all processes; `stim>=1.15`. `noise/placement.py`: A1/A2/A3 site templates, `sample_noise_field` (ρ=0 consumes the RNG exactly as v1), tagged analysis circuit. Matched-marginal tests: analytic arm-independence (exact) + empirical per placement. 177 dephasing sites, 24/80 couplers, 37 moments at d=5. |
| 2026-12-01 | P3 decoders + harness | `af23af0`, `6746ce9`, `fddafbd` | Green (128 passed) | LMMSE smoother with Riccati/RTS validation (V-b); `SiteEdgeMap` (V-c weights rtol 1e-9, ≥ 99.9% agreement), D1 oracle, D2 correlation-aware with leakage tests; `run_point_v2` bit-identical to v1 for white/OU at d=3,5 (E4(i)); paired stats, Holm, sign test, R bootstrap. |
| 2026-12-01 | P4 device API | (this commit) | Green (141 passed) | `LorentzianSumProcess` (NNLS PSD fit, default 5 log-spaced components/decade — finer than the 2.5/decade band rule because a measured S(f) need not be 1/f; recovers a 3-Lorentzian mixture's C(k) to 0.24% of C(0)), `DeviceCalibration` (+ `from_series`: mean, CV, exponential ACF fit with intercept), `from_device_calibration` → `NoiseModelConfig.run_point`; re-exported at top level. No `from_series` exists in `coherr_bench` to mirror (design note said "mirrors"); implemented from the spec. `test_psd_fit_recovers_mixture` tolerance read as 1% of C(0) (relative error at long lags, where C→0, is ill-posed). |
| 2026-12-01 | P5 pilot | — | Bracketed (no retry) | `scripts/v2_pilot.py`, white arms, D0, `geomspace(1e-3, 6e-3, 8)`, shots 2000, N_traj 40, base 20261130. White D0 p_th (95% CI): **V1** 3.164e-3 [2.979, 3.387] (sanity: overlaps v1's 3.35e-3); **A12** 1.581e-3 [1.480, 1.707] → **p̂ = 1.6e-3**; **A123-ρ0.5** 1.503e-3 [1.351, 1.721] → **p̂ = 1.5e-3**; **A123-ρ1.0** 1.438e-3 [1.330, 1.591] → **p̂ = 1.4e-3**. Production grids = p̂ × geomspace(0.55, 1.45, 9); E3 points p₀^Λ = 0.8e-3 / 0.75e-3 / 0.7e-3 (V1 1.7e-3). Timing (OU τ=20, full ladder, 8 concurrent workers): 6–9 µs/shot at d=3, 107–123 µs/shot at d=5. |
| 2026-12-01 | P5 sizing | — | Within budget | Projected CPU at full locked budgets: E1/E2 ≈ 9.7 ks, E4 ≈ 2.5 ks, E3 ≈ 9.2 ks → ≈ 21.4 ks ÷ 8 workers ≈ **45 min** ≪ 8 h. **No budget cuts.** Note: `Placement.label` prints ρ=1.0 as `A123-rho1` (cosmetic; same configuration as the design note's "A123-ρ1.0"). |
| 2026-12-01 | P6 arXiv re-check | — | No new prior art | Searches for spectrum-informed / correlated-noise matching decoders. Hits already in the design note: Bhardwaj et al. arXiv:2511.09491 (across-shot drift estimation), Aitchison et al. arXiv:2611.26506 (oracle vs blind at matched mean), Nickerson & Brown 2019. New but out of scope: arXiv:2610.26785 (X/Z correlated-matching reweighting below threshold; no temporal noise). The novelty statement stays narrow: a spectrum-informed **within-shot** LMMSE smoother. |
| 2026-12-01 | P5 E4 | (this commit) | **E4(ii) PASS** | `v2_production.py` stage E4 (513 s, 8 workers). V1 D0 thresholds vs v1 §6: white 3.314e-3 [3.198, 3.405] vs [3.24, 3.48]; τ_c=0.2 3.247e-3 [3.145, 3.321] vs [3.10, 3.29]; τ_c=200 3.347e-3 [3.215, 3.462] vs [3.20, 3.46] — all overlap. Production continues. Wall time is ≈1.65× the pilot projection (high-p₀ points decode slower), so the remaining E1/E2 + E3 take ≈1 h. |
| 2026-12-01 | P5 pause | — | Paused (Shivam's request) | E1/E2 stopped at 13/270 cells to free the laptop; those partial results are not written and will be re-run from scratch (results are seed-determined per cell, independent of worker count or order). E1/E2 and E3 to be run overnight via `--stage e12` then `--stage e3`. |
| 2026-12-02 | P5 E1/E2, E3 | (this commit) | Complete | E1/E2 1391 s, E3 747 s, 8 workers, full locked budgets. No arm needed the grid extension. |
| 2026-12-03 | P5 analysis | (this commit) | **C1 FAIL (headline A12), C2 PASS, C3 FAIL (NULL), C4 PASS, E4 PASS** | `scripts/v2_analysis.py`, criteria unchanged. C1 by configuration: A12 FAIL (no degradation: white 1.602e-3 [1.542, 1.657], τ_c=200 1.620e-3 [1.546, 1.688]); A123-ρ0.5 FAIL on (b) only (Δp_th CI at τ_c=0.2 is [−1.70e-4, −1.1e-6], just excluding 0), (a) holds; A123-ρ1.0 PASS (1.527e-3 → 1.166e-3). C3: 7/12 primary points evaluable, 0 significant. |
| 2026-12-03 | P5 null diagnostics | (this commit) | Post hoc, exploratory | Prompted by R = 0 exactly in A12. (1) `v2_null_diagnostic.py`: fresh seeds; D2 changes 0 of 600,000 predictions per A12 arm because first-pass matched edges raise their own probability. Removing that self-evidence changes 366–398 predictions with no net gain, so the null is not only self-confirmation. The shipped D2 is unchanged. (2) `v2_quasistatic_check.py`: averaging constant-rate p_L over a patch-wide Gaussian X predicts p_th = 1.172e-3 [1.144, 1.199] for ρ=1, τ_c→∞, against 1.166e-3 simulated at τ_c=200. Neither changes a locked verdict. |
| 2026-12-03 | P7 audit | (this commit) | PASS WITH FIXES, all applied | Fresh-context verifier recomputed all 20 blind thresholds, all 20 Λ values and the 12 primary recovery points from the raw CSVs, and re-derived every verdict: no numerical mismatch. 1 blocking (version bump), 6 required (wording, citations, merge before publish) and 3 suggestions. New test: `decode_batch` given the true rates equals the oracle shot for shot (d = 3, 5). |
| 2026-12-03 | Design note, editorial | (this commit) | Text only | Removed §7 and other references to material outside the library. No claim, grid or criterion changed. |
