# Changelog

All notable changes to `nonmarkov_qec`. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[SemVer](https://semver.org/).

## [0.2.0] — 2026-12-03

v2: correlated matched-marginal noise placements, a decoder ladder, and a
device-calibration entry point. The v1 public API is unchanged, and with the
default placement and the blind decoder, v2 reproduces v1 output
bit-identically for the same seed (tested). Results: `docs/results_v2.md`.

### Results
- Correlated readout and two-qubit-gate rates alone do not move the threshold; noise shared across the patch lowers it
  (not a new effect; see Kam et al., arXiv:2410.23779, and `docs/results_v2.md`).
- The correlation-aware decoder shows no measurable recovery over the standard one. Claims C1 (headline
  configuration) and C3 fail; C2, C4 and the v1 regression pass.

### Added
- **Noise placements** (`nonmarkov_qec.noise.placement`): `Placement`
  (A1 modulated ancilla readout, A2 coupler-driven two-qubit dephasing, A3
  spatial common mode ρ), `compile_site_template`, `sample_noise_field`,
  `site_probabilities`, `inject_sites`, `analysis_circuit`,
  `field_covariance`, `mix_common_mode`. Matched-marginal property tested
  analytically (template byte-identical across arms) and empirically per
  placement.
- `autocovariance(lags)` closed forms on `OUProcess`, `SumOfOUProcess`,
  `WhiteNoiseProcess`.
- `LorentzianSumProcess`: weighted sum-of-OU with `from_psd` (NNLS fit of a
  sampled spectrum to log-spaced Lorentzians).
- **Decoders** (`nonmarkov_qec.decoders`): `SiteEdgeMap` (exact site→edge
  map from a tagged analysis circuit), `oracle_matching` (D1, true per-site
  priors), `CorrelationAwareDecoder` (D2: first-pass MWPM → edge-level LMMSE
  posterior from the known noise spectrum → reweighted second pass; uses
  only known statistics and the shot's own syndrome), and the smoother
  utilities `lmmse_posterior`, `ar1_filter_steady_state`,
  `ar1_smoother_steady_state`.
- **Paired harness** (`nonmarkov_qec.benchmarks`): `run_point_v2`,
  `run_sweep_v2`, `PointResult`, `DECODERS`, `point_seed`; paired statistics
  `paired_difference`, `one_sided_p`, `sign_test_p`, `holm`,
  `recovery_fraction` / `RecoveryEstimate`.
- **Device calibration**: `DeviceCalibration` (SI-unit parameter sheet, with
  `from_series` fitting p, m, τ_c from a calibration time series),
  `from_device_calibration` → `NoiseModelConfig.run_point`; re-exported at
  the top level (`nonmarkov_qec.from_device_calibration`).
- Production drivers `scripts/v2_pilot.py`, `scripts/v2_production.py`,
  `scripts/v2_analysis.py`, and the post-hoc `scripts/v2_null_diagnostic.py` and
  `scripts/v2_quasistatic_check.py`; raw and summary CSVs and figures in
  `docs/figures/v2/`.
- Design note `docs/v2_design_note.md` (claims and grids locked before any
  production run) and run log `docs/v2_run_log.md`.

### Changed
- Dependency floors: `stim>=1.15` (tagged noise instructions, needed by the
  site→edge map); `pymatching>=2.2.1` (2.1.x has no Python 3.12 wheel and
  2.2.0 fails under numpy 2 — this also affected 0.1.0).
- `run_point` docstring corrected: trajectory rows cover all qubits
  (ancillas included) and column 0 is used.

### Documentation
- v1 framing corrected: v1's gate dephasing also acts on ancillas (96 of 177
  modulated sites at d=3 are on ancillas), so v1 already carries
  per-qubit-independent correlated *effective* measurement errors on
  X-ancillas. v1 is described as *consistent with* the non-detrimental class
  of Kam et al. (QST 10, 035060, 2025), not a reproduction of it.
- The harness clock is one circuit moment (TICK), not one QEC round.

## [0.1.0] — 2026-07-30

First release: OU and sum-of-OU (1/f) noise generators with a matched white
baseline, trajectory → `Z_ERROR` injection, bit-flip / phase-flip / Shor and a
parameterized rotated surface code, PyMatching MWPM decoder, two-layer
Monte Carlo harness, bootstrap crossing-threshold extractor, and the
headline result: the matched-marginal surface-code threshold is invariant
in τ_c under per-qubit-independent gate dephasing (`docs/results.md`).
