# v2 results: correlated noise placements and a correlation-aware decoder

**Summary.** v2 asks two questions. Does temporally correlated noise lower the surface-code memory threshold when it
acts at the places Kam et al. [1] found harmful? And can a decoder that knows the noise spectrum recover the loss?
Every comparison holds each error location's marginal rate distribution fixed, so only the correlations differ.

1. **Correlated readout and two-qubit-gate rates alone do not move the threshold.** It is
   1.60×10⁻³ [1.54, 1.66] with white noise and 1.62×10⁻³ [1.55, 1.69] at `τ_c = 200` moments.
2. **A noise component shared by the whole patch does lower it**, from 1.53×10⁻³ [1.46, 1.62] to 1.17×10⁻³ [0.95, 1.26]
   when the noise is fully shared. A model with a single random error rate per shot predicts 1.17×10⁻³.
3. **The correlation-aware decoder recovers nothing measurable.** It is also never worse than the standard decoder
   beyond the locked 4σ limit.

The claims and grids were locked in the [design note](v2_design_note.md) before any production run. Two of the four
claims fail, and both are reported as failures. The degradation is not a new effect: logical error rates under random
error rates have been studied before [6]. Item 1 does not contradict Kam et al., who use a different correlation model ([§5](#5-relation-to-kam-et-al)).

## 1. Verdicts

| Claim | Criterion (short form) | Verdict |
|---|---|---|
| **C1** degradation | `τ_c = 200` threshold CI entirely below the white CI, and the `τ_c = 0.2` shift consistent with 0 | **FAIL** (headline config A12). A123-ρ0.5: FAIL. A123-ρ1.0: PASS |
| **C2** ordering | `p_L` oracle ≤ aware ≤ blind, within 4σ, at every point | **PASS** (0 violations in 620 tests) |
| **C3** recovery | aware decoder significantly better than blind at every evaluable primary point | **FAIL (NULL)**: 0 of 7 significant |
| **C4** no harm | aware decoder not worse than blind where correlations are absent or weak | **PASS** |
| **E4** regression | v2 reproduces v1 | **PASS** (bit-identical per seed; all three thresholds overlap v1's) |

A123-ρ0.5 fails C1 narrowly. Its threshold does drop at long `τ_c`, but at `τ_c = 0.2` the shift's CI is
[−1.70, −0.01]×10⁻⁴, which just excludes zero.

## 2. Method

**Noise.** Each error location has probability `p = clip(p_b + α X, 0, 1)` with `α = m p_b/σ`, `m = 0.5` and
`X ~ N(0, σ²)`. The process `X` is white or Ornstein–Uhlenbeck with correlation time `τ_c`, in circuit moments
(a d = 5 patch lasts 37). Its marginal is the same in every arm, and tests check this for each placement.

| Configuration | What is modulated |
|---|---|
| **V1** | Gate dephasing, with an independent `X` per qubit (the v1 model) |
| **A12** | V1, plus ancilla readout (A1) and coupler-driven two-qubit-gate dephasing (A2) |
| **A123-ρ** | A12, with a fraction ρ of the variance of `X` shared by the whole patch (A3) |

**Decoders.** All three decode the same sampled syndromes.

- **D0, blind:** matching (MWPM) with constant average rates, as in v1.
- **D1, oracle:** matching with the true rates of each noise realization. It is not physical; it marks how much better
  rate knowledge could make a matching decoder.
- **D2, aware:** decodes once, uses the matched edges and the known noise spectrum to estimate the rates (a linear
  minimum-mean-square-error estimate), then decodes again with updated weights. It sees only that shot's syndrome.

**Statistics.** Rotated surface code, X-basis memory, d = 3 and 5, `rounds = d`. Each point uses 4000 shots on each of
150 noise trajectories (100 for white). Thresholds are d = 3/5 crossings with bootstrap 95% CIs, as in v1. All base
rates equal `p_0`. A-configuration thresholds are lower than V1's because A2 adds error locations, so compare white
with correlated noise *within* a column.

## 3. Thresholds and suppression

Blind-decoder thresholds (×10⁻³, 95% CI):

| `τ_c` | V1 | A12 | A123-ρ0.5 | A123-ρ1.0 |
|---|---|---|---|---|
| white | 3.31 [3.20, 3.41] | 1.60 [1.54, 1.66] | 1.62 [1.57, 1.71] | 1.53 [1.46, 1.62] |
| 0.2 | 3.25 [3.14, 3.32] | 1.63 [1.58, 1.67] | 1.55 [1.49, 1.60] | 1.53 [1.38, 1.68] |
| 2 | 3.23 [3.09, 3.34] | 1.55 [1.52, 1.60] | 1.50 [1.41, 1.62] | 1.39 [1.32, 1.60] |
| 20 | 3.25 [3.11, 3.34] | 1.57 [1.51, 1.63] | 1.39 [1.25, 1.56] | 1.20 [1.12, 1.33] |
| 200 | 3.35 [3.21, 3.46] | 1.62 [1.55, 1.69] | 1.40 [1.12, 1.52] | 1.17 [0.95, 1.26] |

![Thresholds against correlation time](figures/v2/thresholds_vs_tau.png)

Below threshold, the suppression factor `Λ = p_L(d=3)/p_L(d=5)` shows the same pattern (blind decoder; 20,000 shots on
each of 200 trajectories, 100 for white, at about half the white threshold):

| `τ_c` | V1 | A12 | A123-ρ0.5 | A123-ρ1.0 |
|---|---|---|---|---|
| white | 1.87 [1.80, 1.94] | 1.93 [1.85, 2.02] | 1.94 [1.82, 2.07] | 2.16 [1.96, 2.37] |
| 0.2 | 1.87 [1.82, 1.92] | 1.88 [1.82, 1.93] | 1.94 [1.85, 2.04] | 2.18 [2.05, 2.32] |
| 2 | 1.81 [1.76, 1.87] | 1.89 [1.84, 1.95] | 1.91 [1.78, 2.05] | 1.88 [1.73, 2.05] |
| 20 | 1.85 [1.77, 1.93] | 1.87 [1.81, 1.94] | 1.81 [1.59, 2.05] | 1.75 [1.50, 2.05] |
| 200 | 1.83 [1.74, 1.93] | 1.89 [1.81, 1.97] | 1.66 [1.43, 1.94] | 1.50 [1.24, 1.81] |

![Suppression factor against correlation time](figures/v2/lambda_vs_tau.png)

**Why shared noise hurts.** When `X` is shared and slow, every location in a shot has the same random rate. Logical
error rates grow faster than linearly in `p`, and faster at d = 5 than at d = 3. Averaging over the random rate
therefore raises `p_L` more at d = 5, and the crossing moves down. The design note predicted this before the run.

As a post-hoc check, we averaged simulated constant-rate results over a Gaussian rate, with no temporal process
involved. This gives a threshold of 1.17×10⁻³ [1.14, 1.20], against 1.17×10⁻³ simulated at `τ_c = 200`.

## 4. Decoder recovery

The recovery fraction is `R = (p_L^D0 − p_L^D2)/(p_L^D0 − p_L^D1)`: 0 means no better than blind, 1 means as good as the
oracle. These are the locked primary points (d = 5). A point is evaluable if the oracle's gain is at least 4 standard
errors.

| Configuration | `τ_c` | `p_0` (×10⁻³) | Oracle gain (×10⁻⁵) | `R` [95% CI] | Evaluable |
|---|---|---|---|---|---|
| A12 | 20 | 1.43 | 53.2 ± 6.4 | 0 | yes |
| A12 | 200 | 1.43 | 53.7 ± 6.2 | 0 | yes |
| A12 | 20 | 0.80 | 9.8 ± 1.1 | 0 | yes |
| A12 | 200 | 0.80 | 10.0 ± 1.0 | 0 | yes |
| A123-ρ0.5 | 20 | 1.34 | 21.0 ± 5.3 | −0.02 [−0.10, 0.03] | no |
| A123-ρ0.5 | 200 | 1.34 | 35.7 ± 6.0 | 0.01 [−0.03, 0.05] | yes |
| A123-ρ0.5 | 20 | 0.75 | 6.6 ± 0.9 | 0.02 [0.00, 0.03] | yes |
| A123-ρ0.5 | 200 | 0.75 | 5.9 ± 1.0 | −0.03 [−0.06, −0.00] | yes |
| A123-ρ1.0 | 20, 200 | 1.25, 0.70 | ≤ 9.0 | unresolved | no |

In A12 the two decoders made the same number of errors on every trajectory at these points, so `R` is exactly 0 and its
bootstrap CI has no width.

![Recovery fraction against correlation time](figures/v2/recovery_vs_tau.png)

There are two separate reasons for the null:

- **With fully shared noise, where the threshold drops most, knowing the rates barely helps.** A patch-wide rate change shifts all matching weights
  almost equally. Even the oracle decoder leaves the ρ = 1, `τ_c = 200` threshold at 1.17×10⁻³.
- **Where knowing the rates helps, one shot reveals too little.** In A12 the oracle lowers `p_L` by about 5%. But a
  shot contains only a few faults, and each one moves the estimated rates only slightly.

**Was it a bug?** An exact zero is suspicious, so we ran a post-hoc diagnostic on fresh seeds
(`scripts/v2_null_diagnostic.py`):

- As shipped, D2 changed 0 of 600,000 predictions in each A12 arm. The first pass's matched edges raise their own
  estimated rates, so the second pass confirms the first.
- Removing that self-evidence changed 366 and 398 predictions, with no net gain. In all four ρ > 0
  arms the decoder did worse on average, significantly so in one (ρ = 1, `τ_c = 20`).
- A unit test confirms that D2, given the true rates, reproduces the oracle's predictions shot for shot.

So self-confirmation is a real weakness of this algorithm, but removing it does not produce a gain. This does not show
that no single-shot decoder could do better.

## 5. Relation to Kam et al.

Kam et al. [1] report that "streaky" correlations on syndrome qubits and two-qubit gates are detrimental. Their
correlations link error *events*: one event affects a qubit or gate for several consecutive rounds. Here the
correlation is in the error *rate*, which at `m = 0.5` links events only weakly. A12 puts rate correlations at their
harmful locations and finds no threshold shift. That is **not** a re-run of their model and does not contradict it. It
suggests that the location alone is not enough, and that the strong event-level correlation matters.

This also corrects the v1 documentation. v1 was described as having uncorrelated readout, but its dephasing also acts on
ancillas (96 of 177 modulated sites at d = 3), so X-ancilla outcomes already carried correlated errors. v1 is
*consistent with* Kam et al.'s benign class, not a reproduction of it. The v1 numbers are unaffected.

## 6. Limitations

- **Two distances only.** The d = 3/5 crossing is a finite-size estimate, not an asymptotic threshold.
- **Dephasing and readout errors only.** There is no depolarizing noise, leakage or coherent error.
- **One modulation depth.** All runs use `m = 0.5` with single-OU noise.
- **One decoder design.** D2 uses a single reweighting pass and one shot. Estimating rates across many shots, as in
  [2–5], was excluded by design and is the natural next step for slow drift.

## 7. Deviations from the design note

- **Primary point label.** The note calls the 5th grid point "multiplier 1.0"; its multiplier is 0.89. The analysis uses
  the 5th point. C3 is also null at the 6th point, which is the closest to 1.0.
- **Sparse-point test (C2).** The sign test uses disagreements netted per trajectory instead of pooled per shot, because
  the stored data are per-trajectory counts.
- **Post-hoc work.** The quasi-static check and the null diagnostic were written after the verdicts were known, and
  neither changes one.

The [run log](v2_run_log.md) has the full record, including flags F1–F5.

## 8. Reproducing

```bash
uv run python scripts/v2_production.py
uv run python scripts/v2_analysis.py
uv run python scripts/v2_null_diagnostic.py
uv run python scripts/v2_quasistatic_check.py
```

The production run takes about 45 minutes on 8 worker processes, and the other scripts take a few minutes in total. Raw
and summary data, the claim verdicts (`claims.json`) and the figures are in `docs/figures/v2/`.

## References

1. J. F. Kam, S. Gicev, K. Modi, A. Southwell, M. Usman, "Detrimental non-Markovian errors for surface code memory,"
   *Quantum Sci. Technol.* **10**, 035060 (2025). [arXiv:2410.23779](https://arxiv.org/abs/2410.23779). Code:
   [corrqec](https://github.com/jkfids/corrqec).
2. M.-X. Huo, Y. Li, "Learning time-dependent noise to reduce logical errors: real time error rate
   estimation in quantum error correction," *New J. Phys.* **19**, 123032 (2017).
   [arXiv:1710.03636](https://arxiv.org/abs/1710.03636).
3. S. T. Spitz et al., "Adaptive Weight Estimator for Quantum Error Correction in a Time-Dependent Environment,"
   *Adv. Quantum Technol.* **1**, 1800012 (2018). [arXiv:1712.02360](https://arxiv.org/abs/1712.02360).
4. Bhardwaj et al., "Adaptive Estimation of Drifting Noise in Quantum Error Correction" (2025).
   [arXiv:2511.09491](https://arxiv.org/abs/2511.09491).
5. Wang et al., "DGR: Tackling Drifted and Correlated Noise in Quantum Error Correction via Decoding Graph
   Re-weighting" (2023). [arXiv:2311.16214](https://arxiv.org/abs/2311.16214).

6. Aitchison, English, Béri, Williamson, McLauchlan, "When the Noise Gets Noisy: Quantum Error Correction with
   Disordered Noise and Misinformed Decoding" (2026). [arXiv:2611.26506](https://arxiv.org/abs/2611.26506).

The full prior-art discussion is in the [design note, §8](v2_design_note.md#8-prior-art--attribution).
