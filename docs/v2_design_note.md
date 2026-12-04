# `nonmarkov_qec` v2 — design note: detrimental correlated placements and a correlation-aware decoder

**Status:** **APPROVED** (r3). The independent verifier gate (`DESIGN_NOTE_GATE = auto`) approved r1 with required changes; r2 resolved all nine; the r2 re-check found them RESOLVED and returned GATE: APPROVED. r3 applies the re-check's text fixes N1–N4. The record is in `docs/v2_run_log.md`.
**Discipline:** design-note-first. No implementation code lands before this note is committed and approved.
**Suite position:** library 3 of 3 (`nonmarkov_qec` v1 → `coherr_bench` → `nonmarkov_qec` v2). It follows the 8-section template of `coherr_bench/docs/design_note.md`.
**Backward compatibility (hard requirement):** with every new placement off and the blind decoder selected, v2 reproduces v1 **bit-identically for the same seed**. No v1 signature or default changes.

---

## Notation

| Symbol | Meaning | Units |
|---|---|---|
| $d$ | Code distance (odd). Rounds $= d$ (square space-time patch, as in v1). | — |
| $k$ | Circuit **moment** index (one TICK interval). The harness clock is `dt = 1` per moment. | moments |
| $n_\text{mom}$ | Moments per patch: TICK count $+1$. $n_\text{mom} = 23$ at $d=3$ and $37$ at $d=5$ (about 7.2 moments per QEC round at $d=5$). | moments |
| $q$ | Physical-qubit index (data **and** ancilla), $0 \le q < 2d^2-1$. | — |
| $e$ | Coupler index: one per unordered CX pair $(a,b)$ appearing in the circuit. There are 24 at $d=3$ and 80 at $d=5$. | — |
| $r$ | Row of the noise field: a qubit row ($r=q$) or a coupler row ($r = n_\text{qubits}+e$). | — |
| $X_r(k)$ | Zero-mean stationary Gaussian noise trajectory on row $r$. | (σ units) |
| $\sigma$ | Stationary standard deviation of every row, fixed to 1. It cancels exactly; it is a pure normalization. | — |
| $c(\Delta)$ | Normalized autocorrelation of the temporal process, $c(0)=1$. | — |
| $\tau_c$ | OU correlation time. | moments |
| $\rho$ | Common-mode (spatial) correlation fraction, $\rho \in [0,1]$. | — |
| $m$ | Modulation depth, $\mathrm{std}(p)/\mathrm{mean}(p)$. Fixed at $m=0.5$ (v1 value). | — |
| $p_0$ | Base per-gate dephasing probability (the x-axis of every threshold plot). | prob. |
| $p_{\text{meas},0}$, $p_{2q,0}$ | Base readout-flip and base A2 (coupler-driven two-qubit-gate dephasing) probabilities. Both default to $p_0$ (a uniform single-rate model, as in v1). | prob. |
| $s$, $\mathcal S$ | A noise **site**, and the set of all sites. A site is one error instruction, located by its kind, row and moment. | — |
| $p_b(s)$, $\alpha_s$ | Base probability of site $s$; its sensitivity $\alpha_s = m\,p_b(s)/\sigma$ ($\alpha_s = 0$ for an unmodulated site). | prob., prob./σ |
| $p_s$ | Realized probability of site $s$: $p_s = \mathrm{clip}(p_b(s) + \alpha_s X_{r(s)}(k_s), 0, 1)$. | prob. |
| $A$ | Site→edge incidence matrix of the matching graph. $A_{es}=1$ if site $s$'s fault, after decomposition, contains matching edge $e$. | — |
| $p_e$, $w_e$ | Matching-edge probability (an XOR combination of its sites) and its MWPM weight $\ln[(1-p_e)/p_e]$. | prob., — |
| $y_e$, $\hat p_s$ | Per-shot matched-edge indicator for edge $e$ (the first-pass evidence), and D2's posterior-mean estimate of $p_s$. | —, prob. |
| D0 / D1 / D2 | The three decoders: blind (v1), oracle, and correlation-aware. A fourth, static correlated matching (D3), was considered and dropped (§3.4). | — |
| $p_L$, $p_\text{th}$ | Logical error rate under the noise *process*, $\mathbb E_X[p_L(X)]$; and the $d=3/d=5$ crossing threshold. | prob. |
| $R$ | Recovery fraction $(p_L^{D0}-p_L^{D2})/(p_L^{D0}-p_L^{D1})$. | — |
| $\Lambda$ | Sub-threshold suppression $p_L(d{=}3)/p_L(d{=}5)$ at a fixed $p_0$. | — |

**Two clocks, again.** The noise clock is the circuit moment, not the QEC round. Every $\tau_c$ in this note is in moments. v1's prose ("3–5-cycle patch depth") and the v1 notebook ("1 / QEC cycle") blur the two; v2 says "moment" everywhere (run-log flag F3).

---

## 1. Motivation & physics

**The v1 result, and why it was null.** v1 found the surface-code memory threshold is *invariant* under matched-marginal temporally correlated dephasing. Across $\tau_c = 0.2 \to 200$ moments every OU threshold sat inside the white 95% band, about $p_\text{th}\approx 3.3\times10^{-3}$. The v1 discussion traces the null to self-averaging. A memory failure needs a *spatial* chain across the patch. Temporal clustering on one qubit raises that qubit's rate without building chains. The only rate-fluctuation mechanism that moves $p_L$ at a fixed marginal is the convexity (Jensen) gap $\mathbb E_X[p_L(X)] > p_L(\mathbb E X)$. That gap needs fluctuations in the *patch-aggregated* rate that persist over the decoding window. With independent rows, those aggregated fluctuations shrink as $1/\sqrt{\#\text{rows}}$.

**A correction to the v1 framing (run-log flag F1).** v1 is described as "data-gate dephasing … with uncorrelated readout." In the code, `DATA_GATES` is a set of *gate types* (H, CX, …). `Z_ERROR` is applied to **every** target of those gates, ancillas included: at $d=3$, 96 of 177 modulated sites are on ancillas. A Z error on an X-ancilla between its two Hadamards flips the `MR` outcome. v1 therefore *already* carries per-qubit-independent, temporally correlated **effective measurement errors** on X-ancillas. Only the readout flip probability is constant. This sharpens the v1 conclusion: per-qubit-independent temporal correlation on ancilla dephasing *is* benign at matched marginals. v2 has to go beyond it. The v1 numbers are unaffected. The framing is corrected in `results_v2.md`, the README and `CLAUDE.md`.

**What v2 adds.** Three composable placements. The v1 gate-dephasing placement stays on in every v2 configuration and remains the default.

- **A1 — readout modulation.** The `MR` flip probability tracks the ancilla's own trajectory: $p_\text{meas}(k) = \mathrm{clip}(p_{\text{meas},0} + \alpha_m X_q(k), 0, 1)$. Ancilla dephasing during the round is *already* modulated by the v1 path (F1). A second ancilla-dephasing channel would double-count it, so v2 adds none.
- **A2 — coupler-driven two-qubit-gate dephasing.** After every CX on pair $(a,b)$, apply `Z_ERROR(p_2q(k))` to **both** $a$ and $b$, as two sites with a common rate. $p_{2q}(k)$ is driven by a **per-coupler** trajectory $X_e(k)$, a separate row of the noise field. That row is shared by every use of the same pair across rounds (it is a property of the physical coupler). So the two qubits of a gate have *rate-correlated* errors, and the gate's errors are correlated in time through its coupler. (An event-correlated `Z_a Z_b` was considered and rejected; §3.2 explains why.)
- **A3 — spatial common mode.** Every row is $X_r(k) = \sqrt\rho\,X_c(k) + \sqrt{1-\rho}\,X^\text{ind}_r(k)$. $X_c$ is one shared process of the same type as the independent parts. The white arm mixes white components.

**Expected physics, stated before any data (falsifiable).**

1. *Event correlation under rate modulation is weak.* For one row, two fault indicators at moments $k, k'$ have $\mathrm{Cov}/p_b^2 = m^2 c(|k-k'|) \le m^2 = 0.25$. So A1 and A2 at $\rho=0$ do **not** produce long error streaks. Doubly stochastic Pauli noise at $m=0.5$ stays nearly independent at the level of events. This is the key modelling difference from Kam et al. (§8). They correlate error **events**: a "streak" maximally mixes a syndrome qubit or a CNOT pair for $t$ consecutive rounds, with probability $\propto t^{-n}$. That is maximal event correlation, and it is detrimental on syndrome qubits and two-qubit gates. Here the same *locations* are correlated through a **rate**, at bounded event correlation. Prediction: at $\rho=0$, A1+A2 shift the threshold little, if at all. C1 is therefore a genuine test of whether Kam et al.'s detrimental *locations* stay detrimental under rate modulation. It is **not** a re-run of their noise model. A null here does not contradict them; it shows the harm needs event-level streaks.
2. *Common-mode quasi-static noise has a convexity tax no decoder can recover.* At $\rho=1$ and $\tau_c \gg n_\text{mom}$, every site in a shot shares one rate $p_0(1+mZ)$, $Z\sim\mathcal N(0,1)$. In the low-$p$ regime $p_L \propto p^{t_d}$ with $t_d=(d+1)/2$. Then $p_L \to p_L\cdot\mathbb E[(1+mZ)^{t_d}]$: a factor $1+m^2 = 1.25$ at $d=3$ and $1+3m^2 = 1.75$ at $d=5$. The predicted asymptotic $\Lambda$ ratio is $\Lambda_\text{corr}/\Lambda_\text{white} \to (1+m^2)/(1+3m^2) = 0.714$. That is an upper bound on the effect: near threshold the effective exponents are smaller. The threshold should therefore drop at large $\tau_c$ and $\rho\to1$. But a *uniform* rate shift changes every MWPM weight by the same additive constant, and MWPM is nearly invariant to that. So D1 should gain little over D0 and $R$ may be ill-conditioned there. The degradation would be mostly a convexity tax, not a decoder failure. Precisely: a common rate factor $\lambda$ adds the *same constant* $-\ln\lambda$ to every edge weight ($w_e\approx-\ln p_e$). That is not a symmetry of MWPM, which is invariant under multiplying all weights, not under adding to each one: it shifts preference between corrections with different edge counts. The competing near-minimal corrections that decide a logical failure differ by few edges, so the effect is *expected* to be small. It is an expectation, measured as the D1−D0 gap, not a theorem.
3. *What one shot can teach a decoder.* A $d=5$ shot near threshold contains about $|\mathcal S|\,p_0 \approx 4$–5 faults over about 2k sites, roughly 0.1–0.2 faults per row. Per-row posteriors barely move. The common mode is the only component that one shot estimates with useful precision. This is a stated ceiling on D2 under the leakage rule (§3.6): recovery is expected to be small. A null C3 is a legitimate outcome.

---

## 2. Claims ledger (locked)

Every claim is falsifiable, and its criterion is locked here **before any production run**. "Grid point" means one (configuration, arm, $d$, $p_0$) cell. Statistics are computed over trajectories (the Layer-2 units). Each trajectory's rate already folds in Layer-1 shot noise.

### Experiments

| ID | Question | Configurations × arms | Measured | Claims |
|---|---|---|---|---|
| **E1** | Does matched-marginal correlation degrade the D0 threshold? | A12, A123-ρ0.5, A123-ρ1.0 × {white, τ_c ∈ {0.2, 2, 20, 200}} × d∈{3,5} × 9-point $p_0$ grid | $p_\text{th}^{D0}$ per arm | C1 |
| **E2** | How much does each decoder recover? | same cells as E1 (paired: one syndrome set, all decoders) | $p_L$, $p_\text{th}$ per decoder; $R$ per point | C2, C3, C4 |
| **E3** | Sub-threshold suppression | each configuration incl. V1 × all arms × d∈{3,5} at $p_0^\Lambda$ | $\Lambda$ per decoder; $R$ at $p_0^\Lambda$ | C2, C3 |
| **E4** | Regression and limits | V1 × all arms × d∈{3,5} × v1 $p_0$ grid; plus the bit-identity unit test | $p_\text{th}$ vs v1 table; D2 vs D0 | E4, C4 |

E1 and E2 are the same production run analysed two ways.

**Comparator for $\rho>0$:** the white arm of the *same* configuration, i.e. a ρ-matched white arm whose common mode is white. C1 therefore isolates temporal memory at fixed spatial structure.

### C1 — Reproduction of degradation (D0)

For each correlated configuration (A12, A123-ρ0.5, A123-ρ1.0; see §2.5), with the blind decoder D0:

- **PASS** if both of these hold:
  - **(a)** at $\tau_c = 200$, the OU threshold's 95% CI lies **entirely below** the white threshold's 95% CI (non-overlapping);
  - **(b)** at $\tau_c = 0.2$, the 95% CI of $\Delta p_\text{th}$ includes 0 (return to white).
- **FAIL** if both crossings are resolved and (a) or (b) does not hold.
- **INCONCLUSIVE** if fewer than 90% of bootstrap resamples produce a crossing in a needed arm after the extension rule below.

**Unbracketed crossings (locked rule).** If an arm's $g(p_0)=p_L^{d=5}-p_L^{d=3}$ is **positive at every grid point**, the curves never cross: d=5 is worse everywhere, as when no threshold exists (Kam et al.). The grid is then extended **once, mechanically**, by 3 points continuing the same geometric ratio below the lowest point. If $g$ is still positive everywhere, the arm records $p_\text{th} < p_\text{min}$ (the extended minimum). For criterion (a) this counts as "entirely below white" if $p_\text{min}$ is below the white CI's lower bound. The mirror case ($g<0$ everywhere) extends upward and records $p_\text{th} > p_\text{max}$. A pilot that fails to bracket the white threshold re-runs once on `geomspace(5e-4, 1.2e-2, 12)`; if that also fails, it is escalated.
- Reported scale $\tau^\star$: the smallest grid $\tau_c$ at which non-overlap holds.
- Secondary (reported, not a verdict): the 95% CI of $\Delta p_\text{th} = p_\text{th}^\text{OU}-p_\text{th}^\text{white}$ from independent bootstrap samples.
- The **headline C1 verdict** is the A12 configuration (the prompt's "A1/A2" claim). The A3 verdicts are reported alongside it.

### C2 — Bracket $p_L^{D1} \le p_L^{D2} \le p_L^{D0}$

At every grid point of E1–E3, run two one-sided paired tests on per-trajectory rates. Let $\bar\delta$ be the mean paired difference and $\mathrm{se}$ its standard error over trajectories. A **violation** is $\bar\delta(D1-D2) > 4\,\mathrm{se}$ or $\bar\delta(D2-D0) > 4\,\mathrm{se}$. The 4σ one-sided threshold ($p \approx 3\times10^{-5}$) keeps the family-wise false-alarm rate at about 3% over roughly 1000 tests.

At sparse points, where fewer than 10 trajectories have a nonzero paired difference, the z-test is unreliable. Those comparisons use an exact one-sided binomial sign test at $\alpha=3\times10^{-5}$ on the pooled per-shot disagreements instead, and are labelled as such.

- **PASS:** zero violations.
- **FAIL:** any violation. Every violation is listed.

D1 is MWPM with the true priors, *not* a maximum-likelihood decoder. So $D2<D1$ is possible in principle, and the bracket is an empirical claim.

### C3 — Recovery $R>0$

$R = (\bar p^{D0}-\bar p^{D2})/(\bar p^{D0}-\bar p^{D1})$. The 95% CI comes from a paired bootstrap: resample trajectory indices jointly across decoders, 4000 resamples, ratio of means. $R$ is reported at every grid point.

- **Primary evaluation points:** $d=5$ at (i) the grid point with multiplier 1.0 (§2.5, nearest the white-D0 threshold) and (ii) the E3 point $p_0^\Lambda$.
- **Correlated regime:** {A12, A123-ρ0.5, A123-ρ1.0} × $\tau_c \in \{20, 200\}$.
- A primary point is **evaluable** if the recoverable gap is resolved: $\bar\delta(D0-D1) \ge 4\,\mathrm{se}$. This keeps $R$'s denominator well conditioned.
- **The test of $R>0$** is the paired numerator test: one-sided z-test of $\bar\delta(D0-D2)>0$ at each evaluable primary point, with Holm–Bonferroni correction across all of them at family $\alpha=0.05$.
- **PASS:** every evaluable primary point is significant after Holm.
- **FAIL:** otherwise, sub-labelled **NULL** (no point significant) or **PARTIAL** (some significant), with the points listed.
- **INCONCLUSIVE:** no evaluable point.
- $R$ and its paired-bootstrap CI are reported as the **effect size** at every point, alongside its $\tau_c$ dependence per configuration. They are not the decision statistic.

### C4 — No harm

In every arm of the V1 configuration, and in the white and $\tau_c=0.2$ arms of every configuration:

- at every grid point, $\bar\delta(D2-D0) \le 4\,\mathrm{se}$ (D2 is not worse than D0); **and**
- the D2 and D0 threshold 95% CIs overlap.

**PASS** if both hold everywhere; otherwise **FAIL**, with the offending points listed. A two-sided agreement check, $|\bar\delta| \le 4\,\mathrm{se}$, is reported as well. A significant D2 *improvement* there is reported as a finding, not as a failure.

### E4 — Regression (reported alongside C1–C4)

- **(i)** Unit test: with the default placement and D0, `run_point_v2` returns the same `rate` and `stderr` as v1 `run_point`, **bit-identically**, for the same seed (white and OU).
- **(ii)** Production: V1-configuration D0 thresholds on the v1 grid, with fresh seeds. For white, $\tau_c=0.2$ and $\tau_c=200$, each 95% CI must overlap the corresponding v1 `docs/results.md` §6 CI: white $[3.24,3.48]$, 0.20 $[3.10,3.29]$, 200 $[3.20,3.46]$ ×10⁻³. **E4(ii) runs first. A failure halts production**, is logged under FLAGS and investigated, and is escalated if it can't be explained.
- **(iii)** Under V1, D2 ≈ D0 (C4).
- **(iv)** As $\tau_c\to0$ ($\tau_c = 0.2$), every decoder's threshold overlaps its white-arm value.

### 2.5 Locked experiment grid

| Item | Value |
|---|---|
| Configurations | **V1**: v1 gate dephasing only, $\rho=0$. **A12**: V1 + A1 + A2, $\rho=0$. **A123-ρ0.5**: A12 with $\rho=0.5$. **A123-ρ1.0**: A12 with $\rho=1.0$. |
| Arms | white; single-OU $\tau_c \in \{0.2, 2, 20, 200\}$ moments. Single OU, not sum-of-OU, so each point has one unambiguous correlation time (as in v1 §6). |
| Fixed | $m=0.5$, $\sigma=1$, $p_{\text{meas},0}=p_0$, $p_{2q,0}=p_0$ (A2 configs), rounds $=d$, $d\in\{3,5\}$ |
| $p_0$ grid, V1 | the v1 grid `[2.0, 2.6, 3.2, 3.8, 4.4, 5.2, 6.2]×10⁻³` (direct comparison with v1) |
| $p_0$ grid, A-configs | 9 points, $\hat p_\text{th}^\text{white}(\text{config})\times$ `geomspace(0.55, 1.45, 9)` (multiplier 1.0 is the 5th point) |
| E3 point | $p_0^\Lambda = 0.5\,\hat p_\text{th}^\text{white}(\text{config})$. V1 uses $1.7\times10^{-3}$, about half the v1 threshold. |
| Decoders | D0, D1, D2 everywhere. D3 is dropped (§3.4): every v2 placement is graphlike, so correlated matching equals D0. |
| Budgets (E1/E2/E4) | shots = 4000; $N_\text{traj}$ = 150 (OU) / 100 (white) |
| Budgets (E3) | shots = 20000; $N_\text{traj}$ = 200 (OU) / 100 (white) |
| Threshold estimator | `crossing_threshold` (v1, unchanged): `n_boot=4000`, `ci=0.95` |
| Seeds | Production base `20261201`. Per point: `SeedSequence(base, spawn_key=(exp, cfg, arm, d, i_p0))`, all integers (exp: 1=E1/E2, 3=E3, 4=E4). Bootstrap seeds: the same with a trailing key 99. Pilot uses a separate base, `20261130`. |

**Pilot rule (anti-p-hacking).** $\hat p_\text{th}^\text{white}(\text{config})$ comes from a pilot that runs **white arms only, D0 only**: $p_0 \in$ `geomspace(1e-3, 6e-3, 8)`, shots = 2000, $N_\text{traj}$ = 40. The result is rounded to 2 significant figures and appended to the run log before any production run. No OU-arm data informs any grid choice. The pilot also times one OU point per configuration with the full decoder ladder, for compute sizing only. Its rates are discarded.

**Compute rule.** The production wall-clock projection must be ≤ `PROD_COMPUTE_BUDGET` (8 h) on 8 worker processes. If it is over, reduce in this order: OU $N_\text{traj}$ 150 → 100, white 100 → 60, then shots 4000 → 2000. Never go lower than that. E3 cuts follow the same order, from 20000 shots / 200 trajectories down to 10000 / 100. Every cut is recorded in the run log and the CIs widen honestly. $m$, $\rho$, $\tau_c$ and the multipliers are **never** changed after this note is approved.

### 2.6 Analytic validations (unit tests; §6 has the full table)

- **V-a.** Common-mode mixing preserves the marginal variance exactly and gives inter-row correlation exactly $\rho$.
- **V-b.** The smoother's posterior variance matches the analytic Riccati solution for one OU (AR(1)) with Gaussian observations: the filter steady state at the chain end and the RTS smoother steady state in the bulk.
- **V-c.** The oracle DEM equals the v1 constant-$p_0$ DEM for a zero trajectory, and the site→edge map reproduces `matching_from_circuit(noisy)` weights for random trajectories.
- **V-d.** D2 fed the exact trajectory reproduces D1 on a toy circuit, with identical predictions.
- **V-e.** The v1 bit-identical regression for the same seed.

---

## 3. Model & assumptions

### 3.1 Noise field

The noise field is an array $X \in \mathbb R^{n_\text{rows}\times n_\text{mom}}$, with $n_\text{rows} = n_\text{qubits} + n_\text{couplers}$. $n_\text{couplers}=0$ unless A2 is on. Rows are sampled from one `NoiseProcess` with `dt = 1`:

- **$\rho = 0$:** `process.sample(n_steps=n_mom-1, dt=1.0, n_trajectories=n_rows, rng)`. With A2 off this is **exactly v1's call**, so the same RNG stream is consumed in the same way and bit-identity holds.
- **$\rho > 0$:** draw $n_\text{rows}+1$ rows in one call. The last row is $X_c$:
  $$X_r(k) = \sqrt\rho\,X_c(k) + \sqrt{1-\rho}\,X^\text{ind}_r(k).$$

**Exactness.** $X_c$ and $X^\text{ind}_r$ are independent, zero-mean, stationary Gaussian, with the same autocovariance $\sigma^2 c(\Delta)$. Therefore $\mathrm{Var}\,X_r = \rho\sigma^2+(1-\rho)\sigma^2 = \sigma^2$, and
$$\mathrm{Cov}(X_r(k),X_{r'}(k')) = \sigma^2 c(|k-k'|)\,[\rho + (1-\rho)\delta_{rr'}].$$
The temporal correlation is unchanged ($c$ factors out). The equal-time inter-row correlation is exactly $\rho$. The mixed row is a Gaussian process with the same law as an unmixed row, so the per-row marginal is preserved **exactly, not merely to sampling tolerance**. The white arm uses white components, so its rows have $c(\Delta)=\delta_{\Delta 0}$ and the same equal-time $\rho$.

Normalized autocorrelations (all closed form):

- OU: $c(\Delta)=e^{-|\Delta|/\tau_c}$ (Gillespie 1996 exact update).
- Sum-of-OU: $c(\Delta) = \sum_j(\sigma_j^2/\sigma^2)e^{-|\Delta|/\tau_j}$ (`docs/sum_of_ou.md`).
- White: $c(\Delta)=\delta_{\Delta0}$.

These are exposed as a new `autocovariance(lags)` method on every process class. The method is additive; v1 behavior is unchanged.

### 3.2 Sites and injection

The bare circuit is flattened and traversed once (the v1 template approach). It emits a site wherever a noise instruction is placed:

| Kind | Where | Row | $p_b(s)$ | $\alpha_s$ | Stim instruction |
|---|---|---|---|---|---|
| `dephasing` (v1) | after each gate in `DATA_GATES`, per qubit target, at moment $k$ | $q$ | $p_0$ | $m p_0/\sigma$ | `Z_ERROR(p) q` |
| `measurement` | **every** target of every `MEASUREMENT_GATES` instruction: the ancilla `MR` *and* the final data `MX` (9 at $d=3$, 25 at $d=5$, v1 noise sites) | $q$ | $p_{\text{meas},0}$ | $m p_{\text{meas},0}/\sigma$ **only** for ancilla `MR` with A1 on; else 0 | `MR(p) q` / `MX(p) q` (split per target only when A1 is on) |
| `two_qubit` (A2) | after each CX pair $(a,b)$ at moment $k$, one site per qubit | $n_q+e(a,b)$ | $p_{2q,0}$ | $m p_{2q,0}/\sigma$ | `Z_ERROR(p) a` and `Z_ERROR(p) b` (same $p$) |

Sites whose fault flips no detector and no observable get an empty column in $A$ and are dropped from D2's model. Which sites are empty is read from the DEM, not assumed. Example: a Z on a Z-check ancilla after that ancilla's **last** CX of the round is empty. Earlier in the round, a Z on a Z-check ancilla propagates through the remaining CXs onto data qubits (a graphlike hook) and is *not* empty: at $d=3$, 24 of 36 A2 Z-ancilla sites flip detectors; at $d=5$, 140 of 200.

For every site, $p_s = \mathrm{clip}(p_b(s)+\alpha_s X_{r(s)}(k_s),0,1)$.

**Matched marginal (the inviolable principle).** In every arm (white / OU / sum-of-OU) and for every $\rho$, $X_{r}(k)\sim\mathcal N(0,\sigma^2)$ exactly. So $p_s$ has the same marginal in every arm: $\mathrm{clip}(\mathcal N(p_b,(m p_b)^2))$. **Only** the temporal correlation $c(\cdot)$ (arm) and the spatial structure ($\rho$, configuration) differ. Every placement gets a test of this.

**Bit-identity.** With only `dephasing` on, the v2 template emits *the same circuit text* as v1 `compile_injection_template`/`inject_from_template`: `MR({p_meas!r}) targets` on one line, same instruction order. That is asserted with a string-equality test. A1's per-target `MR` split only happens when A1 is on.

**Why A2 is rate-correlated, not event-correlated (verifier finding 1).** An event-correlated `Z_a Z_b` after a CX is *degenerate* in this model:
- Since $\mathrm{CX}\,(I\otimes Z)\,\mathrm{CX} = Z\otimes Z$, a $Z_cZ_t$ fault after the CX equals a single $Z_t$ *before* it.
- On an X-check CX (ancilla → data), that is one data-qubit Z: an existing graphlike edge.
- On a Z-check CX (data → ancilla), it is a Z on the Z-check ancilla *before* that CX. It is either a no-op (if that was the ancilla's last CX of the round) or a graphlike hook spread by the remaining CXs onto data qubits. Either way it is graphlike.

The verifier confirmed it empirically: the V1+ZZ DEM has exactly V1's symptom sets, and `enable_correlations` changed 0 of 20,000 predictions at d=3 and d=5. Every *pure-Z* two-qubit channel reduces this way. So A2's physical content is the **coupler-shared fluctuating rate**: both qubits of a gate dephase at a common, temporally correlated rate set by the coupler's own fluctuator (for example a coupler TLS). A2 is therefore two single-qubit `Z_ERROR` sites per CX on the coupler row. Each A2 site sits exactly where v1 already places a CX-target dephasing site, so every CX target carries **two** Z channels: one on its own qubit row (v1) and one on the coupler row (A2). Under X-memory, the ancilla site's Z on an X-check flips its readout (a timelike edge); the data site's Z is a data error. That correlates measurement-type and data-type errors through the coupler. A fully twirled two-qubit channel (`PAULI_CHANNEL_2` / depolarizing, Kam et al.'s Class 2) would add Y-type hyperedges across the X/Z graphs. That is out of v2 scope; it would make D3 non-trivial and is named as future work.

**Base rates.** $p_{\text{meas},0} = p_{2q,0} = p_0$, so the threshold stays a single-parameter crossing in $p_0$ (v1 already used $p_\text{meas}=p_0$). A2 adds noise, so A-configuration thresholds sit below V1's. The comparison is still white vs. OU *within* a configuration.

### 3.3 Exact vs. approximate

**Exact by construction:**
- the matched marginal across arms;
- the inter-row correlation $\rho$;
- the two-layer MC estimator ($p_L=\mathbb E_X[p_L(X)]$ with stderr folding both layers, v1 §2);
- paired sampling: each trajectory's syndromes are sampled **once** and decoded by every decoder (common random numbers);
- D1's weights: the realized per-site probabilities through the `SiteEdgeMap`, validated edge-for-edge against the noisy circuit's own DEM (V-c).

**Approximations, with validity conditions:**
1. **Pauli twirl** (v1 assumption 1). Coherent residues are `coherr_bench`'s territory.
2. **Linear map + clip.** At $m=0.5$, about 2.3% of sites clip at 0 (v1 `noise_injection.md`). D2's moment model ignores the clip; the bias is $O(\text{clip fraction})$.
3. **Moment granularity** (v1 assumption 4).
4. **D2 is the best *linear* estimator, to first order in $p$.** Suppose the evidence $y_e$ were the true indicator that edge $e$'s fault occurred. Then the estimator in §3.5 would be the LMMSE estimate of $p$ given $y$, with no Gaussianity assumption, because:
   - $\mathbb E[y_e|p]=p_e\approx\sum_sA_{es}p_s$ (XOR linearized, with $O(p^2)$ error);
   - $\mathrm{Var}(y_e|p)=p_e(1-p_e)$;
   - every site maps to at most one edge, so edge indicators are conditionally independent given $p$.

   In practice $y$ is a *proxy*: the first-pass MWPM correction, which equals the true faults only up to stabilizers and decoder errors.
5. **D1 is not maximum-likelihood.** It is MWPM with the true per-site priors, which is not maximum-likelihood decoding (degenerate error classes are not summed). So it is not a strict upper bound, which is why C2 is an empirical claim.

### 3.4 The decoder ladder

For each trajectory: inject → sample `shots` syndromes once → decode with every requested decoder.

- **D0, blind (v1):** `matching_from_circuit` on the constant-$p_0$ circuit (zero field), built once per point. Identical to v1.
- **D1, oracle:** MWPM with the realized trajectory's exact per-site probabilities $p_s$, per trajectory. It is assembled through the `SiteEdgeMap` (§3.5 steps 1–2), which test V-c validates edge-for-edge against the realized noisy circuit's own DEM, `matching_from_circuit(noisy_i)`. Not physical: it knows the trajectory.
  - **Clip policy (locked; verifier findings 2–3).** At $m=0.5$, a modulated site clips to $p_s=0$ with probability about 2.3%. 117 of 361 $d=5$ edges rest on a single modulated site, so about 2.7 edges per trajectory would vanish from a DEM-built graph and get infinite weight in D2. For both D1 and D2, edge probabilities are floored at $p_e \ge \varepsilon = 10^{-12}$ (weight ≈ 27.6, effectively forbidden but still connected).
  - Building D1 and D2 through the same code path makes V-d an identity of code paths, not a comparison across two graph constructions. PyMatching normalizes weights to integers relative to the graph's maximum weight, so tiny float differences between two paths could flip rare predictions.
- **D2, correlation-aware (the deliverable):** §3.5. Uses only the known statistics and each shot's own syndrome.
- **D3, static correlated matching: dropped.** `enable_correlations` exists in pymatching ≥ 2.3.0, but it uses only static hyperedge correlations encoded in the DEM. Every v2 placement is graphlike in the X-memory DEM (see "Why A2 …" in §3.2), so D3 is *identical* to D0: the verifier found 0/20,000 differing predictions. A test asserts that the V1 and A12 DEMs contain no hyperedge, which documents the reason. No pymatching floor change is needed for D3.

### 3.5 D2 algorithm

Precomputed once per point (d, configuration, arm, $p_0$), from known quantities only:

1. **Site→edge map $A$.** Build an *analysis circuit*: the same instructions as the injected circuit, each site's instruction tagged with its site index (`Z_ERROR[s123](p)`; stim ≥ 1.15 noise tags). Use it with $p_s=p_b(s)$ and call `explain_detector_error_model_errors(reduce_to_one_representative_error=False)`. Each DEM error maps to its contributing sites through `noise_tag`, and to its decomposed components (matching edges). The analysis circuit is **never** sampled; the sampled circuit is untagged, which keeps D0 bit-identical. Every v2 site's fault is graphlike, so each site maps to at most one edge. A site that maps to none is dropped.
2. **Edge probabilities from site probabilities.** Stim merges identical-symptom faults with the XOR rule, and pymatching merges parallel edges with the same independent-combination rule (verified by test V-c). So
   $$p_e = \tfrac12\Big[1-\prod_s (1-2p_s)^{A_{es}}\Big],\qquad w_e=\ln\frac{1-p_e}{p_e}.$$
   This is computed for a whole batch at once as $\exp(A\,\log(1-2P))$.
3. **Prior moments:** $\bar p_s=p_b(s)$ and $C_p[s,s'] = \alpha_s\alpha_{s'}\sigma^2 c(|k_s-k_{s'}|)[\rho+(1-\rho)\delta_{r(s)r(s')}]$.
4. **Edge-level observation model** (verifier suggestion, adopted). The observation is the vector of **matched-edge indicators** $y_e\in\{0,1\}$, one per matching edge. Several modulated sites can share one edge, so a per-site $y_s$ would not estimate $p_s$. Each $y_e$ is linear in the sites to first order: $\mathbb E[y_e\mid p] = p_e \approx \sum_s A_{es}p_s$, with $O(p^2)$ error from the XOR rule. Then:
   - $\bar y_e$ is the XOR combination of $\bar p$;
   - $\mathrm{Cov}(p,y) = C_pA^\top$;
   - $\mathrm{Cov}(y) = AC_pA^\top + D_e$, with $D_e = \mathrm{diag}\big(\bar y_e(1-\bar y_e) - (AC_pA^\top)_{ee}\big)$ so that $\mathrm{Var}(y_e)=\bar y_e(1-\bar y_e)$;
   - **gain** $G = C_pA^\top(AC_pA^\top+D_e)^{-1}$, one dense solve of size $n_\text{edges}$ (361 at $d=5$).

   If $y$ were the true fault-edge indicator, this would be the LMMSE estimator to first order in $p$ (Anderson & Moore 1979, ch. 5).

Per shot:

5. **First pass:** D0 `decode_to_edges_array(syndrome)` gives the matched edges. They form the sparse indicator $y$; edges are mapped by detector pair, with the boundary as −1.
6. **Smoother (LMMSE posterior mean):** $\hat p = \bar p + G(y-\bar y)$. Because $y$ is sparse, this is computed as $(\bar p - G\bar y) + G_{:,\mathcal M}\mathbf 1$: a column sum over the few matched edges. The result is clipped to $[10^{-6}, 0.5-10^{-6}]$.
   - For one OU row with Gaussian observations, this batch solution is identical to the Kalman filter followed by the Rauch–Tung–Striebel smoother (Kalman 1960; RTS 1965).
   - For sum-of-OU it is the GP posterior mean with the known $C(\tau)$ (Rasmussen & Williams 2006, ch. 2).
   - For A3 it pools evidence across rows through the $\rho$ term (common-mode estimation).
7. **Reweight** (step 2 with $\hat p$, floor $\varepsilon$) and run a **second pass**: build `Matching.from_check_matrix(H, weights=w, faults_matrix=F)` on the fixed edge structure (measured cost 0.03 ms at $d=5$) and decode.

Cost: about 50–100 µs per shot at $d=5$, dominated by the per-shot graph build.

The "D2 with exact $p$" path (validation V-d): skip steps 5–6 and set $\hat p = p_\text{true}$. Steps 1–2 then reproduce D1's weights to floating-point precision.

### 3.6 Leakage rule (D2)

D2 may use only:
- **(i)** the known noise statistics: $c(\cdot)$, $\rho$, placement, $p_0$, $p_{\text{meas},0}$, $p_{2q,0}$, $m$, $\sigma$;
- **(ii)** **that shot's own** syndrome.

It may not use other shots' syndromes, the true trajectory, or the realized circuit.

Enforcement:
- **(a)** The `CorrelationAwareDecoder` constructor takes statistics only. It has no trajectory or circuit-instance parameter (signature test).
- **(b)** Per-shot independence: shot $i$'s prediction is unchanged when the other shots in a batch are permuted, replaced or removed (test).
- **(c)** Determinism: no RNG.
- **(d)** The harness constructs D2 once per point, *before* any trajectory is drawn.

### 3.7 Out of scope (explicit)

- $d\ge7$ and finite-size scaling collapse (parked).
- Hardware experiments; non-memory experiments or logical gates.
- Neural, BP-OSD and union-find decoders.
- Leakage; coherent errors (`coherr_bench`); real-time decoding latency.
- Multi-shot adaptive estimation. Using previous shots' syndromes is physically natural (Spitz et al. 2018; §8) but forbidden by the leakage rule. It is named as future work.
- Distance-dependent spatial kernels (A3 is a single global common mode).
- A fourth library.

---

## 4. Device parameter sheet

The noise model is parameterized by quantities a lab measures. `from_device_calibration` (§5) converts measured units to the harness clock using the **moment duration** $t_\text{mom}$: $\tau$ [moments] $= \tau$ [s]$/t_\text{mom}$, and $f$ [1/moment] $= f$ [Hz]$\cdot t_\text{mom}$.

| Symbol | Meaning | Units | How measured |
|---|---|---|---|
| $p_\text{gate}$ ($\to p_0$) | mean per-gate dephasing (Z) probability | prob. | Interleaved RB / cycle benchmarking; or $t_g/(2T_\phi)$ from Ramsey/echo |
| $p_\text{meas}$ | mean readout assignment error | prob. | Readout assignment matrix |
| $p_{2q}$ | mean extra per-qubit dephasing attributable to the two-qubit gate (coupler-driven), per CX | prob. | Two-qubit cycle benchmarking / Pauli-channel tomography: the single-qubit Z components (IZ, ZI) in excess of idle dephasing |
| $m$ | relative fluctuation, std$(p)$/mean$(p)$ | — | Repeat a short RB/calibration over hours with recalibration off; spread of the series |
| $\tau_c$ **or** $[f_\text{min},f_\text{max}]$ **or** sampled $S(f)$ | temporal structure of the rate fluctuation | s, or Hz | Autocorrelation $1/e$ time of the same series; or dephasing/flux-noise spectroscopy (Bylander et al. 2011) |
| $\rho$ | equal-time correlation of rate fluctuations across qubits | — | Pearson correlation of simultaneous per-qubit $p(t)$ series |
| $t_\text{mom}$ | duration of one circuit moment (gate layer) | s | Pulse schedule: QEC round time / moments per round |

**Illustrative values. THESE ARE PLACEHOLDERS, NOT MEASUREMENTS.** They are to be replaced with LLNL (superconducting) and Atom Computing (neutral-atom) data. Every number below is an order-of-magnitude guess chosen only to exercise the API.

| Input | Superconducting-like placeholder | Neutral-atom-like placeholder |
|---|---|---|
| $p_\text{gate}$ | 1.0e-3 | 2.0e-3 |
| $p_\text{meas}$ | 5.0e-3 | 5.0e-3 |
| $p_{2q}$ | 1.0e-3 | 2.0e-3 |
| $m$ | 0.5 | 0.3 |
| temporal | 1/f band 1 mHz – 1 MHz | $\tau_c$ = 50 ms |
| $\rho$ | 0.2 | 0.5 |
| $t_\text{mom}$ | 140 ns | 1 ms |

Spectrum input:
- **Band edges** go through `SumOfOUProcess.from_frequency_band` with $\lceil 2.5\cdot\text{decades}\rceil$ components (≥ 2–3 per decade, `docs/sum_of_ou.md`).
- **A sampled $S(f)$** is fitted by non-negative least squares onto log-spaced Lorentzians $2\sigma_j^2\tau_j/(1+(2\pi f\tau_j)^2)$. The result is a weighted sum-of-OU (new class `LorentzianSumProcess`, normalized to total variance 1, since $\sigma$ cancels).

---

## 5. Public API

All v1 names are unchanged. New public names, exported from the subpackage `__init__`s with `__all__`:

```python
# nonmarkov_qec.noise
@dataclass(frozen=True)
class Placement:
    gate_dephasing: bool = True        # v1 path (always on in v2 experiments)
    measurement: bool = False          # A1
    two_qubit: bool = False            # A2
    rho: float = 0.0                   # A3 common-mode fraction
    # label property, e.g. "V1", "A12", "A123-rho0.5"

class LorentzianSumProcess:            # weighted sum-of-OU; sample(), autocovariance(), from_psd()
    ...
# autocovariance(lags) -> NDArray added to OUProcess, SumOfOUProcess, WhiteNoiseProcess

def sample_noise_field(process, n_rows: int, n_moments: int, rho: float,
                       rng: np.random.Generator) -> NDArray[np.float64]: ...
    # shape (n_rows, n_moments); rho=0 consumes the RNG exactly as v1

@dataclass(frozen=True)
class SiteTemplate: ...                # kinds, rows, moments, p_base, alpha, couplers, template text
def compile_site_template(base: stim.Circuit, placement: Placement, *, p_0: float,
                          m: float, sigma: float, p_meas: float, p_2q: float) -> SiteTemplate: ...
def site_probabilities(tmpl: SiteTemplate, field: NDArray[np.float64]) -> NDArray[np.float64]: ...
def inject_sites(tmpl: SiteTemplate, probs: NDArray[np.float64]) -> stim.Circuit: ...

# nonmarkov_qec.decoders
class SiteEdgeMap: ...                 # A, edge list, H, faults matrix; edge_weights(probs)
def lmmse_smoother(prior_cov, obs_matrix, obs_noise_var) -> ...   # gain + posterior cov
class CorrelationAwareDecoder:         # D2; constructor takes statistics only (leakage rule)
    def decode_batch(self, detectors: NDArray[np.bool_]) -> NDArray[np.uint8]: ...

# nonmarkov_qec.benchmarks
DECODERS = ("blind", "oracle", "aware")   # D0, D1, D2 (D3 dropped, §3.4)
@dataclass(frozen=True)
class PointResult: ...                 # model, config label, rho, tau_c, distance, p_0, shots,
                                       # n_traj, seed, decoders, rates[dec, traj], .rate(dec), .stderr(dec)
def run_point_v2(process, model, distance, p_0, *, m, sigma=1.0, placement=Placement(),
                 p_meas=None, p_2q=None, rounds=None, shots, n_traj, seed,
                 decoders=("blind",), tau_c=None) -> PointResult: ...
def run_sweep_v2(...) -> list[PointResult]: ...
def paired_difference(a, b) -> tuple[float, float]: ...                 # mean, se
def recovery_fraction(rates, *, rng, n_boot=4000, ci=0.95) -> RecoveryEstimate: ...

@dataclass(frozen=True)
class DeviceCalibration:               # §4 sheet, SI units
    p_gate: float; p_meas: float; m: float; t_moment: float
    p_2q: float | None = None; tau_c: float | None = None
    f_band: tuple[float, float] | None = None
    psd: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    rho: float = 0.0; modulate_readout: bool = True
    @classmethod
    def from_series(cls, t: NDArray[np.float64], p_series: NDArray[np.float64], *,
                    p_meas: float, t_moment: float, p_2q: float | None = None,
                    rho: float = 0.0) -> "DeviceCalibration": ...
        # fits p_gate = mean, m = std/mean, tau_c from the 1/e decay of the series'
        # autocorrelation (exponential fit); mirrors coherr_bench's from_series
def from_device_calibration(device: DeviceCalibration, *, rounds: int | None = None
                            ) -> NoiseModelConfig: ...
    # suite-standard entry point: measured parameters in, configured model out.
    # NoiseModelConfig.run_point(distance, *, shots, n_traj, seed, decoders) -> PointResult
```

`from_device_calibration` is also re-exported at top level (`nonmarkov_qec.from_device_calibration`) for suite symmetry with `coherr_bench`.

---

## 6. Validation plan

Every claim and approximation has a test. Expected values come from closed forms or from an independent construction, never from a stored simulation output.

| Test (file) | Checks | Assertion | Tolerance |
|---|---|---|---|
| `test_site_template_arm_independent` (`test_placements.py`) | matched marginal, **analytic** | For every placement and ρ, the `SiteTemplate` (sites, $p_b$, $\alpha$, rows, text) is byte-identical whatever the arm's process. The field's exact `autocovariance(0)` under mixing equals σ² for white, OU and sum-of-OU, so the site marginal $\mathrm{clip}(\mathcal N(p_b,(m p_b)^2))$ is the same in every arm | exact |
| `test_no_hyperedges_v2_placements` (`test_correlation_aware.py`) | §3.4 (D3 dropped) | V1 and A12 DEMs: every error has ≤ 2 detector symptoms | exact |
| `test_clip_policy` | §3.4 clip | Forced-clip field: edges absent from the noisy DEM ⇔ map $p_e = \varepsilon$; all others equal | `rtol=1e-9` |
| `test_common_mode_exact` (`test_placements.py`) | V-a | Analytic covariance of the mixing map: var = σ², off-diagonal = ρσ² (algebraic, from the mixing matrix) | `rtol=1e-12` |
| `test_common_mode_empirical` | V-a | Sampled var → σ², equal-time corr → ρ, lag-1 autocorr → $c(1)$ for OU | < 4 MC σ, `statistical` |
| `test_site_marginal_matched_per_placement` | matched marginal | For each placement, white vs OU: site-prob mean = $p_b$, std = $m p_b$ (pre-clip) on identical site lists | < 4 MC σ |
| `test_v1_template_text_identity` | bit-identity | Default placement: v2 circuit text == v1 `inject_from_template` text for a random field | exact |
| `test_a1_a2_instruction_counts` | placements | #modulated `MR` = #ancilla measurements; #`CORRELATED_ERROR` = #CX pairs; coupler rows reused across rounds | exact |
| `test_autocovariance_closed_forms` (`test_*process*`) | §3.1 | OU, sum-of-OU, white `autocovariance` vs empirical | < 4 MC σ |
| `test_edge_lmmse_bernoulli_covariance` (`test_correlation_aware.py`) | §3.5 step 4 | Monte Carlo over trajectories and Bernoulli faults: empirical Cov(y) and Cov(p,y) match $AC_pA^\top+D_e$ and $C_pA^\top$ (d=3, A12, OU τ=20) | < 4 MC σ (first order in p) |
| `test_riccati_filter_steady_state` (`test_smoother.py`) | V-b | Batch posterior var at chain end = steady-state Riccati $P_f$ for AR(1) $a=e^{-1/\tau}$, τ ∈ {2, 20}, chain length $N=20\tau+200$ (so the steady state is reached to < 1e-9) | `rtol=1e-9` |
| `test_rts_smoother_steady_state` | V-b | Bulk posterior var = steady-state RTS $P_s=(P_f-J^2P_\text{pred})/(1-J^2)$ | `rtol=1e-9` |
| `test_batch_equals_rts_recursion` | V-b | Batch posterior mean = explicit Kalman+RTS recursion on random data | `atol=1e-12` |
| `test_oracle_dem_zero_field` (`test_correlation_aware.py`) | V-c | Site→edge weights at zero field == v1 constant-$p_0$ Matching edges | `rtol=1e-9` |
| `test_site_edge_map_random_field` | V-c | Map weights == `matching_from_circuit(noisy)` edges, random field without clips, every placement; predictions of the two graph paths agree on ≥ 99.9% of shots | `rtol=1e-9`; ≥ 99.9% |
| `test_aware_with_true_probs_equals_oracle` | V-d | D2 with $\hat p=p_\text{true}$ → identical weights and identical predictions to D1 (same code path; d=3, 2000 shots) | exact |
| `test_from_series_recovery` (`test_device.py`) | §5 | Synthesize an OU-modulated $p(t)$ series with known $(p_0, m, \tau_c)$, then fit and recover | 20/20 seeds within 4 MC σ |
| `test_leakage_signature` / `_per_shot_independence` / `_deterministic` | §3.6 | No trajectory parameter; shot predictions invariant to batch contents; repeatable | exact |
| `test_run_point_v2_bit_identical_v1` (`test_sweep_v2.py`) | V-e / E4(i) | `rate`, `stderr` equal to v1 `run_point` (white and OU) | exact (`==`) |
| `test_paired_sampling` | §3.3 | D0 rate in a multi-decoder run == D0-only run | exact |
| `test_result_rows_record_metadata` | P3 exit | decoder, config label, ρ, τ_c, seed present | exact |
| `test_recovery_fraction_synthetic` | C3 | Known-R synthetic paired data: estimate within CI; CI coverage | < 4 σ |
| `test_from_device_calibration_units` (`test_device.py`) | §4 | s→moments and Hz→1/moment conversions; band → sum-of-OU τ range | exact |
| `test_psd_fit_recovers_mixture` | §4 | NNLS fit of a synthetic Lorentzian mixture recovers its autocovariance | `rtol=1e-2` |
| `test_device_rejects_ambiguous_temporal_input` | §4 | more than one of {τ_c, band, psd} → `ValueError` | exact |

Statistical tests use fixed seeds and the `statistical` marker. Anything over ~5 s is marked `slow`.

---

## 7. Notebook outline

**Location:** `~/supporting_docs_projects/nonmarkov_qec/nonmarkov_qec_v2_demo.ipynb`, outside the repo, never committed (`*.ipynb` is gitignored from P1 on). It runs against the **published** 0.2.0 wheel. Its style mirrors the v1 guide (`nonmarkov_qec_interview_guide_v2.ipynb`): "Chunk N:" markdown headings, an experimentalist voice, and a boxed parameter cell with numbered inputs. Runtime target is about 80 s, under the 2-minute cap. Live cells use reduced budgets.

0. **Cell 0 — parameters.** [0 s] Device sheet (§4 placeholders, labeled as such), $\tau_c$, $\rho$, $p_0$, $d$, budgets.
1. **Cell 1 — physics engine before any library import.** [~15 s] Raw NumPy + Stim + PyMatching at $d=3$: stim's `surface_code:rotated_memory_x` circuit, one OU trajectory on ancilla readout plus coupler-driven CX dephasing, blind vs. oracle vs. smoother-reweighted MWPM. It prints the three logical error rates.
2. **Cell 2 — same result, one library call.** [~10 s] `from_device_calibration(...)` → `run_point_v2(..., decoders=("blind","oracle","aware"))`, asserted equal to Cell 1 where the construction is identical (same circuit, field and shots), otherwise overlaid.
3. **C1 figure.** Live: a reduced $p_\text{th}(\tau_c)$ for A123-ρ1.0 vs. white. Loaded: the production figure from the `v0.2.0` tag's committed CSVs (pinned raw-GitHub URL), clearly labeled.
4. **C2 figure.** Decoder-ladder $p_L$ vs. $p_0$ (loaded) with one live point.
5. **C3 figure.** $R(\tau_c)$ per configuration (loaded).
6. **C4 figure.** D2 − D0 paired differences, V1 + white arms (loaded) + live check.
7. **Closing cell.** Honest framing, the Kam et al. citation, and "measured device parameters in, predicted performance out."

---

## 8. Prior art & attribution

Nothing here is claimed as a new physical result. The library is a toolkit plus a reproduction-and-extension. The literature check (2026-12-01) checked every entry below against its arXiv abstract page and/or DOI via Crossref. Two details could not be verified and are marked UNVERIFIED.

**The degradation question: Kam et al. [1] and corrqec.** Kam et al. study surface-code memory under circuit-level noise with matched marginals. The independent arm keeps every location's per-round marginal error probability exactly. Their correlations are **event-based**:
- *pairwise* two-time events with probability $\propto \Delta t^{-n}$;
- *streaky* events that maximally mix a qubit or CNOT pair for $t$ consecutive rounds, with probability $\propto t^{-n}$.

These are applied to one error class at a time: data-qubit idling, syndrome-qubit SPAM bit flips, or two-qubit depolarizing after CNOTs.

Their findings:
- Pairwise correlations and data-qubit streaks are benign.
- Streaks on syndrome qubits and on two-qubit gates are detrimental. With all classes streaky, the apparent threshold drops from about 0.4% to 0.3%, and they report that a true threshold does not exist under a standard decoder.
- The decoder is PyMatching MWPM with the marginalized independent error model. They test no correlation-aware decoder, and suggest long-range reweighting [11] and drift-aware reweighting [12] as mitigations.
- Their code is public (github.com/jkfids/corrqec, MIT).

v1 of this library and v2's V1 configuration use a *different* correlation model: matched-marginal rate modulation by an OU / sum-of-OU process, or doubly stochastic Pauli noise. Their results are **consistent with** Kam et al.'s benign data-qubit class, not a reproduction of their model (this corrects v1's wording). v2's A1/A2 put rate-modulated correlation at Kam et al.'s detrimental *locations*. A2 is Z-only dephasing at their Class-2 (two-qubit-gate) location, not their two-qubit depolarizing channel. Any degradation they show is cited to Kam et al. as the original observation of location-dependent harm.

**Correlated matching (D3).** Fowler [2] introduced reweighting one matching graph conditioned on the other's correction, to exploit hyperedge correlations within gate error models. PyMatching [3, 4] implements this as `enable_correlations`:
- introduced in **v2.3.0** (PyPI 2025-08-10);
- v2.3.1 (2025-09-25) fixed reweighting bugs, and v2.4.0 changed only CI;
- two sparse-blossom passes, about 2–3× the cost;
- the correlations it uses are **static and DEM-encoded**, not temporal.

D3 is dropped because every v2 placement is graphlike (§3.4), so the pymatching floor is unchanged. The stim floor rises to `stim>=1.15`, for the noise tags used by the site→edge map (verifier finding 9). A known caveat: de la Fuente et al. [5] show the standard reweighting rule can lose effective distance below threshold. Stim [6] provides the circuits, DEMs and `explain_detector_error_model_errors`.

**Adaptive, drift-aware and calibrated decoding (closest prior art to D2).**
- **Huo & Li [7]:** a Gaussian process estimates and predicts time-dependent error rates from *past* correction data and feeds the decoder. This is the direct antecedent of "GP prior + syndrome → rate estimate → reweight".
- **Spitz et al. [8]:** matching weights estimated from syndrome statistics accumulated over many cycles under time-dependent rates.
- **DGR [12]** and **Bhardwaj et al. [9]:** re-estimate edge probabilities from decoding history or sliding windows across shots, with spectral-cutoff-informed windows in [9].
- **Kunjummen & Taylor [10]:** an approximate Kalman filter on decoder priors over time.
- **Nayak et al. [13]:** a latent time-varying noise density, estimated from syndromes by variational EM, then re-decoding. This is structurally the nearest to D2.
- **Wagner et al. [14]:** identifiability and optimal estimation of Pauli rates from syndrome statistics.
- **Sivak et al. [15]:** optimizing decoder priors directly against logical error.
- **Google Quantum AI [16]:** the $p_{ij}$ detection-event correlation estimator. Whether it set that paper's decoder weights is UNVERIFIED.
- **Aitchison et al. [17]:** compare decoders that know the realized random error rates, only their distribution, or a wrong estimate, at a matched mean rate. So the *oracle-vs-blind ladder at a matched mean* is not new. Their temporal case is "perfectly correlated within a run", with no OU/1/f process and no in-shot estimation.

**What is (narrowly) new here.** As far as the check found, nobody has published the *combination* of:
- **(i)** an explicit, known correlation-function / PSD prior (OU, sum-of-OU 1/f, common mode);
- **(ii)** a **within-shot** LMMSE smoother (Kalman/RTS/GP) over the first-pass matching's fault estimates, under a strict single-shot leakage rule;
- **(iii)** MWPM reweighting from the smoothed rates;
- **(iv)** all of it evaluated as a paired blind/oracle/aware/correlated ladder at matched marginals inside an open, tested library.

This is framed as *a spectrum-informed, single-shot variant of known adaptive reweighting* [7–10, 12, 13], not a new class of decoder. The search was not exhaustive, and several close preprints appeared in Oct–Nov 2026 [5, 13, 17]. arXiv is re-checked at P6, before the write-up.

**Correlated-noise thresholds, background.**
- Novais & Mucciolo [18] and Hutter & Loss [19]: bath-induced spatial/temporal correlations.
- Wang et al. [20]: multiqubit correlated noise; correlation-pattern geometry sets the threshold. arXiv:2506.15490 is the preprint of the same paper, cited once.
- McEwen et al. [21] and Xu et al. [22]: chip-wide correlated bursts. These are the physical motivation for A3's global common mode.
- Paladino et al. [23]: review of 1/f noise. Bylander et al. (as cited in `coherr_bench`) for noise spectroscopy.

**Methods.** OU exact update: Gillespie [24]. Kalman filter [25], RTS smoother [26], steady-state Riccati analysis [27], GP regression [28]. LMMSE under Bernoulli observations is the standard linear-estimator result (Anderson & Moore [27], ch. 5).

### References

[1] J. F. Kam, S. Gicev, K. Modi, A. Southwell, M. Usman, "Detrimental non-Markovian errors for surface code memory," *Quantum Sci. Technol.* **10**, 035060 (2025). arXiv:2410.23779. doi:10.1088/2058-9565/adebab. Code: github.com/jkfids/corrqec.
[2] A. G. Fowler, "Optimal complexity correction of correlated errors in the surface code," arXiv:1310.0863 (2013), preprint.
[3] O. Higgott, "PyMatching: A Python package for decoding quantum codes with minimum-weight perfect matching," *ACM Trans. Quantum Comput.* **3**(3), 1–16 (2022). arXiv:2105.13082. doi:10.1145/3505637.
[4] O. Higgott, C. Gidney, "Sparse Blossom: correcting a million errors per core second with minimum-weight matching," *Quantum* **9**, 1600 (2025). arXiv:2303.15933. doi:10.22331/q-2025-01-20-1600.
[5] de la Fuente et al., arXiv:2610.26785 (2026), the regularized correlated-matching reweighting rule.
[6] C. Gidney, "Stim: a fast stabilizer circuit simulator," *Quantum* **5**, 497 (2021). arXiv:2103.02202. doi:10.22331/q-2021-07-06-497.
[7] M.-X. Huo, Y. Li, "Learning time-dependent noise to reduce logical errors: real time error rate estimation in quantum error correction," *New J. Phys.* **19**, 123032 (2017). arXiv:1710.03636. doi:10.1088/1367-2630/aa916e.
[8] S. T. Spitz, B. Tarasinski, C. W. J. Beenakker, T. E. O'Brien, "Adaptive Weight Estimator for Quantum Error Correction in a Time-Dependent Environment," *Adv. Quantum Technol.* **1**, 1800012 (2018). arXiv:1712.02360. doi:10.1002/qute.201800012.
[9] Bhardwaj, Takou, Lin, Brown, "Adaptive Estimation of Drifting Noise in Quantum Error Correction," arXiv:2511.09491 (2025).
[10] Kunjummen, Taylor, "In situ calibration of unitary operations during quantum error correction," arXiv:2511.01080 (2025).
[11] N. H. Nickerson, B. J. Brown, "Analysing correlated noise on the surface code using adaptive decoding algorithms," *Quantum* **3**, 131 (2019). arXiv:1712.00502. doi:10.22331/q-2019-04-08-131.
[12] Wang, Liu, Liu, Gu, Baker, Chong, Han, "DGR: Tackling Drifted and Correlated Noise in Quantum Error Correction via Decoding Graph Re-weighting," arXiv:2311.16214 (2023). Venue UNVERIFIED.
[13] Nayak, Baity, Love, Jeon, Yoon, Hoisie, Varshney, "Iterative Decoding of Stabilizer Codes under Radiation-Induced Correlated Noise," arXiv:2603.18231 (2026).
[14] T. Wagner, H. Kampermann, D. Bruß, M. Kliesch, "Optimal noise estimation from syndrome statistics of quantum codes," *Phys. Rev. Research* **3**, 013292 (2021). arXiv:2010.02243.
[15] V. V. Sivak, M. Newman, P. Klimov, "Optimization of Decoder Priors for Accurate Quantum Error Correction," *Phys. Rev. Lett.* **133**, 150603 (2024). arXiv:2406.02700.
[16] Google Quantum AI, "Exponential suppression of bit or phase errors with cyclic error correction," *Nature* **595**, 383–387 (2021). arXiv:2102.06132. doi:10.1038/s41586-021-03588-y.
[17] Aitchison, English, Béri, Williamson, McLauchlan, "When the Noise Gets Noisy: Quantum Error Correction with Disordered Noise and Misinformed Decoding," arXiv:2611.26506 (2026).
[18] E. Novais, E. R. Mucciolo, "Surface Code Threshold in the Presence of Correlated Errors," *Phys. Rev. Lett.* **110**, 010502 (2013). arXiv:1209.2157.
[19] A. Hutter, D. Loss, "Breakdown of surface-code error correction due to coupling to a bosonic bath," *Phys. Rev. A* **89**, 042334 (2014). arXiv:1402.3108.
[20] S. Wang, Y. Yan, Z. Xia, X.-B. Wang, "Effect of multiqubit correlated noise on surface-code thresholds," *Phys. Rev. A* **112**, 062419 (2025). doi:10.1103/hjqn-lyh2. Preprint arXiv:2506.15490.
[21] M. McEwen et al., "Resolving catastrophic error bursts from cosmic rays in large arrays of superconducting qubits," *Nat. Phys.* **18**, 107–111 (2022). arXiv:2104.05219.
[22] Q. Xu et al., "Distributed Quantum Error Correction for Chip-Level Catastrophic Errors," *Phys. Rev. Lett.* **129**, 240502 (2022). arXiv:2203.16488.
[23] E. Paladino, Y. M. Galperin, G. Falci, B. L. Altshuler, "1/f noise: Implications for solid-state quantum information," *Rev. Mod. Phys.* **86**, 361–418 (2014).
[24] D. T. Gillespie, "Exact numerical simulation of the Ornstein-Uhlenbeck process and its integral," *Phys. Rev. E* **54**, 2084–2091 (1996).
[25] R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *J. Basic Eng.* **82**, 35–45 (1960).
[26] H. E. Rauch, F. Tung, C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems," *AIAA J.* **3**, 1445–1450 (1965).
[27] B. D. O. Anderson, J. B. Moore, *Optimal Filtering* (Prentice-Hall, 1979).
[28] C. E. Rasmussen, C. K. I. Williams, *Gaussian Processes for Machine Learning* (MIT Press, 2006).
