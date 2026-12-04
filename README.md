# nonmarkov_qec

**Quantum error correction under non-Markovian noise — a simulation and benchmarking library.**

Standard QEC threshold theorems assume Markovian (memoryless) noise. Real superconducting qubits violate that assumption: 1/f flux and charge noise, slow frequency drift, and other correlated 
processes carry memory across gate cycles. `nonmarkov_qec` quantifies what that memory does to a surface-code logical error rate — by simulating the full **encode → correlated-noise → decode** 
pipeline and comparing against a *statistically matched* Markovian baseline.

> **Status: 0.2.0.** v1 (noise generator, injection, surface code, matching decoder, threshold harness) is unchanged. v2 adds correlated readout, two-qubit-gate and patch-wide noise, a correlation-aware decoder, and a device-calibration entry point. Results: [v1](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/docs/results.md), [v2](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/docs/results_v2.md).

## Why this is hard

A Markovian error channel is fully specified by a single per-gate probability. A non-Markovian one is not: the error rate at cycle *k* is correlated with the rate at cycle *k−1*, so faults arrive 
in **bursts** rather than independently. Two questions follow:

1. *How do you inject correlated noise into a stabilizer simulator* that only speaks per-gate Pauli probabilities? Sample a noise trajectory from a stochastic process, then map it to a time-varying 
`Z_ERROR` schedule.
2. *Does temporal correlation move the threshold* relative to white noise **at identical marginal error power**? The comparison is engineered so the per-cycle error probability has the same mean 
*and* variance in both arms — only its autocorrelation differs. Any measured shift is attributable to memory alone, not to a hidden change in noise strength.

## Results

The headline experiment measures the rotated surface-code memory threshold under temporally correlated dephasing against a matched white baseline, as a function of correlation time `τ_c`. Each `τ_c` 
point uses a *single* Ornstein–Uhlenbeck process — one Lorentzian, hence one unambiguous correlation time — rather than the sum-of-OU 1/f construction, which spans a band and has no single `τ_c`. 
The sum-of-OU generator is exercised separately in the fixed-band scans. Holding the marginal per-cycle error process identical and varying only its temporal autocorrelation:

**The threshold is invariant across three decades of correlation time** (`τ_c = 0.2 → 200` gate cycles). The correlated and white thresholds coincide within bootstrap 95% confidence intervals at 
`p_th ≈ 3.3×10⁻³`, with no trend in `τ_c`.

![Threshold vs noise correlation time](https://raw.githubusercontent.com/shivam1kamboj/nonmarkov_qec/main/docs/figures/tau_c_sweep.png)

This is *consistent with* the benign class identified by [Kam et al. (2025)](#related-work--attribution), who find that only some temporal correlations are harmful: "streaky" ones on **syndrome qubits** and **two-qubit gates**. v1 modulates gate dephasing **independently per qubit**, ancillas included, with a constant readout flip probability. Full methodology, tables, and the convexity/self-averaging argument: [`docs/results.md`](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/docs/results.md).

### v2: correlated placements and a correlation-aware decoder

v2 moves the correlation to readout, two-qubit gates and a component shared by the whole patch, still at matched marginals. Claims and grids were locked before the run; two of the four claims fail and are reported that way.

| Noise | White threshold (×10⁻³) | `τ_c = 200` threshold (×10⁻³) |
|---|---|---|
| Correlated readout + two-qubit gates | 1.60 [1.54, 1.66] | 1.62 [1.55, 1.69] |
| Same, half shared across the patch | 1.62 [1.57, 1.71] | 1.40 [1.12, 1.52] |
| Same, fully shared across the patch | 1.53 [1.46, 1.62] | 1.17 [0.95, 1.26] |

- **Correlated readout and gate rates alone do not move the threshold.** Noise shared across the patch does, as expected when the whole patch has one slowly drifting error rate.
- **The correlation-aware decoder shows no measurable recovery.** Where the threshold drops most (fully shared noise), even a decoder given the true rates gains almost nothing. Where that knowledge does help, a single shot reveals too little of it.
- This uses rate correlations, not the event "streaks" of Kam et al., so it does not contradict their result.

![v2 thresholds vs correlation time](https://raw.githubusercontent.com/shivam1kamboj/nonmarkov_qec/main/docs/figures/v2/thresholds_vs_tau.png)

Full write-up: [`docs/results_v2.md`](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/docs/results_v2.md).

## Pipeline

```
  OU / sum-of-OU          per-gate                rotated             MWPM           two-layer MC
  noise generator   ─▶    Z-error injection  ─▶   surface code  ─▶    decoder  ─▶    threshold sweep
  (1/f spectrum)          (time-varying p)        (Stim circuit)      (PyMatching)   (+ bootstrap CI)
```

Each stage is an independent, separately-tested module. The standard decoder knows nothing about how the noise was generated; the noise generator knows nothing about the code. This separation is what makes 
the library **calibratable to real hardware** (see [Roadmap](#roadmap)).

## What's built

**Non-Markovian noise generator** — Ornstein–Uhlenbeck and sum-of-OU processes via an exact-update recursion (validated against the analytic stationary distribution, autocorrelation, AR(1) spectrum, 
and the `τ_c→0` white limit). A `from_frequency_band` constructor places log-spaced OU components to synthesize a target 1/f spectrum; the reproduced PSD fits a slope of **−0.998**. A matched 
`WhiteNoiseProcess` provides the Markovian arm through the identical interface.

**Noise injection layer** — translates a sampled trajectory into a per-gate dephasing schedule, `p_q(k) = clip(p₀ + α·X_q(k), 0, 1)` with `α = m·p₀/σ`, applied as `Z_ERROR`. A reusable 
compiled-template path makes per-trajectory injection ~35× faster (one Stim parse vs. ~10³ Python appends), verified detector-error-model- and sample-identical to the reference path.

**QEC codes** — bit-flip, phase-flip, Shor 9-qubit (decoder-free validation), and a **parameterized rotated surface code** for arbitrary odd distance, X-basis memory. Code distance is verified 
directly via `shortest_graphlike_error == d` at both `d=3` and `d=5`.

**MWPM decoder** — PyMatching matcher from the circuit's detector-error model (single logical observable), built **once per `(d, p₀)` point** and reused across trajectories (a deliberately 
correlation-blind decoder).

**Two-layer Monte-Carlo harness** — averages over `N_traj` independent noise trajectories (Layer 2), each sampled `shots` times (Layer 1), so the reported quantity is the logical error rate under 
the noise *process*, `p_L = E_X[p_L(X)]`. Polymorphic over any noise process.

**Threshold extraction** — `d=3`/`d=5` crossing-bracket with a parametric-bootstrap 95% CI (tested against synthetic crossings with known thresholds).

**v2: placements, decoder ladder, device calibration** — `Placement` selects which rates are correlated and how much is shared across the patch. `run_point_v2` decodes the same syndromes with a blind, an oracle and a correlation-aware decoder. `from_device_calibration` builds the whole model from measured device parameters.

**Engineering rigor** — every module is preceded by a reviewed markdown **design note** (`docs/`), typed under `mypy --strict`, linted with `ruff`, and covered by tests that assert *analytic 
predictions*, not just smoke.

## Architecture

```
src/nonmarkov_qec/
├── noise/        OU, sum-of-OU, white baseline, injection layer, v2 placements
├── codes/        bit-flip, phase-flip, Shor, parameterized surface code
├── decoders/     MWPM via PyMatching, oracle and correlation-aware decoders
└── benchmarks/   two-layer MC harness, threshold extraction, device calibration
docs/             design notes + results writeup + figures
scripts/          scan drivers (v1 scans, v2_*.py)
```

## Install

```bash
pip install nonmarkov_qec
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add nonmarkov_qec
```

### From source (development)

```bash
git clone https://github.com/shivam1kamboj/nonmarkov_qec.git
cd nonmarkov_qec
uv sync --extra dev          # or: pip install -e ".[dev]"
```

Requires Python 3.12+. Built on [Stim](https://github.com/quantumlib/Stim) and [PyMatching](https://github.com/oscarhiggott/PyMatching).

## Quickstart

Measure the 1/f vs. matched-white threshold (verified against the current API):

```python
import numpy as np
from nonmarkov_qec.noise.sum_of_ou import SumOfOUProcess
from nonmarkov_qec.noise.white import WhiteNoiseProcess
from nonmarkov_qec.benchmarks.sweep import run_sweep
from nonmarkov_qec.benchmarks.threshold import crossing_threshold

SIGMA = 1.0  # cancels in alpha = m*p0/sigma; one value for both arms (matched marginals)

# 1/f over tau in [0.5, 20] cycles, and the matched white baseline.
ou = SumOfOUProcess.from_frequency_band(
    f_min=1 / (2 * np.pi * 20), f_max=1 / (2 * np.pi * 0.5),
    n_components=6, sigma_total=SIGMA,
)
white = WhiteNoiseProcess(sigma_total=SIGMA)

grid = np.array([0.0026, 0.0032, 0.0038])

def threshold(process, model, seed):
    rows = run_sweep(
        process, model=model, distances=[3, 5], p_0_grid=grid,
        m=0.5, sigma=SIGMA, p_meas=None, shots=2000, n_traj=80, base_seed=seed,
    )
    def curve(d):
        pts = sorted((r for r in rows if r.distance == d), key=lambda r: r.p_0)
        return (np.array([r.p_0 for r in pts]),
                np.array([r.rate for r in pts]),
                np.array([r.stderr for r in pts]))
    p0, r3, s3 = curve(3)
    _,  r5, s5 = curve(5)
    return crossing_threshold(p0, r3, s3, r5, s5, rng=np.random.default_rng(0))

for proc, name, seed in ((white, "markovian", 0), (ou, "sum_of_ou", 1)):
    est = threshold(proc, name, seed)
    print(f"{name:10s} p_th = {est.p_th:.4g}  95% CI [{est.ci_lo:.4g}, {est.ci_hi:.4g}]")
```

Full sweeps that reproduce the v1 figures: `scripts/fine_scan.py`, `scripts/tau_c_sweep.py`.

### From device parameters, with three decoders

Give measured quantities in SI units, and compare the standard decoder, one that knows the true rates, and the correlation-aware one (about 10 s; the values are illustrative, not measurements):

```python
import nonmarkov_qec as nq

device = nq.DeviceCalibration(
    p_gate=1e-3, p_meas=1e-3, p_2q=1e-3,  # mean error probabilities
    m=0.5,                                # relative fluctuation of those rates
    tau_c=200e-6,                         # correlation time (s)
    rho=0.5,                              # fraction shared across qubits
    t_moment=1e-6,                        # duration of one gate layer (s)
)
model = nq.from_device_calibration(device)
res = model.run_point(5, shots=4000, n_traj=30, seed=0,
                      decoders=("blind", "oracle", "aware"))
for name in res.decoders:
    print(f"{name:7s} p_L = {res.rate(name):.2e} +/- {res.stderr(name):.1e}")
```

`DeviceCalibration.from_series` fits the rate, its fluctuation and its correlation time from a raw calibration time series.

## Roadmap

- [x] Project scaffold, CI, MIT license
- [x] Ornstein–Uhlenbeck process sampler with statistical validation
- [x] Sum-of-OU framework for 1/f-like spectra (fitted slope −0.998)
- [x] Small-code implementations: bit-flip, phase-flip, Shor
- [x] Noise injection layer (trajectory → per-gate Stim Z-errors)
- [x] Parameterized surface code (distance verified at d=3 and d=5) + PyMatching decoder
- [x] White-noise (Markovian) baseline + matched-marginal validation
- [x] Two-layer Monte-Carlo harness + bootstrap threshold extraction
- [x] Headline measurement: threshold vs. correlation time (Markovian vs. correlated)
- [x] Technical write-up ([`docs/results.md`](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/docs/results.md))
- [x] v2: correlated readout, two-qubit-gate and patch-wide noise placements
- [x] v2: oracle and correlation-aware decoders, with paired statistics
- [x] v2: device calibration entry point (`from_device_calibration`)

Possible next steps, not scheduled: estimating slow drift across many shots, event-level "streaky" correlations as in Kam et al., a third code distance, and calibration to a measured device.

## Design philosophy

Every module begins as a reviewed design note before any code is written — the notes in `docs/` record the physics and modeling decisions (PSD conventions, the diffusion-constant relation `D = 
σ²·τ_c`, the matched-marginal comparison, the rotated CX schedule). The goal is a tool whose correctness can be *read*, not just trusted.

## License

MIT — see [LICENSE](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/LICENSE).

## Related work & attribution

The v1 benchmark — surface-code logical error rates under non-Markovian (1/f) versus statistically matched Markovian noise — reproduces a known methodology. The closest prior work is:

> J. F. Kam, S. Gicev, K. Modi, A. Southwell, and M. Usman,
> "Detrimental non-Markovian errors for surface code memory,"
> *Quantum Science and Technology* **10**, 035060 (2025).
> [arXiv:2410.23779](https://arxiv.org/abs/2410.23779) ·
> [DOI](https://doi.org/10.1088/2058-9565/adebab) ·
> [code](https://github.com/jkfids/corrqec)

The noise generator, injection layer and benchmarking harness were built from scratch before the author was aware of this paper. Their correlations link error *events*; this library modulates error *rates*. v1's threshold invariance is consistent with their benign class, and v2's results do not contradict their detrimental ones. The contribution here is the **software**: a from-scratch, tested, documented toolkit, not a new scientific finding. The correlation-aware decoder is a single-shot variant of known adaptive reweighting methods, cited in [`docs/results_v2.md`](https://github.com/shivam1kamboj/nonmarkov_qec/blob/main/docs/results_v2.md).

Related: *Phys. Rev. A* **112**, 062419 (2025), arXiv:2506.15490.
