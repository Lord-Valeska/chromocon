# CCMP-v4 — bounded multiscale time-change covariance: derivations

Notation: one nuclear axis a. Units k are 500-kb V2 spans, with the A/B/U label lab_k. η is the CCMP-v2 latent log-density field: η_k = μ + δ_{lab_k} + e_k + a, where e is AR(1)(σ_e, φ) and a ~ N(0, σ_a²). We write ζ = η − η₀ for its centred value.

## 1  Legacy model and the source of diffusion

CCMP-v2: X_i = x₀ + Σ_{j<i} s_j ΔX0_j, with s = exp(η) and X0 a stationary Gaussian process (kernels S + M + T). Summation by parts (v3, `MATH_derivations.md` §8) gives

X_i − X_0 = s_{i−1}X0_i − s_0X0_0 − Σ_{j=1}^{i−1}(s_j − s_{j−1}) X0_j.

The last sum has variance ≈ i·D, with D = Σ_τ C_Δs(τ) K₀(τh) > 0. The MSD therefore grows linearly and without bound, even though X0 alone has a bounded variogram.

## 2  Bounded model

X(g) = x₀ + Z(g), with x₀ ~ N(0, τ₀² s_a) independent of Z, and Z | η ~ GP(0, K_η^{(a)}), where

K_η^{(a)}(g,g′) = λ_{S,a} k_S(τ_S(g) − τ_S(g′)) + λ_{M,a} k_M(τ_M(g) − τ_M(g′)) + λ_{T,a} k_T(g − g′),

with

- k_c(d) = c_c exp(−(|d|/ℓ_c)^{α_c}), 0 < α_c ≤ 2;
- τ_S(g) = ∫₀^g a_S(ζ(u)) du and τ_M(g) = ∫₀^g w_{lab(u)} a_M(ζ(u)) du;
- a_c(ζ) = exp(κ_c ζ) > 0.

Per-axis amplitude factors:

- λ_{·,x} = λ_{·,y} = 1.
- On z: λ_{S,z} = zf (optical / short-scale compression, as in v2), and (λ_{M,z}, λ_{T,z}) express the nuclear-scale flattening of the meso and territory components. They are fitted on chr2 z data in the chr2 frame (zf = 0.6) and rescaled by zf_ds/0.6 for other data sets.
- s_a is the translation scale (s_z = zf).

**Proposition 1 (PSD).** For every η, every axis and every finite point set {g_i}, the covariance matrix [K_η^{(a)}(g_i, g_j)] is positive semidefinite. It is positive definite if the g_i are distinct.

*Proof.* exp(−|t|^α) is the characteristic function of a symmetric α-stable law for 0 < α ≤ 2. By Bochner's theorem, k_c(d) = c exp(−|d/ℓ|^α) is a positive-definite function on ℝ. For any map u: ℝ → ℝ the matrix [k_c(u(g_i) − u(g_j))] is a Gram matrix of k_c at the points u_i = u(g_i), hence PSD. Because a_c > 0, τ_c is strictly increasing, so distinct g_i give distinct u_i and the matrix is PD. Sums of PSD matrices with non-negative weights λ_{c,a} are PSD, and adding the translation term τ₀² s_a 11ᵀ keeps it PSD. ∎

**Proposition 2 (bounded variogram, independent of η).** For all g, g′ and every realisation of η:

0 ≤ Var(Z(g) − Z(g′) | η) = Σ_c 2 λ_{c,a}[c_c − k_c(Δτ_c)] < 2 Σ_c λ_{c,a} c_c =: V̄_a,   with Δτ_T = g − g′.

Hence E_η Var(...) < V̄_a as well, and E|X(g) − X(g′)|² ≤ Σ_a V̄_a for every separation. Translation cancels in all differences.

*Proof.* 0 < k_c(d) ≤ k_c(0) = c_c. ∎

Numerically, the supremum over prior draws and adversarial η patterns (constant ±3 and ±6 sd, ±3-sd step, 10-Mb alternating blocks) stays below V̄ (`v4_05_long_chain.json`, `sup_check`). As |g − g′| → ∞, Δτ_c → ∞ because the rates are bounded below on every realisation, so Var → V̄_a: the MSD saturates at a plateau.

**Translation, relative position and anisotropy consistency.** The per-axis covariance of the Greville values, C_a(η) = s_aτ₀²11ᵀ + K_η^{(a)}, is the only object used in all three places, implemented once as `cov_X(eta, a)`:

- prior and Matheron draws (Cholesky of C_a);
- the η marginal likelihood (S_a = W C_a Wᵀ, with W = A G⁻¹);
- the conditional c₀ | y.

The x and y axes share C_x = C_y; z uses s_z = zf on the translation and λ_{·,z} on the three components.

## 3  η → warp mapping

Per-axis increment variance of component c at Greville spacing h (0.5 Mb; for M in label X the coordinate spacing is w_X h):

V_c(a) = 2c_c [1 − exp(−(a h_c/ℓ_c)^{α_c})],   elasticity ε_c(a) = d log V_c / d log a = α_c x e^{−x}/(1 − e^{−x}),  x = (a h_c/ℓ_c)^{α_c}.

**Small-distance approximation.** For x → 0, V_c ≈ 2c(a h/ℓ)^α. Matching a spatial amplitude factor exp(ζ) then gives a = exp(2ζ/α). This is the mapping the task statement cites.

**It fails at 500 kb** (`v4_01_mapping.json`). At a = 1, with the U-label M coordinate (w_U = 0.689):

| component | V(0.5 Mb) per axis | fraction of saturation 2c | elasticity |
|---|---|---|---|
| S (ℓ = 0.163, α = 1.51) | 0.0402 | 99.6 % | 0.036 |
| M (ℓ = 3.652, α = 1.255) | 0.0359 | 5.0 % | 1.22 |
| T | 0.0004 | 0.02 % | 1.57 |

The S component is saturated at the Greville spacing: it acts as white noise at the spline level and cannot raise local density.

- With a common warp, the elasticity of the total increment variance is 0.60. The density slope then needs κ ≈ 2/0.60 = 3.3, versus 1.3–1.6 from the small-distance rule.
- The naive mapping a_c = exp(2ζ/α_c) yields a contour-length slope of only 0.49 in the exact Monte-Carlo spline computation, and it leaks into folding (d log(R/L)/dζ = 0.18).

**Exact spline mapping.** The criterion is that the V2-spline unit contour length L(ζ) of a homogeneous region should satisfy log L(ζ) − log L(0) ≈ ζ for ζ ∈ [−0.5, 0.5], the exact response of the legacy model, with no folding coupling (d log(R/L)/dζ ≈ 0). A grid over (κ_S, κ_M) (`v4_02_mapping_refine.json`) gives κ_S = 3.0 and κ_M = 2.6:

- slope 1.005;
- rms deviation from the identity 0.035;
- maximum deviation 0.068;
- folding coupling 0.013.

The compaction side (ζ < 0) is carried mainly by the S warp. Slowing S re-correlates neighbouring Greville values. The expansion side (ζ > 0) is carried by the M warp.

## 4  A/B compensation in the time-change family

In a homogeneous region of label X with offset δ_X, the law of the Greville values depends only on

(r_S, r_M) = (a_S(δ_X), w_X a_M(δ_X)).

S is saturated for r_S ≳ 1, so the 500-kb density is effectively a function of r_M, and so is the 1–2-Mb folding. Equal A/B density therefore forces r_M(B) ≈ r_M(A), i.e. w_B a_M(δ_B) ≈ 1. That makes the meso coordinates of A and B identical and removes the A/B folding difference.

Numerically (Greville level, v2 parameters):

| variant | δ′_B | log L_B − log L_A | log(R/L)_A − log(R/L)_B |
|---|---|---|---|
| legacy v2-AB (amplitude scaling) | 0.233 | +0.008 | 0.134 |
| bounded AB, uncompensated | 0 | −0.226 | 0.138 |
| bounded AB, compensated | 0.318 | −0.001 | 0.001 (effective rate ratio 0.995) |

**Consequence.** In the bounded time-change family, A/B density compensation remains necessary for the empirically shared density, but it cannot coexist with the A/B folding difference. The density/folding division of labour of the AB variant is broken. The neutral variant (no labels) keeps it (folding coupling 0.013).

Keeping both would require a bounded, compartment-dependent *amplitude*, e.g. K = σ(g)σ(g′)k(Δτ) with bounded σ, which is still PSD and bounded. That is outside the requested family and is not studied.

## 5  Decomposition of long-range variance (`v4_05_long_chain.json`)

At separation s, per axis xy:

- (i) diffusion: MSD_A(s) − MSD_{C_N}(s) (legacy random minus legacy fixed η);
- (ii) A/B extra variance: MSD_B − MSD_A (legacy) and MSD_E − MSD_D (bounded);
- (iii) residual territory mismatch: MSD_D(s) versus data, with diffusion removed.

(i) is zero by construction in the bounded family (Proposition 2). (iii) is judged across data sets, chromosomes and cells (`v4_05` genome-scale shapes) before any non-stationary territory component is considered.

## 6  z amplitude factors: consistency and transfer

The per-axis factors λ_{c,z} enter only through C_z(η) = zf·τ₀²11ᵀ + Σ_c λ_{c,z} K_c(η). This single object serves prior sampling, the η likelihood and the conditional covariance, so Proposition 1 (PSD) and Proposition 2 (bound V̄_z = 2Σ_c λ_{c,z} c_c) hold unchanged.

Because the factors differ by component, the implied z/xy variogram ratio depends on scale:

r(s) = Σ_c λ_{c,z} γ_c(s) / Σ_c γ_c(s),   γ_c(s) = c_c − k_c(Δτ_c(s)).

It runs from ≈ zf at short scale, where S dominates, to λ_{T,z} at long scale.

- **Su 2020 chr21 50 kb** (zf = 0.70): data r = 0.73 / 0.63 / 0.56 / 0.51 / 0.45 / 0.36 at 0.25 / 0.5 / 1 / 2 / 5 / 10 Mb.
  - Bounded candidate (factors fitted on chr2, rescaled by zf/0.6): 0.72 / 0.62 / 0.51 / 0.41 / 0.35 / 0.33.
  - Legacy, single factor zf: 0.83 / 0.79 / 0.76 / 0.73 / 0.71 / 0.71.
- **Su 2020 chr2 250 kb (training)** (zf = 0.60): data r = 0.67 / 0.60 / 0.51 / 0.43 / 0.34 at 0.25 / 0.5 / 1 / 2 / 5 Mb.
  - Candidate: 0.70 / 0.54 / 0.42 / 0.34 / 0.30. Stage 3 fitted the factors on the z MSD at 5–80 Mb only, so the 1–2 Mb ratio is 18–21 % low even on the training data.
  - Legacy: 0.81 / 0.71 / 0.66 / 0.63 / 0.62.
- **Su 2020 chr2p replicate 250 kb** (zf = 0.87): data r = 0.89 / 0.85 / 0.80 / 0.73 / 0.58 at 0.25 / 0.5 / 1 / 2 / 5 Mb.
  - Candidate (rescaled by zf/0.6): 0.79 / 0.67 / 0.55 / 0.47 / 0.41. Its z MSD at 1–2 Mb is 32–38 % below the data.
  - Legacy: 0.92 / 0.90 / 0.89 / 0.88 / 0.87.
  - So the z flattening differs even between two Su 2020 imaging sessions of the same locus, and the proportional zf/0.6 rescaling does not transfer it.
- **Su 2020 chr21 G1** (zf = 0.72): data r = 0.71 / 0.68 / 0.64 / 0.62 / 0.55 at 0.25 / 0.5 / 1 / 2 / 5 Mb. Candidate 0.73 / 0.63 / 0.52 / 0.42 / 0.36; legacy 0.84 / 0.80 / 0.77 / 0.75 / 0.73.
- **Bintu 2018** (2-Mb region, zf = 0.85): data r ≈ 1.0 at 0.3–1.5 Mb. The rescaled candidate gives 0.72–0.48, the legacy model 0.89–0.86.

So the scale-dependent z flattening is a property of the imaging frame. It differs between two Su 2020 sessions of the same locus (chr2 vs the chr2p replicate) and is absent in Bintu 2018. In the candidate, (λ_{M,z}, λ_{T,z}) are therefore **measurement-frame parameters**, to be set per imaging data set. Setting λ_{c,z} = zf for all c recovers the isotropic case. This is the `D_bounded_N_isoz` attribution run in Task D (Bintu and the chr2p replicate), which is not a recalibration.
