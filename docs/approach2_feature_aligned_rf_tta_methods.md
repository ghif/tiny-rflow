# Methods: Feature-Aligned, Manifold-Gated Rectified Flow Counterfactuals for Cross-Domain Chest X-Ray TTA

> **Status:** Research Design & Methods Specification (Approach 2 — Sampling-Side TTA, No JEPA)  
> **Target Repository:** `tiny-rflow` (M4 MPS Prototype) → `cxr-flow-tta` (TorchTPU 24-Pair Benchmark)  
> **Reference Baseline:** [Cross-Domain CXR Classification & TTA Report](file:///Users/mghifary/Work/Code/AI/medical-tpu/cxr-flow-tta/docs/2026-11-28-padchest-rectified-flow-report.pdf) | [RF TTA Literature Survey](file:///Users/mghifary/Work/Code/AI/tiny-rflow/docs/rectified_flow_tta_survey.md)

---

## 1. Motivation & Problem Formulation

### 1.1 Why Weight/BN-Updating TTA Fails on Multi-Label CXR
In our 24-pair cross-domain Chest X-Ray (CXR) benchmark (`63,791` test radiographs across CheXpert, PadChest, MIMIC-CXR, NIH ChestX-ray14, CXR-RAIT, and X-Raydar), **every classical parameter- and BatchNorm-updating TTA algorithm fails to beat unadapted inference (`No Adapt.`: `0.6941 ± 0.0457` macro AUROC) in aggregate**, even after leak-free validation tuning (`CoTTA`: `0.6940`, `RoTTA`: `0.6940`, `TENT`: `0.6922`, `CoWA`: `0.6918`, `AdaBN`: `0.6914`, `EATA`: `0.6908`).

The root cause is **entanglement between acquisition shift and severe multi-label prevalence shift** (e.g., Pleural Effusion prevalence varies from `6.45%` in PadChest to `72.35%` in CheXpert; Consolidation varies from `1.62%` in PadChest to `57.70%` in CXR-RAIT):
- When covariate/calibration mismatch is large (`chexpert → nih`: `0.6457 → 0.6685`), BN/entropy adaptation helps.
- When source features already generalize (`padchest → nih`: `0.7126`), replacing source BN stats or minimizing entropy **collapses performance** (`0.6589–0.6914`).

### 1.2 Setup & Constraints
We are given **two frozen models trained exclusively on a source domain $\mathcal{D}_{\text{src}}$**:
1. **A source classifier** $f_\phi = h_\phi \circ g_\phi : \mathbb{R}^{1 \times H \times W} \to \mathbb{R}^C$ (e.g., DenseNet-121 predicting $C=6$ thoracic pathologies), with frozen BatchNorm layers $\{(\mu_l^{\text{src}}, (\sigma_l^{\text{src}})^2)\}_{l=1}^L$.
2. **A source pixel-space Rectified Flow (1-RF) velocity field** $v_\theta(X_t, t) : \mathbb{R}^{1 \times H \times W} \times [0, 1] \to \mathbb{R}^{1 \times H \times W}$, trained on source couplings $(X_0, X_1)$ with $X_0 \sim \mathcal{N}(0, I)$, $X_1 \sim p_{\text{src}}$, and linear interpolation:
   $$X_t = t X_1 + (1 - t) X_0, \quad \mathcal{L}_{\text{RF}}(\theta) = \mathbb{E}_{t, X_0, X_1}\left[\| v_\theta(X_t, t) - (X_1 - X_0) \|_2^2\right].$$

**Goal:** Given an unseen target-domain radiograph $x_{\text{tgt}} \sim p_{\text{tgt}}$, generate a counterfactual source-projected image $\hat{x}_{\text{src}}$ via **sampling-time trajectory steering** such that:
1. **Acquisition style** (contrast, exposure, intensity curve, scanner noise) is projected onto $p_{\text{src}}$ and into $f_\phi$'s internal feature manifold.
2. **Anatomical and pathological content** (subtle lesions such as Pneumothorax pleural lines, Atelectasis, nodules) is strictly preserved.
3. **Zero weight updates** are applied to $f_\phi$ or $v_\theta$, making the method immune to label-prior drift and long-stream collapse.

---

## 2. Theoretical Framework

Naive input-space purification (e.g., SDEdit-style noising + unconditional RF integration) fails on CXR for three reasons: (i) heavy noise erases subtle lesions, (ii) visual similarity to $p_{\text{src}}$ does not guarantee alignment with $f_\phi$'s internal feature space (*Everything to the Synthetic*, Guo et al.), and (iii) unconditional projection degrades already well-aligned pairs like `padchest → nih`.

Approach 2 resolves all three via four coupled sampling-time mechanisms.

### 2.1 Trajectory Entry & Look-Ahead Terminal Estimate
Rather than integrating from pure noise $t=0$ (which destroys input structure) or running unstable backward ODE inversion from an OOD point $x_{\text{tgt}}$ at $t=1$, we enter the RF trajectory at an intermediate time $t_0 \in [0.5, 0.85]$ via partial linear interpolation:
$$X_{t_0} = t_0 x_{\text{tgt}} + (1 - t_0)\epsilon, \quad \epsilon \sim \mathcal{N}(0, I).$$

Because 1-RF learns straight-line trajectories pointing toward $X_1 - X_0$, at any intermediate state $X_t$ we have a closed-form **one-step look-ahead estimate** of the terminal counterfactual image:
$$\hat{X}_1(X_t, t) = X_t + (1 - t)\, v_\theta(X_t, t).$$
This allows all downstream structural and feature-alignment objectives to be evaluated directly on the **clean terminal estimate $\hat{X}_1$** rather than on noisy intermediate states $X_t$ (avoiding early-timestep misspecification, analogous to *Flow Map Trajectory Tilting* / FMTT).

### 2.2 Frequency-Decoupled Anatomical Preservation
In chest radiography, cross-hospital acquisition shifts (exposure, gamma/LUT curves, bit-depth scaling, soft-tissue contrast) reside predominantly in **low- and mid-spatial frequencies**, whereas fine diagnostic structures (rib edges, vascular markings, pneumothorax pleural lines, small nodules) reside in **high-spatial frequencies**.

Let $G_\sigma$ denote a fixed Gaussian low-pass filter of kernel scale $\sigma$, and define the high-pass residual operator $\mathcal{H}_{\text{high}}(x) = x - G_\sigma * x$ (equivalently, a radial high-pass mask in 2D FFT space with cutoff $r_c$). We anchor fine anatomical structure via:
$$\mathcal{L}_{\text{anat}}\big(\hat{X}_1, x_{\text{tgt}}\big) = \left\| \mathcal{H}_{\text{high}}(\hat{X}_1) - \mathcal{H}_{\text{high}}(x_{\text{tgt}}) \right\|_2^2.$$
*(Optional refinement: if a target scanner exhibits high-frequency grid/moiré noise, $\mathcal{H}_{\text{high}}$ can be replaced by a band-pass filter $\mathcal{H}_{[r_{\min}, r_{\max}]}$ that preserves anatomical edges while letting the RF attenuate ultra-high-frequency sensor noise.)*

### 2.3 Prevalence-Safe BatchNorm Feature-Manifold Alignment
To bridge the visual-vs.-feature gap **without** updating $f_\phi$'s weights or suffering from confirmation bias on $f_\phi(x_{\text{tgt}})$'s raw logits:
- We **never** backpropagate classification entropy or pseudo-labels from the final head $h_\phi$.
- Instead, we align the **early-to-mid internal feature statistics** of $f_\phi(\hat{X}_1)$ to the frozen source BatchNorm running statistics $\{(\mu_l^{\text{src}}, (\sigma_l^{\text{src}})^2)\}_{l \in \mathcal{L}_{\text{align}}}$.

Let $a_l(\hat{X}_1) \in \mathbb{R}^{B \times C_l \times H_l \times W_l}$ be the pre-BN activation tensor at DenseNet layer $l$. We compute its channel-wise mean and standard deviation across the spatial dimensions (and batch dimension when $B > 1$, or purely spatially when $B = 1$ for single-image online TTA):
$$\mu_l(\hat{X}_1) = \text{mean}_{b,h,w}\big(a_l(\hat{X}_1)\big), \quad \sigma_l(\hat{X}_1) = \sqrt{\text{var}_{b,h,w}\big(a_l(\hat{X}_1)\big) + \varepsilon}.$$
The feature-manifold alignment loss is:
$$\mathcal{L}_{\text{BN}}(\hat{X}_1) = \sum_{l \in \mathcal{L}_{\text{align}}} w_l \left( \left\| \mu_l(\hat{X}_1) - \mu_l^{\text{src}} \right\|_2^2 + \left\| \sigma_l(\hat{X}_1) - \sigma_l^{\text{src}} \right\|_2^2 \right).$$
Because early-to-mid convolutional layers encode local radiographic contrast, edges, and textures rather than global disease prevalence, matching $(\mu_l^{\text{src}}, \sigma_l^{\text{src}})$ pulls $\hat{X}_1$ into the exact feature distribution $f_\phi$ was calibrated on, **independent of target pathology prevalence**.

### 2.4 Guided ODE Update & Jacobian-Free Approximation
Integrating from $t = t_0$ to $t = 1$ with step size $\Delta t = (1 - t_0) / K$ ($K$ steps), the steered velocity field is:
$$\tilde{v}(X_t, t) = v_\theta(X_t, t) - \eta_t \, \nabla_{X_t} \mathcal{L}_{\text{guide}}\big(\hat{X}_1(X_t, t), x_{\text{tgt}}\big),$$
where:
$$\mathcal{L}_{\text{guide}}(\hat{X}_1, x_{\text{tgt}}) = \lambda_{\text{BN}}\, \mathcal{L}_{\text{BN}}(\hat{X}_1) + \lambda_{\text{anat}}\, \mathcal{L}_{\text{anat}}(\hat{X}_1, x_{\text{tgt}}).$$

**Computational Optimization (Jacobian-Free Guidance):**  
Computing exact $\nabla_{X_t} \mathcal{L}_{\text{guide}}$ requires backpropagating through the RF UNet $v_\theta$:
$$\nabla_{X_t} \mathcal{L}_{\text{guide}} = \left(I + (1-t)\frac{\partial v_\theta(X_t, t)}{\partial X_t}\right)^\top \nabla_{\hat{X}_1}\mathcal{L}_{\text{guide}}.$$
Since $t \in [t_0, 1]$ is already close to $1$ (so $(1-t)$ is small) and 1-RF trajectories are nearly straight, we can drop the UNet Jacobian and use the fast approximation:
$$\nabla_{X_t} \mathcal{L}_{\text{guide}} \approx \nabla_{\hat{X}_1}\mathcal{L}_{\text{guide}}\big(\hat{X}_1, x_{\text{tgt}}\big),$$
which requires **zero backward passes through $v_\theta$**—only a lightweight backward pass through the early blocks $\mathcal{L}_{\text{align}}$ of DenseNet-121. *(We will ablate exact vs. Jacobian-free guidance in Stage 1.)*

### 2.5 Manifold Gating (Zero-Regression Guarantee)
To guarantee that well-aligned source–target pairs (e.g., `padchest → nih`) are not degraded by unnecessary generative projection, we compute an alignment discrepancy score before running the ODE:
$$s(x_{\text{tgt}}) = \mathcal{L}_{\text{BN}}(x_{\text{tgt}}).$$
This requires only **one partial forward pass** through the early layers of $f_\phi$. Using a threshold $\tau$ (calibrated on source validation data as a high percentile, e.g., 95th percentile of in-domain $\mathcal{L}_{\text{BN}}(x_{\text{src,val}})$), we apply soft gating:
$$\alpha(s) = \text{clip}\left(\frac{s - \tau}{\tau_{\text{max}} - \tau}, 0, 1\right), \quad x_{\text{out}} = \alpha(s)\, \hat{X}_1^{\text{guided}} + \big(1 - \alpha(s)\big)\, x_{\text{tgt}}.$$
When $s \le \tau$, $\alpha = 0$ and the RF sampler is **skipped completely** (zero latency overhead, exact `No Adapt.` accuracy).

---

## 3. Pseudocode

```python
# Inputs: x_tgt [B, 1, H, W], frozen classifier f_phi, frozen RF v_theta
# Hyperparams: t0, K (steps), eta, lam_bn, lam_anat, tau, tau_max

# 1. Manifold Gate (1 cheap partial forward pass)
s = compute_bn_discrepancy(f_phi, x_tgt)  # L_BN(x_tgt)
alpha = clamp((s - tau) / (tau_max - tau), 0.0, 1.0)

if alpha.max() == 0.0:
    return f_phi(x_tgt), x_tgt  # Skip RF completely

# 2. Trajectory Entry
eps = torch.randn_like(x_tgt)
x_t = t0 * x_tgt + (1.0 - t0) * eps
dt = (1.0 - t0) / K

# 3. Steered Euler Integration (t0 -> 1)
for k in range(K):
    t = t0 + k * dt
    with torch.no_grad():
        v = v_theta(x_t, t)
    x1_hat = (x_t + (1.0 - t) * v).detach().requires_grad_(True)

    loss_bn = compute_bn_discrepancy(f_phi, x1_hat)
    loss_anat = high_freq_l2(x1_hat, x_tgt)
    loss = lam_bn * loss_bn + lam_anat * loss_anat

    # Jacobian-free guidance gradient wrt x1_hat
    grad = torch.autograd.grad(loss, x1_hat)[0]
    v_guided = v - eta * grad
    x_t = x_t + dt * v_guided

# 4. Soft Blend & Frozen Classification
x_out = alpha * x_t + (1.0 - alpha) * x_tgt
logits = f_phi(x_out)
return logits, x_out
```

---

## 4. Two-Stage Implementation Strategy

### Stage 1: MacBook Apple M4 (MPS) Prototype (`tiny-rflow`)
**Objective:** Validate all four mechanisms rapidly on M4 MPS before committing TPU compute.

1. **Datasets & Shift Protocol:**
   - **Primary Proxy:** `ChestMNIST` at **`64×64`** (and **`128×128`**) grayscale (`78,468` train / `11,219` val / `22,433` test, 14 multi-label pathologies).
   - **Simulated Hospital Shifts on Test Split:**
     - *Acquisition shift:* random gamma ($\gamma \in [0.6, 1.6]$), contrast/brightness scaling, polarity inversion (subset), and portable-scanner Poisson/grid noise.
     - *Prevalence shift:* subsample test cohorts to create extreme class-imbalance skews (mimicking PadChest vs. CheXpert).
     - *Well-aligned control:* clean in-domain `ChestMNIST` test set (must show zero degradation via Manifold Gating).
   - **Real Cross-Domain Mini-Benchmark:** `ChestMNIST ↔ PneumoniaMNIST` (`64×64`, shared *Pneumonia* head) testing adult-vs.-pediatric shift.
2. **Models (M4-Friendly Scale):**
   - **Classifier $f_\phi$:** Lightweight DenseNet-121 (or ResNet-18/34) adapted for `1×64×64` / `1×128×128`, trained on clean `ChestMNIST`.
   - **RF Velocity Field $v_\theta$:** Pixel-space UNet from `rflow/model.py` adapted for 1-channel `64×64` (~15M–25M params), trained with 1-RF + EMA + Logit-Normal timestep sampling (`rflow/flow.py`).
3. **Key Ablations on M4:**
   - Entry time $t_0 \in \{0.50, 0.65, 0.80\}$ and steps $K \in \{4, 8, 16\}$.
   - Guidance ablation: `Unconditional RF` vs. `+ L_anat` vs. `+ L_BN` vs. `+ Manifold Gate`.
   - Layer selection $\mathcal{L}_{\text{align}}$: early blocks (`denseblock1–2`) vs. all blocks (`denseblock1–4`).
   - Exact UNet backprop vs. Jacobian-free $\nabla_{\hat{X}_1}$ approximation.
   - Single-sample ($B=1$) vs. batch ($B=64$) BN moment matching.

### Stage 2: TorchTPU Full-Scale Benchmark (`224×224`, 24 Pairs)
**Objective:** Beat `No Adapt.` (`0.6941` mean AUROC) and all 6 TTA baselines across the 20 cross-domain pairs (`63,791` radiographs) without collapsing `padchest → nih`.

1. **Source RF Training on TorchTPU:**
   - Train `1×224×224` pixel-space RF UNet (~50M–80M params) on **PadChest** (`~160k` images) and **CheXpert** using `bfloat16` autocast + EMA.
   - *(Optional Stage 2b)*: Apply **2-RF Reflow** (`scripts/train.py` reflow pattern) so $K=2\text{–}4$ Euler steps suffice at test time, keeping wall-clock latency competitive with `TENT`/`CoTTA`.
2. **Frozen Classifiers:**
   - Use the exact `torchxrayvision==1.5.7` `densenet121-res224-*` checkpoints from the baseline report.
3. **Leak-Free Validation & Evaluation Protocol:**
   - Tune $(\tau, t_0, K, \eta, \lambda_{\text{BN}}, \lambda_{\text{anat}})$ strictly on the disjoint `val` splits (`chexpert.sample.val.csv`, PadChest `valid`).
   - Lock one global configuration and evaluate once across all 24 pairs.

---

## 5. Evaluation & Reviewer-Proofing Checklist

To clear top-venue (MICCAI / NeurIPS / ICLR / TMI) standards, every experiment must report:
1. **Aggregate & Worst-Case Cross-Domain AUROC:** 20-pair mean AUROC, std, worst-case floor (must beat `No Adapt.` `0.6941` mean and `0.6346` min), and wins/20.
2. **Zero-Regression Check on Aligned Pairs:** Explicit verification that `padchest → nih` (`0.7126`) and in-domain pairs do not drop.
3. **Clinical Safety / Pathology-Preservation Audit:**
   - Per-pathology AUROC breakdown (especially subtle findings: **Pneumothorax** and **Atelectasis**).
   - False-negative flip rate: fraction of true-positive cases where $f_\phi(\hat{X}_1)$ flips below threshold compared to $f_\phi(x_{\text{tgt}})$.
   - Visual counterfactual inspection: side-by-side $(x_{\text{tgt}}, \hat{X}_1, |\hat{X}_1 - x_{\text{tgt}}|)$ difference maps verifying that changes localize to global contrast/exposure rather than erasing lesions.
4. **Runtime & Memory Footprint:** Wall-clock time (seconds per cohort) vs. compiled `No Adapt.` (`7.47s` on CheXpert) and `TENT`/`CoTTA` (`28.9s`/`32.5s`), plus gating skip rate (% of batches/samples that bypass ODE sampling).
