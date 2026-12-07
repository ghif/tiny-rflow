# Literature Survey: State-of-the-Art Test-Time Adaptation (TTA) Algorithms Based on Rectified Flows and Flow Matching

> **Date:** December 7, 2026  
> **Note on Sources:** Literature metadata and abstracts were retrieved using arXiv search (`literature-search-arxiv`) and web search. Please review the [arXiv API Terms of Use](https://info.arxiv.org/help/api/index.html) and verify the license of each referenced paper for any usage restrictions.

---

## 1. Background & Core Tensions

Rectified Flows (RF) and Flow Matching (FM) learn a continuous-time velocity field $v_\theta(X_t, t)$ governing an Ordinary Differential Equation (ODE):

$$\frac{dX_t}{dt} = v_\theta(X_t, t), \quad t \in [0, 1]$$

which transports a base distribution $\pi_0$ (e.g., Gaussian noise or a degraded/source input) to a target data distribution $\pi_1$ along straight or nearly straight trajectories. When applied to **Test-Time Adaptation (TTA)**, **Test-Time Scaling (TTS)**, and **Inference-Time Alignment**, this formulation introduces two defining tensions:

1. **Deterministic Efficiency vs. Exploration:** Straightened ODE paths drastically reduce the Number of Function Evaluations (NFEs), making inference-time intervention computationally cheap. However, deterministic sampling breaks classic diffusion-based TTA/TTS techniques (e.g., particle filtering, Sequential Monte Carlo with SDE noise, or policy-gradient RL rollouts) that rely on stochasticity for trajectory exploration.
2. **Two Distinct Operational Regimes:**
   - **Downstream / Discriminative TTA:** Using a frozen or lightly adapted RF/FM model as a generative prior, domain aligner, or target-to-source purifier/translator to protect downstream models (segmentation, 3D detection, classification, robotics) under distribution shift.
   - **Generative Test-Time Adaptation & Scaling:** Steering a pretrained RF/FM model (e.g., Stable Diffusion 3/3.5, FLUX.1, or flow-matching VLAs) at inference time toward unseen distributions, human-preference rewards, or structural constraints without full retraining.

---

## 2. Taxonomy of State-of-the-Art Algorithms

### Pillar A: Generative-Prior & Trajectory-Aligned TTA for Perception and Imaging

These methods deploy rectified flows or flow matching to bridge domain gaps in downstream vision and medical imaging tasks under covariate shift.

* **TTA-Flow (*Trajectory-Aligned Time-Independent Flow*)** — Hucke et al. (2026), [arXiv:2606.18876v2](https://arxiv.org/pdf/2606.18876v2)
  * **Problem:** Cross-device domain shift in Optical Coherence Tomography (OCT) segmentation (e.g., low-cost vs. high-end scanners).
  * **Mechanism:** Uses a flow-matching prior to generate clean surrogate images from noisy test inputs. To prevent pixel-distribution mismatches along the ODE trajectory, it aligns the test image's histogram to synthetic reference trajectories and **removes time conditioning** from the velocity network so the flow tolerates deviations in real-world noise distributions.
  * **Properties:** Gradient-free at test time; achieves state-of-the-art segmentation of Age-related Macular Degeneration (AMD) biomarkers across devices.
* **MC-GenRef / TT-GPR (*Test-Time Generative Posterior Refinement*)** — Cho et al. (2026), [arXiv:2604.04470v1](https://arxiv.org/pdf/2604.04470v1)
  * **Problem:** Mammography microcalcification segmentation under cross-site shift without real dense pixel annotations.
  * **Mechanism:** Trains a base segmentor and a **seed-conditioned rectified-flow (RF) generator** on synthetic image-mask pairs. At test time, TT-GPR treats segmentation as approximate posterior inference: it derives a sparse seed from current predictions, forms seed-consistent RF projections, converts them into case-specific surrogate targets via the frozen segmentor, and iteratively refines logits with overlap-consistent and edge-aware regularization.
* **DriveFlow (*Rectified Flow Adaptation for 3D Object Detection*)** — Lin et al. (AAAI 2026), [arXiv:2511.18713v1](https://arxiv.org/pdf/2511.18713v1)
  * **Problem:** Out-of-distribution (OOD) generalization for vision-centric 3D object detection in autonomous driving.
  * **Mechanism:** Adapts noise-free editing paths derived from text-conditioned velocities in pretrained T2I flow models (e.g., Stable Diffusion 3) using frequency decomposition: (1) **High-Frequency Foreground Preservation** (a high-frequency alignment loss to maintain exact 3D object geometry) and (2) **Dual-Frequency Background Optimization** (balancing semantic consistency and editing flexibility).
* *(Terminology Disambiguation)* **Flow-TTA** — Wang et al. (*Pattern Recognition*, 2026) addresses *manifold rectification* of visual-textual embeddings for Vision-Language Model (CLIP) TTA rather than Rectified Flow ODE generative modeling.

---

### Pillar B: Stochasticity-Restoring & Particle-Based Test-Time Scaling

To restore trajectory exploration in deterministic RF/FM ODEs, these methods reintroduce controlled diversity across candidate samples.

* **VP-SDE Conversion & Rollover Budget Forcing (RBF)** — Kim et al. (NeurIPS 2025), [arXiv:2503.19385v5](https://arxiv.org/pdf/2503.19385v5)
  * **Mechanism:** Enables particle-based inference-time scaling for flow models via three components: (1) converting the deterministic ODE into an **SDE-based generator**, (2) **interpolant conversion** (specifically to variance-preserving/VP interpolants) to broaden the search space, and (3) **Rollover Budget Forcing (RBF)** to adaptively reallocate unused computational budgets across timesteps.
* **Noise-Rejuvenated Sequential Monte Carlo (NR-SMC)** — Lian, Zhao, & Schön (2026), [arXiv:2610.25479v2](https://arxiv.org/pdf/2610.25479v2)
  * **Mechanism:** Preserves the flow-matching interpolation form without converting the sampler to an SDE. It perturbs each resampled SMC particle by changing its **source noise** and reconstructing a valid intermediate state using its current endpoint estimate, paired with a **look-ahead mechanism** to refine resampled particles before importance weighting. Evaluated on Stable Diffusion 3, FLUX.1-dev, and Z-Image.
* **DOG-Trim (*Repel + NARF*)** — Yu et al. (2025), [arXiv:2511.22242v3](https://arxiv.org/pdf/2511.22242v3)
  * **Problem:** Global trajectory pruning in flow-matching models suffers from sharp, low-diversity distributions and early-stage reward-model bias.
  * **Mechanism:** Combines **Repel** (a token-level diversity mechanism that expands the candidate search space) with **NARF** (Noise-Aware Reward Fine-Tuning) to correct early-denoising reward rankings, achieving ~2× performance improvement over scaling-free baselines at matched compute.

---

### Pillar C: Flow-Map, Optimization-Guided, & RL-Based Inference-Time Adaptation

These algorithms directly steer the velocity field or terminal state using reward gradients, differentiable losses, or test-time reinforcement learning.

* **Flow Map Trajectory Tilting (FMTT)** — Sabour et al. (2025), [arXiv:2511.22688v2](https://arxiv.org/pdf/2511.22688v2)
  * **Problem:** Reward functions are typically only well-defined on the clean data distribution ($t=1$), making intermediate reward-gradient guidance ill-posed.
  * **Mechanism:** Exploits a **flow map**—relating instantaneous velocity to the terminal transport map—to compute exact look-ahead reward gradients. Supports both exact importance-weighted sampling and local maximizer search for complex rewards (e.g., VLM-based image editing).
* **Flow-TTRL (*Test-Time Reinforcement Learning for Flow Matching*)** — Chen et al. (ICML 2026)
  * **Mechanism:** Treats intermediate latent states of a flow-matching model as an implicit RL policy and optimizes trajectories per prompt at test time without permanent weight updates. Uses a two-stage schedule: **Proximal/Pairwise Reward Difference Prediction (PRDP)** in early high-noise regimes for structural stability, followed by **Group Relative Policy Optimization (GRPO)** in later low-noise regimes for fine-grained alignment (demonstrated on SD 3.5-Medium and FLUX.1-dev).
* **GuideFlow3D** — Sarkar et al. (2025), [arXiv:2510.16136v1](https://arxiv.org/pdf/2510.16136v1)
  * **Mechanism:** Training-free, optimization-guided rectified flow for 3D appearance transfer. Periodically injects gradients from differentiable part-aware appearance and self-similarity losses into the deterministic RF sampling trajectory.
* **ResFlow-Tuner** — Bai et al. (2026), [arXiv:2603.22027v1](https://arxiv.org/pdf/2603.22027v1)
  * **Mechanism:** Built on FLUX.1-dev (MM-DiT) for real-world image restoration; pairs unified multi-modal fusion with a training-free test-time scaling loop that steers the denoising direction using reward model feedback.

---

### Pillar D: Non-Parametric Basis Projection & Low-Dimensional Adaptation

These works adapt to unseen distributions mathematically via subspace projection or geometry-aware time discretization.

* **Function Projection for Flow Matching (FP-FM)** — Ingebrand et al. (2026), [arXiv:2605.06272v2](https://arxiv.org/pdf/2605.06272v2)
  * **Problem:** Many-shot generative adaptation to unseen target distributions from example data points.
  * **Mechanism:** Learns basis functions spanning velocity fields across training distributions. At test time, given samples from an unseen target distribution, FP-FM computes a **closed-form least-squares projection** onto the learned basis (with optional time-dependent coefficients), adapting generation without gradient-based fine-tuning.
* **Low-Dimensional Adaptation of Rectified Flow** — Roy, Rinaldo, & Sarkar (2026), [arXiv:2601.15500v5](https://arxiv.org/pdf/2601.15500v5)
  * **Contribution:** Establishes theoretical and algorithmic guarantees showing that RF automatically adapts to the intrinsic low dimensionality $k$ of a target distribution's support, achieving $O(k/\varepsilon)$ iteration complexity (up to log factors) via end-point adapted time-discretization schedules and a stochastic RF sampler derived through stochastic localization.

---

### Pillar E: Test-Time Adaptation of Flow-Matching Vision-Language-Action (VLA) Policies

Flow-matching action decoders have become standard in robotic manipulation/VLAs, driving TTA and TTS methods for deployment shifts and multimodal action collapse:

* **Retrieve-then-Steer** — Zhao et al. (2026), [arXiv:2605.10094v2](https://arxiv.org/pdf/2605.10094v2): Non-parametric TTA for frozen flow-matching VLAs. Stores progress-calibrated successful observation-action segments in an online memory, retrieves consistent elite action priors, and injects them into intermediate flow-matching states via confidence-adaptive prior guidance.
* **Verify, Act, Distill (VAD)** — Hiratsuka, Yamamori, & Morimoto (2026), [arXiv:2610.14885v1](https://arxiv.org/pdf/2610.14885v1): Consolidates test-time compute (verifier-weighted aggregation of multiple flow-matching action candidates) into LoRA parameters using the standard flow-matching loss on successful adaptation episodes.
* **TACO** — Yang et al. (2025), [arXiv:2512.02834v1](https://arxiv.org/pdf/2512.02834v1) & **Action Dynamic Sampling (ADS)** — Zhao et al. (2026), [arXiv:2610.14588v1](https://arxiv.org/pdf/2610.14588v1): Address inference-time noise fragility and *proposal contraction* in flow-matching VLAs via gradient-free pseudo-count verification (anti-exploration) and flow-support-weighted proposals.

---

## 3. Input-Space TTA: Visually "Undoing" Target-Domain Shifts Back to the Source Domain

A dedicated sub-family of RF/FM-based TTA methods leaves the downstream task model completely frozen and instead **visually translates, purifies, or restores** shifted target inputs $x_{\text{target}}$ back onto the clean source distribution $\hat{x}_{\text{source}}$. Compared to diffusion-based purification (which injects heavy Gaussian noise and denoises along curved trajectories), RF/FM methods use straight-path ODE transport to undo shifts in fewer steps while preserving semantic structure.

### Key Methods

1. **Cross-Domain / Hardware Shift Removal:**
   * **TTA-Flow** ([arXiv:2606.18876v2](https://arxiv.org/pdf/2606.18876v2)): Projects noisy/low-cost OCT scans back into clean source-like surrogates via histogram-to-trajectory matching and time-independent velocity fields.
2. **Test-Time Adversarial & Corruption Purification:**
   * **FlowPure** — Collaert et al. (2025), [arXiv:2505.13280v2](https://arxiv.org/pdf/2505.13280v2): Uses Continuous Normalizing Flows trained via Conditional Flow Matching (CFM) to learn direct transport mappings from adversarially perturbed inputs back to the clean source manifold, outperforming diffusion-based purifiers.
   * **FMVP (*Masked Flow Matching for Adversarial Video Purification*)** — Tang et al. (2026), [arXiv:2601.02228v2](https://arxiv.org/pdf/2601.02228v2): Shatters global spatiotemporal adversarial structures in videos via physical masking and reconstructs clean source-like frames using a CFM inpainting objective along straight trajectories.
3. **Adaptive Denoising & Degradation Removal:**
   * **Quantitative Flow Matching for Adaptive Image Denoising** — Duan et al. (2026), [arXiv:2604.02392v1](https://arxiv.org/pdf/2604.02392v1): Estimates the input noise level from local pixel statistics at inference time and dynamically adapts the flow trajectory (starting time $t$, integration steps, and step-size schedule) to undo the exact corruption level without over-smoothing.
   * **I2I-RFR (*Image-to-Image Rectified Flow Reformulation*)** — Iizuka, Okamoto, & Fukui (2026), [arXiv:2603.20186v2](https://arxiv.org/pdf/2603.20186v2): Recasts standard I2I regression networks as continuous-time rectified-flow transport models, enabling progressive ODE refinement for image translation and restoration in as few as 3 explicit solver steps.
   * **TGFusion** — Niu et al. (2026), [arXiv:2608.00530v1](https://arxiv.org/pdf/2608.00530v1): Text-guided latent flow matching that unifies degradation suppression and cross-modal (infrared-visible) image fusion under complex single and compound degradations.

### Critical Caveat: Visual Similarity vs. Feature-Space Alignment

As demonstrated in diffusion-driven TTA (*Everything to the Synthetic*, Guo et al., CVPR, [arXiv:2406.04295](https://arxiv.org/abs/2406.04295)), **even when a generative model visually undoes a shift so $\hat{x}_{\text{source}}$ looks indistinguishable from real source data, subtle residual artifacts can still misalign with the frozen downstream model's feature space.** Effective RF/FM input-space TTA systems address this either by:
- **Aligning the input trajectory to source statistics at inference** (e.g., *TTA-Flow*'s histogram-to-trajectory matching and time-independent flow), or
- **Pairing the RF prior with iterative test-time posterior refinement of downstream logits** (e.g., *MC-GenRef / TT-GPR*).

---

## 4. Comparative Summary

| Algorithm | Category | Weight Updates? | Gradient-Free Inference? | Core Adaptation Mechanism | Primary Domain |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TTA-Flow** | Input-Space / Perception TTA | No | Yes | Trajectory histogram matching + time-independent flow | Medical Imaging (OCT) |
| **FlowPure** | Adversarial Purification | No | Yes | CFM direct transport from perturbed to clean manifold | Image Classification |
| **FMVP** | Adversarial Purification | No | Yes | Physical masking + CFM inpainting along straight paths | Video Recognition |
| **Quantitative FM** | Adaptive Denoising | No | Yes | Local noise estimation + adaptive ODE start/steps | Image Restoration |
| **I2I-RFR** | I2I Translation / Restoration | No | Yes | Continuous-time RF reformulation of I2I regression (3 steps) | I2I / Video Restoration |
| **MC-GenRef (TT-GPR)** | Perception TTA | No (logits only) | No (logit opt.) | Seed-conditioned RF posterior refinement | Mammography Seg. |
| **DriveFlow** | Perception TTA / Data | No | No (path opt.) | Frequency-decomposed RF path editing | 3D Object Detection |
| **VP-SDE + RBF** | Test-Time Scaling | No | Yes | Interpolant conversion to VP-SDE + Rollover Budget Forcing | T2I Flow Models |
| **NR-SMC** | Test-Time Scaling | No | Yes | Source-noise perturbation + look-ahead SMC | T2I (SD3, FLUX.1) |
| **DOG-Trim** | Test-Time Scaling | No (NARF offline) | Yes (at inference) | Token-level `Repel` + Noise-Aware Reward Fine-Tuning | T2I Flow Models |
| **FMTT** | Flow-Map Guidance | No | No (reward grad) | Flow-map look-ahead reward gradient tilting | T2I / VLM Editing |
| **Flow-TTRL** | Test-Time RL | No (trajectory opt.) | No (RL updates) | Two-stage PRDP + GRPO on implicit flow policy | T2I (SD3.5, FLUX.1) |
| **GuideFlow3D** | Optimization Guidance | No | No | Periodic differentiable loss injection into RF ODE | 3D Appearance Transfer |
| **ResFlow-Tuner** | Restoration TTS | No | No / RM-guided | Reward-model-steered denoising on MM-DiT (FLUX.1-dev) | Image Restoration |
| **FP-FM** | Distribution Adaptation | No | Yes | Closed-form least-squares projection onto velocity basis | Unseen Distributions |
| **Retrieve-then-Steer** | Embodied VLA TTA | No | Yes | Online success memory + confidence-adaptive prior injection | Robotic Manipulation |
| **Verify, Act, Distill** | Embodied VLA TTA | Yes (LoRA) | N/A (distillation) | Distilling verifier-aggregated TTC chunks via FM loss | Robotic Manipulation |

---

## 5. Open Challenges & Future Directions

1. **Deterministic Efficiency vs. Stochastic Exploration:** Converting RF ODEs to SDEs (VP-SDE + RBF) restores particle diversity but sacrifices low-NFE straight-path speed. Hybrid methods like **NR-SMC** and **FMTT** offer a middle ground by preserving flow structure while enabling exploration.
2. **Early-Timestep Reward Misspecification:** Evaluating rewards on noisy intermediate states $X_t$ or naive one-step $\hat{X}_1$ estimates introduces bias—partially addressed by **NARF**, **PRDP**, and **Flow Maps**.
3. **Feature-Space Alignment in Input-Space TTA:** Visually undoing target shifts does not automatically guarantee feature-space alignment for frozen discriminative backbones; unifying target-to-source RF translation with lightweight feature/logit alignment remains an active research area.
4. **Real-Time Latency Constraints:** Multi-particle SMC (**NR-SMC**) and iterative test-time RL (**Flow-TTRL**) multiply inference compute, motivating distillation bridges (**Verify, Act, Distill**), closed-form projections (**FP-FM**), and few-step reformulations (**I2I-RFR**).

---

## 6. References

* **TTA-Flow:** https://arxiv.org/pdf/2606.18876v2
* **MC-GenRef:** https://arxiv.org/pdf/2604.04470v1
* **DriveFlow:** https://arxiv.org/pdf/2511.18713v1
* **FlowPure:** https://arxiv.org/pdf/2505.13280v2
* **FMVP:** https://arxiv.org/pdf/2601.02228v2
* **Quantitative Flow Matching:** https://arxiv.org/pdf/2604.02392v1
* **I2I-RFR:** https://arxiv.org/pdf/2603.20186v2
* **TGFusion:** https://arxiv.org/pdf/2608.00530v1
* **Everything to the Synthetic (SDA):** https://arxiv.org/abs/2406.04295
* **VP-SDE & Rollover Budget Forcing:** https://arxiv.org/pdf/2503.19385v5
* **Noise-Rejuvenated SMC (NR-SMC):** https://arxiv.org/pdf/2610.25479v2
* **DOG-Trim (Rethinking Test Time Scaling for Flow-Matching Generative Models):** https://arxiv.org/pdf/2511.22242v3
* **Flow Map Trajectory Tilting (FMTT):** https://arxiv.org/pdf/2511.22688v2
* **GuideFlow3D:** https://arxiv.org/pdf/2510.16136v1
* **ResFlow-Tuner:** https://arxiv.org/pdf/2603.22027v1
* **Function Projection for Flow Matching (FP-FM):** https://arxiv.org/pdf/2605.06272v2
* **Low-Dimensional Adaptation of Rectified Flow:** https://arxiv.org/pdf/2601.15500v5
* **Retrieve-then-Steer:** https://arxiv.org/pdf/2605.10094v2
* **Verify, Act, Distill:** https://arxiv.org/pdf/2610.14885v1
* **TACO:** https://arxiv.org/pdf/2512.02834v1
* **Action Dynamic Sampling (ADS):** https://arxiv.org/pdf/2610.14588v1
* **Flow-TTRL (ICML 2026):** Jili Chen et al. (ICML 2026 / MLR Press)
* **Flow-TTA (*Pattern Recognition*, 2026):** Liwen Wang et al. (*Pattern Recognition*, 2026)
