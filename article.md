---
title: "Rectified Flow from First Principles to TorchTPU"
date: 2026-12-06
tags:
  - machine-learning
  - generative-ai
  - rectified-flow
  - pytorch
  - torchtpu
  - implementation
summary: "How visual generative AI moved from curved diffusion SDEs to straight-line ODEs, the math behind Rectified Flow and Reflow, and a practical class-conditioned PyTorch implementation for MNIST, SVHN, and CIFAR-10 running on Colab CLI and Cloud TPUs via TorchTPU."
---

Modern image and video generators—from Stable Diffusion 3 to Flux—no longer sample by reversing a noisy stochastic differential equation over fifty steps. They integrate a deterministic ordinary differential equation along paths engineered to be as close to straight lines as possible. That shift is **Rectified Flow** [4], and the payoff is practical: fewer solver steps. Where a curved diffusion trajectory needs 20 to 50 evaluations to avoid discretization drift, a straightened flow produces sharp samples in 4 to 10 steps—or even a single step after Reflow distillation, as in InstaFlow [9].

![One-step text-to-image generation of a ginger tabby cat using InstaFlow-0.9B](images/instaflow_sample.png)

*Figure 1: One-step text-to-image generation from a ginger-cat portrait prompt using InstaFlow-0.9B (Rectified Flow, 1 NFE, 0.09s on an A100). Source: Liu et al. (`gnobitab/InstaFlow`) [9].*

This post derives Rectified Flow and Reflow from first principles, compares them against DDPM, DDIM, and Flow Matching, and walks through a static-shape PyTorch implementation (`rflow/`) for MNIST, SVHN, and CIFAR-10—running locally on Apple Silicon MPS and scaling to Google Cloud TPUs via **TorchTPU** (`torch_tpu`) and the **Google Colab CLI**.

---

## 1. How Visual Generative AI Arrived at Rectified Flow

Over six years, visual generative modeling repeatedly traded one bottleneck for another—first stability for sharpness, then sampling speed for likelihood coverage—before converging on straight-line ODEs.

![Post-GAN visual generative AI timeline from 2020 to 2026](images/timeline_2020_2026.png)

*Figure 2: Six-year research trajectory from GANs and VAEs through diffusion (DDPM, Score SDE, DDIM) to Flow Matching, Rectified Flow, and MeanFlow (2020–2026).*

- **Pre-2020 (GANs & VAEs):** Early deep generative models split along a sharpness–stability divide. **VAEs** optimized a tractable likelihood lower bound, but pixel-space Gaussian decoders blurred fine texture. **GANs** generated crisp images in a single forward pass at the cost of mode collapse and fragile adversarial training, while **Autoregressive** and **Normalizing Flow** models traded slow sequential decoding or invertible architectural constraints for exact likelihoods.
- **2020 (DDPM):** **Denoising Diffusion Probabilistic Models** [1] broke that trade-off by replacing adversarial games with iterative Gaussian denoising, gaining stable training and full mode coverage at the price of hundreds of sequential denoising steps.
- **2021 (Score SDE & DDIM):** Song et al. [2] unified DDPMs and score-based models through stochastic differential equations, showing that every forward noising SDE shares its marginals $p_t(x)$ with a deterministic **Probability Flow ODE (PF-ODE)**. In parallel, **DDIM** [8] set per-step noise to zero ($\eta = 0$) to sample deterministically in ~20–50 steps. Both methods still integrated along curved variance-preserving (VP) or variance-exploding (VE) diffusion schedules, which limits step sizes.
- **2022–2023 (Flow Matching & Rectified Flow):** **Flow Matching** [3] (alongside Stochastic Interpolants) removed the diffusion SDE schedule altogether by regressing a velocity field onto a smooth conditional path between noise $X_0 \sim \pi_0$ and data $X_1 \sim \pi_1$. **Rectified Flow** [4] chose the simplest path—a straight line $X_t = (1 - t) X_0 + t X_1$—and introduced **Reflow** to straighten the learned trajectories for few-step and 1-step generation.
- **2024 (InstaFlow, SD3 & Flux):** **InstaFlow** [9] scaled Reflow distillation to single-step text-to-image synthesis, while **Stable Diffusion 3** [5] and **Flux** paired Rectified Flow with Multimodal Diffusion Transformers (MMDiT) and logit-normal timestep sampling, establishing it as a standard training objective for frontier image models.
- **2025–2026 (Video Flows & MeanFlow):** Flow matching extended into large-scale video synthesis (such as **Wan2.1**), while **MeanFlow** and **Rectified MeanFlow** shifted from predicting instantaneous velocity $v_\theta(X_t, t)$ to interval-average velocity, enabling native one-step generation without multi-stage distillation.

To see why straight paths remove the sampling bottleneck, we need four mathematical objects shared by every continuous-time flow model.

---

## 2. Mathematical Fundamentals of Rectified Flow

### Flow Models: Trajectories, Vector Fields, ODEs, and Flows

A continuous-time flow model transports samples from a simple base distribution $\pi_0$ (standard Gaussian noise $\mathcal{N}(0, I)$) to a target data distribution $\pi_1$ over $\mathbb{R}^d$ using four connected objects:

1. **Trajectory ($X_t$)**: A curve $X : [0, 1] \to \mathbb{R}^d$ traced by a single sample over time $t \in [0, 1]$. It begins at a noise draw $X_0 \sim \pi_0$ ($t = 0$) and arrives at a data sample $X_1 \sim \pi_1$ ($t = 1$).
2. **Vector Field ($v(x, t)$)**: A time-dependent map $v : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ that assigns an instantaneous velocity vector—both direction and speed—to every spatial point $x \in \mathbb{R}^d$ at every time $t$.
3. **Ordinary Differential Equation (ODE)**: The local rule that connects a vector field to a trajectory. A trajectory $X_t$ evolves by following the vector field at every instant:

$$\frac{d X_t}{dt} = v(X_t, t), \qquad X_0 = x_0$$

4. **Flow ($\psi_t$)**: The global **solution map** $\psi : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ that bundles *all* trajectories—one for every possible initial point $x_0 \in \mathbb{R}^d$—into a single time-indexed transformation:

$$\psi_0(x_0) = x_0, \qquad \frac{d}{dt} \psi_t(x_0) = v(\psi_t(x_0), t)$$

Fixing the starting point $x_0$ and varying $t$ traces that point's **trajectory** $t \mapsto \psi_t(x_0) = X_t$. Fixing $t$ and varying $x_0$ gives a spatial diffeomorphism $x_0 \mapsto \psi_t(x_0)$ that pushes the entire base distribution $\pi_0$ forward to the intermediate distribution $p_t = [\psi_t]_* \pi_0$.

To generate a new sample at inference time, we draw $X_0 \sim \pi_0$ and approximate $\psi_1(X_0) = X_0 + \int_0^1 v_\theta(X_t, t)\,dt$ numerically over $N$ discrete steps—for example, with **Euler's method** ($\psi_{t + \Delta t}(X_0) \approx \psi_t(X_0) + \Delta t\, v_\theta(\psi_t(X_0), t)$, $\Delta t = 1/N$) or a second-order **Heun** solver. The straighter the trajectories of the flow $\psi_t$, the smaller the discretization error for a given step budget $N$.

| Exact ODE Trajectory | Euler Approximation |
| :---: | :---: |
| ![Exact ODE trajectory following a time-varying vector field](images/flow.gif) | ![Piecewise-linear Euler approximation drifting from the exact trajectory](images/approx-flow.gif) |

*Figure 3: **Left:** A particle (green) following an exact trajectory $t \mapsto \psi_t(X_0) = X_t$ of the flow driven by a time-varying vector field $v(x, t)$. **Right:** Discrete Euler steps (bright polyline) approximating the same flow—each finite step $\Delta t$ introduces local discretization error that accumulates into drift away from the true curve (dimmed).*

As particles $X_0 \sim \pi_0$ move under the flow $\psi_t$, the induced probability density $p_t = [\psi_t]_* \pi_0$ evolves according to the **continuity equation** (conservation of probability mass):

$$\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big(p_t(x)\, v(x, t)\big) = 0$$

Classical **Continuous Normalizing Flows (CNFs)** trained $v_\theta$ by maximum likelihood, which required integrating the ODE and estimating $\nabla \cdot v_\theta$ at every training step—too expensive for high-dimensional images. **Flow Matching** [3] and **Rectified Flow** [4] bypass ODE simulation during training altogether: fix a simple reference path $X_t$ between $(X_0, X_1)$ in closed form, and regress $v_\theta(X_t, t)$ directly onto its time derivative $\frac{d X_t}{dt}$.

### Linear Interpolation and Velocity Field

Throughout this section, I follow the $t \in [0, 1]$ convention from Liu et al. [4] and SD3 [5], where $t = 0$ is noise $\pi_0$ and $t = 1$ is data $\pi_1$. *(Some Flow Matching papers reverse this to $t=0$ data and $t=1$ noise; the math is identical up to a sign flip.)*

Given an independent pair $(X_0, X_1) \sim \pi_0 \times \pi_1$, the linear interpolation at time $t \in [0, 1]$ is:

$$X_t = (1 - t) X_0 + t X_1$$

Differentiating with respect to $t$ gives a constant velocity along the segment:

$$\frac{d X_t}{dt} = X_1 - X_0$$

If we knew which $X_1$ corresponded to $X_0$, we could walk from noise to data in one step. In practice, at an intermediate point $X_t = x$, multiple $(X_0, X_1)$ pairs pass near $x$, so $X_1 - X_0$ is not a deterministic function of $(x, t)$. Instead, we train a neural network $v_\theta(X_t, t)$ to predict the expected velocity by minimizing the $L_2$ regression loss:

$$\mathcal{L}_{\text{RF}}(\theta) = \mathbb{E}_{t,\, X_0 \sim \pi_0,\, X_1 \sim \pi_1} \left[ \left\| (X_1 - X_0) - v_\theta(X_t, t) \right\|_2^2 \right]$$

### Why Does This Recover the Data Distribution?

To distinguish the linear training segment from the learned ODE trajectory, write $X_t$ for the straight-line interpolation and $Z_t = \psi_t(Z_0)$ for the trajectory generated by integrating the learned velocity field. The minimizer of the $L_2$ objective at every $(x, t)$ is the conditional expectation:

$$v^*(x, t) = \mathbb{E}\left[ X_1 - X_0 \mid X_t = x \right]$$

Liu et al. [4] prove that the ODE

$$\frac{d Z_t}{dt} = v^*(Z_t, t), \qquad Z_0 \sim \pi_0$$

produces marginals $Z_t$ whose probability density $p_t(x)$ matches the marginal density of the linear interpolation $X_t$ for all $t \in [0, 1]$ (via the continuity equation $\partial_t p_t + \nabla \cdot (p_t v^*) = 0$). In particular, $Z_1 \sim \pi_1$.

Crucially, because $v^*$ is a deterministic vector field, **ODE trajectories cannot cross** (by Picard–Lindelöf uniqueness under mild regularity). Wherever two linear segments $(X_0^{(a)}, X_1^{(a)})$ and $(X_0^{(b)}, X_1^{(b)})$ would have intersected, the conditional expectation averages their velocities and **rewires** the paths so they bend around each other instead of crossing. That rewiring strictly reduces convex transport costs $\mathbb{E}[c(Z_1 - Z_0)] \le \mathbb{E}[c(X_1 - X_0)]$, which is why 1-Rectified Flow paths are already much straighter than DDPM paths.

### Reflow ($2$-Rectified Flow)

Averaging at intersections still leaves residual curvature in $1$-Rectified Flow: a $1$-step Euler jump $Z_0 + v_\theta(Z_0, 0)$ will overshoot or undershoot. **Reflow** fixes this by turning the trained 1-RF model into a coupling generator:

1. Sample $Z_0 \sim \pi_0$ and integrate the 1-RF ODE with a fine solver (e.g., 50-step Heun) to obtain $\hat{Z}_1$.
2. Store the coupled pairs $(Z_0, \hat{Z}_1)$—these pairs already lie on non-crossing ODE trajectories.
3. Re-train (or fine-tune) $v_\theta$ on the same linear interpolation loss using these **coupled** pairs $(Z_0, \hat{Z}_1)$ instead of independent $(X_0, X_1)$.

Because the coupled pairs rarely cross, the conditional expectation $\mathbb{E}[\hat{Z}_1 - Z_0 \mid X_t = x]$ collapses toward a single deterministic direction along each line segment. Repeating this ($k$-Rectified Flow) pushes trajectories arbitrarily close to straight lines, making 1-step and 4-step Euler sampling viable.

### Logit-Normal Timestep Sampling

Before turning these equations into training and sampling loops, one practical detail determines where the network spends its capacity. Sampling $t \sim \mathcal{U}(0, 1)$ weights all noise levels equally: near $t \approx 0$ (pure noise), the target $X_1 - X_0$ points toward the dataset mean; near $t \approx 1$ (nearly clean data), the velocity is mostly local detail. The hardest routing decisions happen in the middle ($t \approx 0.5$), where paths from different modes cross. Following SD3 [5], we concentrate training compute near $t = 0.5$ by sampling:

$$u \sim \mathcal{N}(0, 1), \qquad t = \sigma(u) = \frac{1}{1 + e^{-u}}$$

---

## 3. Rectified Flow Algorithms vs. Diffusion and Flow Matching

With the velocity objective, Reflow coupling, and timestep distribution in place, we can write down the complete **training**, **sampling**, and **Reflow** loops—and see how little machinery Rectified Flow needs compared to DDPM, DDIM, and general Flow Matching.

### Algorithm 1: 1-Rectified Flow Training

Training a 1-Rectified Flow model requires no SDE noise schedule and no ODE simulation:

> **Algorithm 1 — 1-Rectified Flow Training**
>
> **Input:** Dataset $\mathcal{D} \sim \pi_1$, velocity network $v_\theta$, timestep distribution $p(t)$
>
> 1. **repeat**
>    1. Sample data $x_1 \sim \mathcal{D}$ and noise $x_0 \sim \mathcal{N}(0, I)$.
>    2. Sample timestep $t \sim p(t)$ (uniform or logit-normal).
>    3. Set $x_t \leftarrow (1-t)x_0 + tx_1$ and $v_{\mathrm{target}} \leftarrow x_1 - x_0$.
>    4. Compute $\mathcal{L} \leftarrow \lVert v_\theta(x_t,t) - v_{\mathrm{target}} \rVert_2^2$.
>    5. Update $\theta$ with a gradient step on $\mathcal{L}$.
> 2. **until** convergence.

### Algorithm 2: ODE Sampling (Euler and Heun)

At inference time, we draw noise $Z_0 \sim \mathcal{N}(0, I)$ and integrate $\frac{dZ_t}{dt} = v_\theta(Z_t, t)$ from $t = 0$ to $t = 1$ over $N$ steps ($\Delta t = 1/N$):

> **Algorithm 2 — Rectified Flow ODE Sampling**
>
> **Input:** Trained velocity network $v_\theta$, step count $N$, solver $s \in \{\mathrm{Euler},\mathrm{Heun}\}$
>
> 1. Sample $z_0 \sim \mathcal{N}(0,I)$ and set $\Delta t \leftarrow 1/N$.
> 2. **for** $k = 0,1,\ldots,N-1$ **do**
>    1. Set $t \leftarrow k\Delta t$ and $v_1 \leftarrow v_\theta(z_k,t)$.
>    2. **if** $s = \mathrm{Euler}$ or $k = N-1$ **then** set $z_{k+1} \leftarrow z_k + \Delta t\,v_1$.
>    3. **else** (Heun predictor-corrector):
>       1. Set $\tilde{z}_{k+1} \leftarrow z_k + \Delta t\,v_1$.
>       2. Set $v_2 \leftarrow v_\theta(\tilde{z}_{k+1},t+\Delta t)$.
>       3. Set $z_{k+1} \leftarrow z_k + \frac{\Delta t}{2}(v_1+v_2)$.
> 3. **return** $z_N$.

In practice, the number of Euler steps $N$ required for sharp samples depends directly on trajectory curvature: while 1-Rectified Flow already produces coherent results with small $N$ (e.g., $N \ge 2$), straightening trajectories via 2-Rectified Flow (Reflow) enables sharp generation and image transfer even at $N = 1$.

![Trajectories of 1-Rectified Flow and 2-Rectified Flow across Euler step counts N = 1, 2, 5, 10, 1000 and Distilled N = 1](images/rectified_flow_sampling_trajectories.jpg)

*Figure 4: Comparison of Euler sampling ($\Delta t = 1/N$) for **1-Rectified Flow** vs. straightened **2-Rectified Flow** across $N \in \{1, 2, 5, 10, 1000\}$ steps and **Distilled ($N = 1$)**, for image generation ($\pi_0$: Gaussian noise $\to \pi_1$: cat faces, top two rows) and image-to-image transfer ($\pi_0$: human faces $\to \pi_1$: cat faces, bottom two rows). Source: Liu et al. (ICLR 2023) [4].*

### Algorithm 3: Reflow ($2$-Rectified Flow)

To straighten the residual curvature around path intersections in 1-RF, **Reflow** turns the trained 1-RF model into a coupling generator and re-runs Algorithm 1 on the resulting $(Z_0, \hat{Z}_1)$ pairs:

> **Algorithm 3 — Reflow ($2$-Rectified Flow)**
>
> **Input:** Trained 1-RF network $v_{\theta^{(1)}}$, pair count $M$, teacher step count $N_{\mathrm{teacher}}$
>
> 1. Initialize the coupled-pair set $\mathcal{P} \leftarrow \varnothing$.
> 2. **for** $m = 1,2,\ldots,M$ **do**
>    1. Sample $z_0 \sim \mathcal{N}(0,I)$.
>    2. Compute $\hat{z}_1 \leftarrow \operatorname{SampleODE}(v_{\theta^{(1)}}, z_0, N_{\mathrm{teacher}}, \mathrm{Heun})$.
>    3. Add $(z_0,\hat{z}_1)$ to $\mathcal{P}$.
> 3. Initialize $v_{\theta^{(2)}}$ from $v_{\theta^{(1)}}$.
> 4. Train $v_{\theta^{(2)}}$ with Algorithm 1 using coupled pairs $(x_0,x_1) \sim \mathcal{P}$.
> 5. **return** $v_{\theta^{(2)}}$.

### How This Differs from DDPM, DDIM, and Flow Matching

| Method | Forward / Interpolation Path | Network Target | Sampling Update Rule | Curvature & Typical NFE |
| :--- | :--- | :--- | :--- | :--- |
| **DDPM** [1] | VP schedule $\sqrt{\bar{\alpha}_t} X_1 + \sqrt{1-\bar{\alpha}_t}\epsilon$ | Noise $\epsilon_\theta(X_t, t)$ | Stochastic reverse step + fresh noise $\sigma_t z$ | High curvature + noise; 50–1,000 steps |
| **DDIM** [8] | Same VP marginals as DDPM | Noise $\epsilon_\theta(X_t, t)$ | Deterministic ($\eta = 0$) non-Markovian step | Curved VP path; ~20–50 steps |
| **Flow Matching** [3] | General path $p_t(x \mid x_1)$ (e.g., Gaussian OT) | Velocity $v_\theta(X_t, t)$ | Deterministic ODE integration | Mild curvature at crossings; ~10–30 steps |
| **Rectified Flow** [4] | Strict linear path $(1 - t) X_0 + t X_1$ | Velocity $v_\theta(X_t, t)$ | Deterministic Euler/Heun ODE + **Reflow** | Straightened toward lines; 10–25 (1-RF), 1–4 (2-RF) |

Three algorithmic differences explain why Rectified Flow is simpler to implement and faster to sample:

1. **No schedule coefficients during training or sampling**: DDPM and DDIM require precomputing $\beta_t$, $\alpha_t$, $\bar{\alpha}_t$, and posterior variances $\sigma_t^2$, and predicting noise $\epsilon_\theta$ scaled by time-dependent factors. Rectified Flow interpolates linearly with $(1 - t)X_0 + t X_1$ and updates with $Z_{t+\Delta t} = Z_t + \Delta t \cdot v_\theta(Z_t, t)$.
2. **Deterministic ODE vs. stochastic reverse chain**: DDPM injects Gaussian noise $\sigma_t z$ at every reverse step, which forces small step sizes. DDIM [8] removes that noise ($\eta = 0$) to become deterministic, but still steps along DDPM's curved $\sqrt{\bar{\alpha}_t}$ trajectory—whereas Flow Matching [3] and Rectified Flow [4] parameterize the velocity field directly along straighter conditional paths.
3. **Iterative straightening via Reflow**: General Flow Matching stops after a single training stage (Algorithm 1). Rectified Flow adds Reflow (Algorithm 3), trading one offline pair-generation pass for trajectories straight enough to sample in 1 to 4 Euler steps.

---

## 4. Practical PyTorch + TorchTPU Implementation (MNIST, SVHN & CIFAR-10)

Turning Algorithms 1–3 into a working codebase for **MNIST**, **SVHN**, and **CIFAR-10** requires two practical additions. First, we resize and expand MNIST to $32 \times 32$ RGB so one model handles all three datasets unchanged, and add class conditioning so we can request specific digits or objects. Second, we enforce two engineering constraints for TPU execution:

- **One codebase across devices**: `rflow/device.py` resolves `cpu`, `mps`, `cuda`, or `tpu` (`torch_tpu`), using standard PyTorch ops without `torch_xla` boilerplate (`xm.mark_step()`).
- **Static shapes and `bfloat16` readiness**: `train.py` uses `drop_last=True` on every `DataLoader` so batch dimensions never change, preventing XLA/StableHLO graph recompilation under `torch.compile(model, backend="tpu")`.

### Adding Class Conditioning and CFG

To control *what* gets generated (a specific digit `0–9` in MNIST or SVHN, or an object class in CIFAR-10), we condition the velocity field $v_\theta(X_t, t, y)$ using two additions:

1. **Condition dropout during training**: With probability $p_{\text{uncond}}$ (e.g. `0.1`), replace the class label $y$ with a learned null token $\varnothing$, so one network learns both $v_\theta(X_t, t, y)$ and $v_\theta(X_t, t, \varnothing)$.
2. **Classifier-Free Guidance (CFG)** [6] at sampling time: At each ODE step with guidance scale $w \ge 1$, extrapolate the velocity away from the unconditional baseline:

$$\tilde{v}_\theta(X_t, t, y) = v_\theta(X_t, t, \varnothing) + w \cdot \left( v_\theta(X_t, t, y) - v_\theta(X_t, t, \varnothing) \right)$$

For Reflow, we generate coupled triples $(Z_0, \hat{Z}_1, y)$ from the guided 1-RF teacher and pass $y$ into the 2-RF training loop.

### Conditional U-Net (`rflow/model.py`)

`TimeUNet` (~`9.06M` parameters at `base_channels=64`) is a self-contained, 3-stage residual U-Net built for $32\times 32 \times 3$ images. Keeping every tensor shape static across batches avoids external `diffusers` dependencies and prevents XLA/TorchTPU graph recompilation.

> **Why a U-Net + ResNet instead of a Transformer (DiT)?** Although frontier systems like SD3 and Flux use Diffusion Transformers (MMDiT), `tiny-rflow` operates directly in $32\times 32$ pixel space on small datasets (`50k–73k` images). At this scale, convolutional `ResBlock`s and U-Net skip connections (`32×32 → 16×16 → 8×8`) provide strong spatial inductive bias—local edge/texture sharing, translation equivariance, and direct preservation of high-frequency detail—so a `9.06M`-parameter model converges in 20–50 epochs even on a laptop (MPS). Placing `SelfAttention2d` only at the $8\times 8$ bottleneck (`64` tokens) still captures global context without paying quadratic attention cost over `1,024` pixel tokens or needing patchify/unpatchify layers, 2D positional encodings, or large-scale pretraining. Transformers become the better fit when scaling to high-resolution VAE latents (`256×256+`), text cross-attention, and larger compute budgets.

![TimeUNet U-shaped architecture diagram](images/time_unet.png)

*Figure 5: `TimeUNet` architecture (`9.06M` parameters at `base_channels=64`), showing the U-shaped encoder–bottleneck–decoder spatial hierarchy (`32×32 → 16×16 → 8×8`), horizontal skip connections, and `(t, y)` Feature-wise Linear Modulation (FiLM) conditioning.*

Four design details make this architecture compact and stable under both `fp32` and `bfloat16`:

1. **Combined Time + Class Conditioning**: Unlike the image $x_t$, the scalar timestep $t \in [0, 1]$ and class label $y$ have no spatial dimensions, so they are embedded **once** outside the convolutional pipeline into a shared global vector `cond_emb` (`[B, 256]`) and broadcast to every `ResBlock`. Continuous timesteps are scaled by `1000.0`, passed through `sinusoidal_embedding`, and projected by a 2-layer SiLU MLP (`time_mlp`); class labels are looked up in `nn.Embedding(num_classes + 1, time_dim)`—where index `10` is the learned null token $\varnothing$—and added directly to `t_emb`.
2. **Feature-wise Linear Modulation (FiLM) in `ResBlock`**: Rather than concatenating `cond_emb` as extra image channels, each residual block uses **FiLM** [10]—a lightweight channel-wise affine transformation $\gamma \odot \hat{h} + \beta$ conditioned on external context. Specifically, `time_proj(silu(cond_emb))` outputs per-channel `(scale, shift)` vectors that modulate the GroupNorm-normalized feature maps via `norm2(h) * (1 + scale) + shift` (using `1 + scale` so initialization stays near the identity), giving both timestep and class label direct control over feature activations at every scale.
3. **Self-Attention Only at $8\times 8$**: `SelfAttention2d` (4-head `MultiheadAttention` over spatial tokens) runs at the $8\times 8$ stage (`enc3` and `mid`), where $64$ tokens capture global digit or object structure cheaply without paying the quadratic cost of $32\times 32$ (`1,024`-token) attention.
4. **Zero-Initialized Output Convolution**: `out_conv` is initialized to zeros (`nn.init.zeros_`), so $v_\theta(x_t, t, y) \approx 0$ at step 0—preventing large random velocity spikes early in training.

```python
self.label_emb = nn.Embedding(num_classes + 1, time_dim)

def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    if y is None:
        y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
    t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim).to(dtype=x.dtype))
    cond_emb = t_emb + self.label_emb(y).to(dtype=x.dtype)
    ...
```

### Flow Loss & Batched CFG Sampler (`rflow/flow.py`)

During training, `rectified_flow_loss` randomly replaces `y` with `null_class` at rate `cond_drop_prob`:

```python
def rectified_flow_loss(model, x1, y=None, x0=None, t_sampling="logit_normal", cond_drop_prob=0.1, null_class=10):
    if x0 is None:
        x0 = torch.randn_like(x1)
    if y is not None and cond_drop_prob > 0.0:
        drop_mask = torch.rand(x1.shape[0], device=x1.device) < cond_drop_prob
        y = torch.where(drop_mask, torch.full_like(y, null_class), y)

    t = sample_timesteps(x1.shape[0], device=x1.device, mode=t_sampling)
    t_view = t.view(-1, 1, 1, 1).to(dtype=x1.dtype)

    xt = (1.0 - t_view) * x0 + t_view * x1
    target_v = x1 - x0
    return F.mse_loss(model(xt, t, y), target_v)
```

At inference, `_predict_velocity` evaluates both the conditional and unconditional branches in a single `2B` forward pass so shapes stay static for `torch.compile`:

```python
def _predict_velocity(model, x, t, y, cfg_scale, null_class):
    if y is None or cfg_scale == 1.0:
        return model(x, t, y)
    null_y = torch.full_like(y, null_class)
    v_cond, v_uncond = model(
        torch.cat([x, x], dim=0),
        torch.cat([t, t], dim=0),
        torch.cat([y, null_y], dim=0),
    ).chunk(2, dim=0)
    return v_uncond + cfg_scale * (v_cond - v_uncond)
```

### Native TPU Backend (`rflow/device.py`)

Importing `torch_tpu` registers `"tpu"` with the PyTorch dispatcher (`PrivateUse1`), so `torch.device("tpu")` behaves like `"cuda"` or `"mps"`:

```python
def get_device(requested: str = "auto") -> torch.device:
    req = requested.lower()
    if req == "tpu":
        importlib.import_module("torch_tpu")
        return torch.device("tpu")
    ...

def maybe_compile(model: torch.nn.Module, device: torch.device, enabled: bool) -> torch.nn.Module:
    if not enabled:
        return model
    if device.type == "tpu":
        return torch.compile(model, backend="tpu")
    return torch.compile(model)
```

---

## 5. Running on Local, Colab CLI, and Cloud TPU VM

### Local Prototyping (CPU / Apple Silicon MPS)

```bash
pip install -r requirements.txt

# Train 1-Rectified Flow on MNIST (20 ep) or SVHN (30 ep) locally
python3 train.py --dataset mnist --device auto --dtype fp32 --epochs 20 --cond-drop-prob 0.1 --cfg-scale 2.0
python3 train.py --dataset svhn --device auto --dtype fp32 --epochs 30 --cond-drop-prob 0.1 --cfg-scale 2.0

# Compare NFE step counts (1, 4, 10, 25, 50) across all 10 classes
python3 sample.py --checkpoint outputs/mnist_mps/mnist/ckpt_1rf.pt --steps 1 4 10 25 50 --method euler --cfg-scale 2.0
```

### Option A: Google Colab CLI (`google-colab-cli`)

The official Google Colab CLI lets you provision a TPU runtime (`v5e1` or `v6e1`) and execute scripts directly from your local terminal without opening a browser:

```bash
# 1. Install google-colab-cli
uv tool install google-colab-cli

# 2. Provision a persistent TPU v5e1 session
colab new --tpu v5e1

# 3. Install torch_tpu and dependencies on the remote runtime
echo 'pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu && pip install torchvision pillow matplotlib tqdm' | colab exec

# 4. Run SVHN 1-Rectified Flow training with bfloat16 + torch.compile
colab exec -f ./train.py -- --dataset svhn --device tpu --dtype bf16 --compile --epochs 50 --batch-size 128 --cond-drop-prob 0.1 --cfg-scale 2.0
```

For one-shot ephemeral jobs (provision $\rightarrow$ execute $\rightarrow$ tear down), use `colab run`:

```bash
colab run --tpu v5e1 -f ./train.py -- --dataset cifar10 --device tpu --dtype bf16 --compile --epochs 50 --cond-drop-prob 0.1
```

### Option B: Google Cloud TPU VM

On a dedicated Cloud TPU VM (`v5litepod-1` / `v6e-1`), SSH in and run the same script:

```bash
# On the TPU VM
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Stage 1: Train 1-Rectified Flow on SVHN and CIFAR-10
python3 train.py --dataset svhn --device tpu --dtype bf16 --compile --epochs 50 --batch-size 128 --cond-drop-prob 0.1
python3 train.py --dataset cifar10 --device tpu --dtype bf16 --compile --epochs 50 --batch-size 128 --cond-drop-prob 0.1

# Stage 2: Reflow (2-Rectified Flow) from the guided 1-RF checkpoint
python3 train.py --dataset cifar10 --device tpu --dtype bf16 --compile \
  --reflow-from outputs/cifar10/ckpt_1rf.pt --reflow-pairs 50000 --reflow-steps 50 --cfg-scale 2.0 --epochs 30

# Stage 3: Generate NFE comparison grids (classes 0..9 across rows of 1, 4, 10, 25, 50 steps)
python3 sample.py --checkpoint outputs/cifar10/ckpt_1rf.pt --device tpu --dtype bf16 --cfg-scale 2.0 --out outputs/cifar10/nfe_1rf.png
python3 sample.py --checkpoint outputs/cifar10/ckpt_2rf.pt --device tpu --dtype bf16 --cfg-scale 2.0 --out outputs/cifar10/nfe_2rf.png
```

With the training and sampling commands in place, the next section measures how this codebase actually performs—from local MPS baselines to compiled TPU runs and 2-RF Reflow on CIFAR-10.

---

## 6. Benchmarks & Sample Quality

To verify the pipeline end-to-end before running Cloud TPU sweeps, I started with two local Apple Silicon MPS baselines—**MNIST** (clean, centered handwritten digits) and **SVHN** (cluttered RGB street-view house numbers)—using the same `TimeUNet` (`base_channels=64`, `9.06M` parameters, `batch_size=128`, `fp32`, `lr=2e-4`, `t_sampling=logit_normal`, `cond_drop_prob=0.1`, `cfg_scale=2.0`): `20` epochs (`9,360` steps) for MNIST and `30` epochs (`17,160` steps) for SVHN. I then scaled the same architecture to Cloud TPU (`torch_tpu` + `torch.compile`) and extended it to **CIFAR-10** (`base_channels=128`, `36.21M` parameters) with 2-RF Reflow.

| Dataset | Stage | Hardware | Precision | Batch Size | Time / Epoch | Total Time | Best Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MNIST | 1-RF (20 ep) | Apple Silicon (MPS) | `fp32` | 128 | 167.21s (avg `359.0` img/s) | 55.74 min (`3,344.26s`) | `0.04929` (ep 18) |
| SVHN | 1-RF (30 ep) | Apple Silicon (MPS) | `fp32` | 128 | 220.32s (avg `333.3` img/s) | 110.16 min (`6,609.48s`) | `0.05527` (ep 30) |
| MNIST | 1-RF (20 ep) | Cloud TPU (`torch_tpu`) | `fp32` + `compile` | 128 | 5.85s steady (`10,260.5` img/s) | 2.94 min (`176.18s`) | `0.04935` (ep 20) |
| SVHN | 1-RF (30 ep) | Cloud TPU (`torch_tpu`) | `fp32` + `compile` | 128 | 8.41s steady (`8,832.0` img/s) | 5.17 min (`310.32s`) | `0.05543` (ep 30) |
| CIFAR-10 | 1-RF (100 ep, `36.21M`) | Cloud TPU (`torch_tpu`) | `fp32` + `compile` | 128 | 8.15s steady (`6,121.9` img/s) | 14.62 min (`877.41s`) | `0.13721` (ep 99) |
| CIFAR-10 | 2-RF Reflow (50 ep) | Cloud TPU (`torch_tpu`) | `fp32` + `compile` | 128 | 8.03s steady (`6,221.1` img/s) | 7.69 min (`461.13s`) | `0.00162` (ep 46) |

![MPS vs. Cloud TPU training time and steady-state throughput for MNIST and SVHN](images/mps_vs_tpu_benchmark.png)

*Figure 6: Apple Silicon (MPS) vs. Cloud TPU (`torch_tpu` + `torch.compile`) wall-clock training time (left) and steady-state throughput (right) on MNIST (`20` epochs) and SVHN (`30` epochs).*

### MNIST & SVHN: Local MPS vs. Cloud TPU and Trajectory Curvature

Comparing **MNIST** (centered handwritten digits on dark backgrounds) against **SVHN** (cluttered RGB street-view house numbers with varying lighting and flanking digits) isolates how data complexity affects both hardware scaling and 1-Rectified Flow trajectory curvature.

On Apple Silicon MPS (`batch_size=128`, `fp32`), MNIST finishes `20` epochs in **55.74 minutes** (`3,344.26s`, averaging `167.21s/epoch` at `332.1`–`416.1` samples/sec), with velocity MSE dropping from `0.27078` (epoch 1) to `0.06960` (epoch 2) and `0.04929` (best at epoch 18; `0.04939` at epoch 20). SVHN finishes `30` epochs in **110.16 minutes** (`6,609.48s`, averaging `220.32s/epoch` at `310.3`–`391.8` samples/sec), dropping from `0.17873` (epoch 1) to `0.07217` (epoch 2) and `0.05527` at epoch 30.

Moving the exact same `fp32` setup to Cloud TPU (`configs/mnist_tpu.yaml`, `configs/svhn_tpu.yaml`) with `torch.compile(backend="tpu")` cuts wall-clock time by **19.0×** on MNIST (**2.94 minutes**, `176.18s` total: `65.00s` in epoch 1 including XLA compilation, then `5.85s/epoch` at `10,260.5` samples/sec avg) and **21.3×** on SVHN (**5.17 minutes**, `310.32s` total: `66.36s` in epoch 1, then `8.41s/epoch` at `8,832.0` samples/sec avg), both with a `99.9%` compilation cache hit rate and matching final losses (`0.04935` on MNIST, `0.05543` on SVHN).

| MNIST (20 epochs) | SVHN (30 epochs) |
| :---: | :---: |
| ![MNIST 1-Rectified Flow training loss](images/mnist_mps_loss.png) | ![SVHN 1-Rectified Flow training loss](images/svhn_mps_loss.png) |

*Figure 7: Side-by-side 1-Rectified Flow training loss for **MNIST** (left, 20 epochs) and **SVHN** (right, 30 epochs), both at `batch_size=128`, `fp32`.*

Under 20-step Euler sampling (`cfg_scale=2.0`), both models progress from pure noise to crisp digits across all ten classes—MNIST converging cleanly by epoch 10, while SVHN continues sharpening street-view backgrounds and lighting through epoch 30:

| MNIST (Epochs 1–20) | SVHN (Epochs 1–30) |
| :---: | :---: |
| ![MNIST class-conditioned samples across epochs 1 to 20](images/mnist_mps_epochs.gif) | ![SVHN class-conditioned samples across epochs 1 to 30](images/svhn_mps_epochs.gif) |

*Figure 8: Animated per-epoch progression of class-conditioned 1-Rectified Flow samples (`20` Euler steps, `cfg_scale=2.0`) for **MNIST** (left, epochs `1–20`) and **SVHN** (right, epochs `1–30`). Columns correspond to digits `0` through `9`.*

Sweeping the Euler step budget (`1, 4, 10, 25, 50` steps) side by side highlights the practical trade-off of 1-Rectified Flow. On MNIST's simple centered strokes, every digit `0–9` is already legible at **1 Euler step** and virtually converged by **4 steps**. On SVHN, cluttered RGB backgrounds introduce residual trajectory curvature: **1-step** outputs are grainy, **4 steps** yield clean digit contrast, and **10–50 steps** refine background texture:

| MNIST NFE Sweep (1–50 steps) | SVHN NFE Sweep (1–50 steps) |
| :---: | :---: |
| ![MNIST NFE comparison across 1, 4, 10, 25, and 50 Euler steps](images/mnist_mps_nfe.gif) | ![SVHN NFE comparison across 1, 4, 10, 25, and 50 Euler steps](images/svhn_mps_nfe.gif) |

*Figure 9: Animated NFE comparison across `1, 4, 10, 25, 50` Euler steps (`cfg_scale=2.0`) for **MNIST** (left) and **SVHN** (right).*

Running the same NFE sweeps on Cloud TPU (`0.002s` to `0.034s` on MNIST; `0.002s` to `0.029s` on SVHN, `fp32`, `compile=true`) reproduces the exact same 1-step vs. multi-step behavior:

| MNIST on Cloud TPU | SVHN on Cloud TPU |
| :---: | :---: |
| ![MNIST 1-Rectified Flow TPU NFE comparison](images/mnist_tpu_nfe.png) | ![SVHN 1-Rectified Flow TPU NFE comparison](images/svhn_tpu_nfe.png) |

*Figure 10: Cloud TPU NFE comparison grids across `1, 4, 10, 25, 50` Euler steps (`cfg_scale=2.0`, `fp32`, `compile=true`) for **MNIST** (left, `0.002s–0.034s`) and **SVHN** (right, `0.002s–0.029s`).*

### CIFAR-10 on TPU: Precision Strategy, Convergence, and 2-RF Reflow

Scaling from MNIST and SVHN to **CIFAR-10** (`50,000` natural RGB images across 10 diverse object classes) on Cloud TPU (`torch_tpu` + `torch.compile`) exposed an important numerical subtlety in `bfloat16` training:

- **Why pure `bfloat16` weights stalled EMA convergence:** Casting both `model` and `ema_model` to `bfloat16` (`7` mantissa bits, $\epsilon \approx 2^{-7} \approx 0.0078$) caused `update_ema` (`0.999 * ema + 0.001 * model`) and `AdamW` steps (`lr=2e-4`) to underflow. Even as the training loss dropped to `0.14824`, `ema_state_dict` remained stuck near random initialization and generated static noise (`std=0.866`).
- **Why naive `FP32 + autocast` hit a compiler mismatch:** Keeping `model` in `float32` while enabling `torch.autocast("tpu", torch.bfloat16)` under `torch.compile(backend="tpu")` triggered a `GroupNorm`/`Conv2d` dtype mismatch during FX-to-MLIR lowering (`expected input and weight to have the same dtype, got float32 and bfloat16`).
- **Strategy applied:**
  1. **Generic FP32 EMA (`train.py`):** Keep `ema_model` in `float32` (`deepcopy(model).float().eval()`) and cast source parameters inside `update_ema`, eliminating EMA underflow without breaking `bf16` configs for SVHN or MNIST.
  2. **FP32 compute + capacity for CIFAR-10 (`configs/cifar10_tpu.yaml`):** Use `dtype: fp32` with `compile: true`, widen `TimeUNet` to `base_channels: 128` (`36.21M` parameters), and train for `100` epochs (`39,000` steps).
  3. **Compiled Reflow & framework sync (`rflow/device.py`, `train.py`):** Use `torch.accelerator.synchronize()` for TPU timing and pass `maybe_compile(model, device, args.compile)` into `generate_reflow_pairs` so `50,000`-pair generation (`50` Heun steps) runs XLA-compiled.

With this setup, **1-RF CIFAR-10 training** completed 100 epochs in **14.62 minutes** (`877.41s` total; `70.08s` in epoch 1 including XLA compilation, then `8.15s/epoch` steady state at `6,045–6,324` samples/sec with a `99.9%` compilation cache hit rate), reaching a best loss of `0.13721` at epoch 99 (`0.13757` at epoch 100).

![CIFAR-10 1-Rectified Flow training loss over 100 epochs](images/cifar10_tpu_loss.png)

*Figure 11: CIFAR-10 1-Rectified Flow training loss across 100 epochs (`base_channels=128`, `batch_size=128`, `fp32`, `compile=true`).*

![CIFAR-10 1-Rectified Flow class-conditioned samples across epochs 1 to 100](images/cifar10_tpu_epochs.gif)

*Figure 12: Animated progression of CIFAR-10 1-Rectified Flow class-conditioned samples across epochs `1` to `100` (`20` Euler steps, `cfg_scale=2.0`). Columns correspond to classes `0–9` (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).*

Running **2-RF Reflow** for 50 epochs on `50,000` coupled $(X_0, \hat{X}_1, y)$ pairs (`50` Heun steps from the epoch-100 1-RF EMA checkpoint) converged to a velocity MSE loss of `0.00162` in **7.69 minutes** (`461.13s` training time; `8.03s/epoch` steady state at `6,221.1` samples/sec). Comparing synchronized Euler NFE sweeps (`1, 4, 10, 25, 50` steps, `cfg_scale=2.0`, `0.002s` to `0.028s` on TPU) directly shows the trajectory straightening from Reflow: 1-RF outputs are blurry at `N = 1`, whereas 2-RF Reflow yields recognizable objects in **1 Euler step** and near-converged quality by **4 steps**:

| CIFAR-10 1-RF (1–50 steps) | CIFAR-10 2-RF Reflow (1–50 steps) |
| :---: | :---: |
| ![CIFAR-10 1-RF NFE animation across 1, 4, 10, 25, and 50 Euler steps](images/cifar10_tpu_1rf_nfe.gif) | ![CIFAR-10 2-RF Reflow NFE animation across 1, 4, 10, 25, and 50 Euler steps](images/cifar10_tpu_2rf_nfe.gif) |

*Figure 13: Synchronized NFE comparison across `1, 4, 10, 25, 50` Euler steps on Cloud TPU (`0.002s` to `0.028s`, `cfg_scale=2.0`): **1-RF** (left) vs. straightened **2-RF Reflow** (right).*

---

## References

1. Jonathan Ho, Ajay Jain, and Pieter Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS, 2020.
2. Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR, 2021.
3. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. *Flow Matching for Generative Modeling*. ICLR, 2023.
4. Xingchao Liu, Chengyue Gong, and Qiang Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR, 2023.
5. Patrick Esser, Sumith Kulal, Andreas Blattmann, et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Stable Diffusion 3). ICML, 2024.
6. Jonathan Ho and Tim Salimans. *Classifier-Free Diffusion Guidance*. NeurIPS Workshop, 2021.
7. Google & PyTorch Team. *TorchTPU: Native PyTorch Backend for Google Cloud TPUs* (`torch_tpu`). 2026.
8. Jiaming Song, Chenlin Meng, and Stefano Ermon. *Denoising Diffusion Implicit Models*. ICLR, 2021.
9. Xingchao Liu, Xiwen Zhang, Jianzhu Ma, Jian Peng, and Qiang Liu. *InstaFlow: One Step is Enough for High-Resolution Diffusion-Based Text-to-Image Generation*. ICLR, 2024.
10. Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, and Aaron Courville. *FiLM: Visual Reasoning with a General Conditioning Layer*. AAAI, 2018.
