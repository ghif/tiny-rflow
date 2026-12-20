"""Feature-aligned, manifold-gated Rectified Flow TTA and classical TTA baselines."""

from copy import deepcopy
from typing import Iterable, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rflow.device import autocast_context


def _gaussian_kernel_2d(kernel_size: int = 7, sigma: float = 1.5, device=None, dtype=None) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, kernel_size, kernel_size).to(dtype=dtype)


def high_freq_l2(
    x_hat: torch.Tensor,
    x_ref: torch.Tensor,
    kernel_size: int = 7,
    sigma: float = 1.5,
) -> torch.Tensor:
    """High-pass residual L2 loss ||H_high(x_hat) - H_high(x_ref)||_2^2."""
    k = _gaussian_kernel_2d(kernel_size, sigma, device=x_hat.device, dtype=torch.float32)
    pad = kernel_size // 2
    xh = x_hat.float()
    xr = x_ref.float()
    c = xh.shape[1]
    k_c = k.expand(c, 1, kernel_size, kernel_size)
    hp_hat = xh - F.conv2d(xh, k_c, padding=pad, groups=c)
    hp_ref = xr - F.conv2d(xr, k_c, padding=pad, groups=c)
    return F.mse_loss(hp_hat, hp_ref)


def select_bn_layers(model: nn.Module, scope: str = "early") -> list[nn.BatchNorm2d]:
    """Select BatchNorm2d layers for feature-manifold alignment ('early' or 'all')."""
    bns: list[nn.BatchNorm2d] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.BatchNorm2d) or not mod.track_running_stats:
            continue
        if scope == "early":
            if any(prefix in name for prefix in ("norm0", "denseblock1", "transition1", "denseblock2", "bn1", "layer1", "layer2")):
                bns.append(mod)
        else:
            bns.append(mod)
    if not bns:
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d) and m.track_running_stats]
    return bns


def compute_bn_discrepancy(
    model: nn.Module,
    x: torch.Tensor,
    bn_layers: Sequence[nn.BatchNorm2d],
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute differentiable BatchNorm feature-manifold discrepancy L_BN(x) against frozen source stats."""
    losses: list[torch.Tensor] = []
    handles = []

    def _make_hook(mod: nn.BatchNorm2d):
        def _hook(_mod, inputs):
            act = inputs[0].float()
            reduce_dims = (0, 2, 3) if act.shape[0] > 1 else (2, 3)
            mu = act.mean(dim=reduce_dims)
            var = act.var(dim=reduce_dims, unbiased=False)
            sigma = torch.sqrt(var + eps)
            src_mu = mod.running_mean.detach().float()
            src_sigma = torch.sqrt(mod.running_var.detach().float().clamp_min(0.0) + eps)
            losses.append(F.mse_loss(mu, src_mu) + F.mse_loss(sigma, src_sigma))

        return _hook

    for m in bn_layers:
        handles.append(m.register_forward_pre_hook(_make_hook(m)))

    was_training = model.training
    model.eval()
    try:
        _ = model(x)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    if not losses:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    return torch.stack(losses).mean()


def rf_tta_step(
    rf_model: nn.Module,
    classifier: nn.Module,
    x_tgt: torch.Tensor,
    bn_layers: Sequence[nn.BatchNorm2d],
    t0: float = 0.75,
    steps: int = 8,
    eta: float = 0.5,
    lam_bn: float = 1.0,
    lam_anat: float = 1.0,
    grad_clip: float = 3.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Run Jacobian-free guided Rectified Flow TTA from t0 -> 1 on a batch x_tgt."""
    if device is None:
        device = x_tgt.device

    gen = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(x_tgt.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=x_tgt.dtype)
    x_t = t0 * x_tgt + (1.0 - t0) * eps
    dt = (1.0 - t0) / max(steps, 1)
    bs = x_tgt.shape[0]
    use_guidance = (eta > 0.0) and (lam_bn > 0.0 or lam_anat > 0.0)

    rf_model.eval()
    classifier.eval()

    for k in range(steps):
        t_val = t0 + k * dt
        t_tensor = torch.full((bs,), t_val, device=device, dtype=torch.float32)
        with torch.no_grad():
            with autocast_context(device, dtype):
                v = rf_model(x_t, t_tensor, None)

        if use_guidance:
            x1_hat = (x_t.float() + (1.0 - t_val) * v.float()).detach().requires_grad_(True)
            loss = torch.zeros((), device=device, dtype=torch.float32)
            if lam_bn > 0.0:
                loss = loss + lam_bn * compute_bn_discrepancy(classifier, x1_hat.to(dtype=x_tgt.dtype), bn_layers)
            if lam_anat > 0.0:
                loss = loss + lam_anat * high_freq_l2(x1_hat, x_tgt)
            grad = torch.autograd.grad(loss, x1_hat)[0]
            # Normalize by per-sample RMS so eta is resolution-independent in [-1, 1] pixel space.
            rms = grad.flatten(1).pow(2).mean(dim=1, keepdim=True).sqrt().view(-1, 1, 1, 1).clamp_min(1e-6)
            grad = grad / rms
            if grad_clip > 0.0:
                grad = grad.clamp(-grad_clip, grad_clip)
            v_guided = v.float() - eta * grad
            x_t = (x_t.float() + dt * v_guided).to(dtype=x_tgt.dtype)
        else:
            x_t = x_t + dt * v

    return x_t.clamp(-1.0, 1.0)


@torch.no_grad()
def predict_no_adapt(
    classifier: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    head_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    classifier.eval()
    probs_all, labels_all = [], []
    for x_u8, y in batches:
        x = x_u8.to(device=device, dtype=dtype) * (1.0 / 127.5) - 1.0
        with autocast_context(device, dtype):
            logits = classifier(x)[:, head_idx : head_idx + 1]
        probs_all.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels_all.append(y.cpu().numpy())
    return np.concatenate(labels_all, axis=0), np.concatenate(probs_all, axis=0)


@torch.no_grad()
def predict_bn_adapt(
    classifier: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    head_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """AdaBN-style evaluation using target batch statistics without weight updates."""
    classifier.train()
    probs_all, labels_all = [], []
    for x_u8, y in batches:
        x = x_u8.to(device=device, dtype=dtype) * (1.0 / 127.5) - 1.0
        with autocast_context(device, dtype):
            logits = classifier(x)[:, head_idx : head_idx + 1]
        probs_all.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels_all.append(y.cpu().numpy())
    classifier.eval()
    return np.concatenate(labels_all, axis=0), np.concatenate(probs_all, axis=0)


def predict_tent(
    base_classifier: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    head_idx: int,
    lr: float = 1e-3,
    steps_per_batch: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Online TENT: minimize binary prediction entropy by updating BN affine params."""
    model = deepcopy(base_classifier).to(device=device)
    model.requires_grad_(False)
    bn_params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                m.weight.requires_grad_(True)
                bn_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                bn_params.append(m.bias)

    opt = torch.optim.Adam(bn_params, lr=lr)
    model.train()
    probs_all, labels_all = [], []

    for x_u8, y in batches:
        x = x_u8.to(device=device, dtype=dtype) * (1.0 / 127.5) - 1.0
        for _ in range(steps_per_batch):
            opt.zero_grad(set_to_none=True)
            with autocast_context(device, dtype):
                logits = model(x)[:, head_idx : head_idx + 1]
            p = torch.sigmoid(logits.float()).clamp(1e-6, 1.0 - 1e-6)
            entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
            entropy.backward()
            opt.step()

        with torch.no_grad():
            with autocast_context(device, dtype):
                logits = model(x)[:, head_idx : head_idx + 1]
            probs_all.append(torch.sigmoid(logits.float()).cpu().numpy())
            labels_all.append(y.cpu().numpy())

    return np.concatenate(labels_all, axis=0), np.concatenate(probs_all, axis=0)
