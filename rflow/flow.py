"""Conditional Rectified Flow objective, CFG ODE integrators, and Conditional Reflow."""

from typing import Tuple
import torch
import torch.nn.functional as F


def sample_timesteps(
    batch_size: int,
    device: torch.device,
    mode: str = "logit_normal",
    eps: float = 1e-4,
) -> torch.Tensor:
    """Sample continuous timesteps t in (0, 1).

    - 'uniform': U(0, 1)
    - 'logit_normal': sigmoid(N(0, 1)), concentrating samples near t=0.5 (SD3-style).
    """
    if mode == "uniform":
        t = torch.rand(batch_size, device=device)
    elif mode == "logit_normal":
        t = torch.sigmoid(torch.randn(batch_size, device=device))
    else:
        raise ValueError(f"Unknown timestep sampling mode '{mode}'. Use 'uniform' or 'logit_normal'.")
    return t.clamp(eps, 1.0 - eps)


def rectified_flow_loss(
    model: torch.nn.Module,
    x1: torch.Tensor,
    y: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    t_sampling: str = "logit_normal",
    cond_drop_prob: float = 0.1,
    null_class: int = 10,
) -> torch.Tensor:
    """Compute the Conditional Rectified Flow (or Conditional Reflow) velocity MSE loss.

    Convention: t=0 is noise (X_0), t=1 is data (X_1), so
        X_t = (1 - t) * X_0 + t * X_1,
        target velocity v* = X_1 - X_0.

    When y is provided, each label is replaced with `null_class` with probability
    `cond_drop_prob` to enable Classifier-Free Guidance (CFG) at inference.
    """
    if x0 is None:
        x0 = torch.randn_like(x1)
    if y is not None and cond_drop_prob > 0.0:
        drop_mask = torch.rand(x1.shape[0], device=x1.device) < cond_drop_prob
        y = torch.where(drop_mask, torch.full_like(y, null_class), y)

    t = sample_timesteps(x1.shape[0], device=x1.device, mode=t_sampling)
    t_view = t.view(-1, 1, 1, 1).to(dtype=x1.dtype)

    xt = (1.0 - t_view) * x0 + t_view * x1
    target_v = x1 - x0
    pred_v = model(xt, t, y)
    return F.mse_loss(pred_v, target_v)


def _predict_velocity(
    model: torch.nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    y: torch.Tensor | None,
    cfg_scale: float,
    null_class: int,
) -> torch.Tensor:
    """Predict velocity with optional batched Classifier-Free Guidance."""
    if y is None or cfg_scale == 1.0:
        return model(x, t, y)

    if y.is_floating_point():
        null_y = torch.zeros_like(y)
    else:
        null_y = torch.full_like(y, null_class)
    x_cat = torch.cat([x, x], dim=0)
    t_cat = torch.cat([t, t], dim=0)
    y_cat = torch.cat([y, null_y], dim=0)
    v_cond, v_uncond = model(x_cat, t_cat, y_cat).chunk(2, dim=0)
    return v_uncond + cfg_scale * (v_cond - v_uncond)


@torch.no_grad()
def sample_ode(
    model: torch.nn.Module,
    z0: torch.Tensor,
    y: torch.Tensor | None = None,
    steps: int = 20,
    method: str = "euler",
    cfg_scale: float = 2.0,
    null_class: int = 10,
) -> torch.Tensor:
    """Integrate dX_t / dt = v_theta(X_t, t, y) from t=0 to t=1 with optional CFG."""
    dt = 1.0 / steps
    x = z0
    batch_size = z0.shape[0]

    for i in range(steps):
        t0 = torch.full((batch_size,), i * dt, device=z0.device, dtype=torch.float32)
        v1 = _predict_velocity(model, x, t0, y, cfg_scale, null_class)
        if method == "euler":
            x = x + dt * v1
        elif method == "heun":
            if i == steps - 1:
                x = x + dt * v1
            else:
                t1 = torch.full((batch_size,), (i + 1) * dt, device=z0.device, dtype=torch.float32)
                x_mid = x + dt * v1
                v2 = _predict_velocity(model, x_mid, t1, y, cfg_scale, null_class)
                x = x + 0.5 * dt * (v1 + v2)
        else:
            raise ValueError(f"Unknown ODE method '{method}'. Use 'euler' or 'heun'.")
    return x


@torch.no_grad()
def generate_reflow_pairs(
    model: torch.nn.Module,
    num_samples: int,
    batch_size: int,
    num_classes: int = 10,
    image_shape: Tuple[int, int, int] = (3, 32, 32),
    steps: int = 50,
    method: str = "heun",
    cfg_scale: float = 2.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    clamp_range: Tuple[float, float] | None = (-1.0, 1.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate coupled (X_0, X_1_hat, y) triples by integrating a guided (or unconditional) 1-RF model."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    x0_chunks, x1_chunks, y_chunks = [], [], []
    remaining = num_samples
    while remaining > 0:
        bs = min(batch_size, remaining)
        z0 = torch.randn(bs, *image_shape, device=device, dtype=dtype)
        if num_classes > 0:
            y = torch.randint(0, num_classes, (bs,), device=device, dtype=torch.long)
            y_in = y
            eff_cfg = cfg_scale
        else:
            y = torch.zeros(bs, device=device, dtype=torch.long)
            y_in = None
            eff_cfg = 1.0
        x1_hat = sample_ode(
            model,
            z0,
            y=y_in,
            steps=steps,
            method=method,
            cfg_scale=eff_cfg,
            null_class=max(num_classes, 0),
        )
        if clamp_range is not None:
            x1_hat = x1_hat.clamp(clamp_range[0], clamp_range[1])
        x0_chunks.append(z0.cpu())
        x1_chunks.append(x1_hat.cpu())
        y_chunks.append(y.cpu())
        remaining -= bs

    return torch.cat(x0_chunks, dim=0), torch.cat(x1_chunks, dim=0), torch.cat(y_chunks, dim=0)
