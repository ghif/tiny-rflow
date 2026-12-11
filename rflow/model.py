"""Compact, static-shape Time-Conditioned U-Net for 32x32 RGB images (SVHN / CIFAR-10)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Create sinusoidal embeddings for continuous timesteps t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    """Residual conv block with GroupNorm, SiLU, and scale-shift time conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Multi-head self-attention over spatial tokens at low resolution (e.g. 8x8)."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).view(b, c, h * w).transpose(1, 2)
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return x + out.transpose(1, 2).view(b, c, h, w)


class TimeUNet(nn.Module):
    """Compact 3-stage conditional U-Net predicting velocity v_theta(x_t, t, y) for 32x32 RGB images."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        time_dim = base_channels * 4

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.time_dim = base_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        # Extra index (num_classes) serves as the null/unconditional token for CFG.
        self.label_emb = nn.Embedding(num_classes + 1, time_dim) if num_classes > 0 else None

        self.stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        # Encoder: 32x32 -> 16x16 -> 8x8
        self.enc1 = ResBlock(c1, c1, time_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc2 = ResBlock(c2, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc3 = ResBlock(c3, c3, time_dim)
        self.attn_enc = SelfAttention2d(c3)

        # Bottleneck at 8x8
        self.mid1 = ResBlock(c3, c3, time_dim)
        self.attn_mid = SelfAttention2d(c3)
        self.mid2 = ResBlock(c3, c3, time_dim)

        # Decoder: 8x8 -> 16x16 -> 32x32
        self.dec3 = ResBlock(c3 + c3, c3, time_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1)
        self.dec2 = ResBlock(c2 + c2, c2, time_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1)
        self.dec1 = ResBlock(c1 + c1, c1, time_dim)

        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim).to(dtype=x.dtype))
        if self.label_emb is None:
            cond_emb = t_emb
        else:
            if y is None:
                y_idx = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
                label_vec = self.label_emb(y_idx).to(dtype=x.dtype)
            elif y.is_floating_point():
                weights = y.to(dtype=x.dtype)
                weight_sum = weights.sum(dim=-1, keepdim=True)
                norm_w = torch.where(
                    weight_sum > 0,
                    weights / weight_sum.clamp_min(1e-8),
                    torch.zeros_like(weights),
                )
                class_emb = norm_w @ self.label_emb.weight[: self.num_classes].to(dtype=x.dtype)
                null_emb = self.label_emb.weight[self.num_classes].to(dtype=x.dtype).unsqueeze(0)
                label_vec = torch.where(weight_sum > 0, class_emb, null_emb)
            else:
                label_vec = self.label_emb(y).to(dtype=x.dtype)
            cond_emb = t_emb + label_vec

        h0 = self.stem(x)
        h1 = self.enc1(h0, cond_emb)
        h2 = self.enc2(self.down1(h1), cond_emb)
        h3 = self.attn_enc(self.enc3(self.down2(h2), cond_emb))

        m = self.mid2(self.attn_mid(self.mid1(h3, cond_emb)), cond_emb)

        d3 = self.dec3(torch.cat([m, h3], dim=1), cond_emb)
        d2 = self.dec2(torch.cat([self.up2(d3), h2], dim=1), cond_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), h1], dim=1), cond_emb)

        return self.out_conv(F.silu(self.out_norm(d1)))
