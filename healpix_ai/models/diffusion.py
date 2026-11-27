"""Residual diffusion: the part of the next pentad the deterministic step misses.

The deterministic forecaster predicts the conditional mean x_hat_{t+1}; for a
chaotic system the mean is smoother than any real field and its error grows
with lead time.  A diffusion model (EDM, Karras et al. 2022) learns the
distribution of the residual r = x_{t+1} - x_hat_{t+1} given the context
(x_hat_{t+1}, x_t, forcing t+1, land, season), so that

    x_{t+1} = x_hat_{t+1} + r,   r ~ p(r | context)

gives an ensemble of physically textured fields; rolled out with the
forecaster in ``"reencode"`` mode, each sampled residual feeds the next step
and the spread grows with lead time.

The denoiser is a U-Net of healpix-analyse layers on the full sphere; the
noise level enters every block by FiLM.  Land cells are zero in the inputs
and outside the loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import ConvNormAct, Down, PositionalEncoding, ResBlock, Up, noise_embedding


class _DenoiserUNet(nn.Module):
    def __init__(self, level, c_in, c_out, widths, emb_dim, device):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(emb_dim, 4 * emb_dim), nn.SiLU(),
                                 nn.Linear(4 * emb_dim, emb_dim))
        self.emb_dim = emb_dim
        n = len(widths)
        self.stem = ConvNormAct(level, c_in, widths[0], emb_dim, device=device)
        self.enc = nn.ModuleList([ResBlock(level - i, widths[i], emb_dim, device=device)
                                  for i in range(n)])
        self.downs = nn.ModuleList([Down(level - i, widths[i], widths[i + 1], device=device)
                                    for i in range(n - 1)])
        self.ups = nn.ModuleList([Up(level - i, widths[i + 1], widths[i], device=device)
                                  for i in reversed(range(n - 1))])
        self.merge = nn.ModuleList([nn.Conv1d(2 * widths[i], widths[i], 1)
                                    for i in reversed(range(n - 1))])
        self.dec = nn.ModuleList([ResBlock(level - i, widths[i], emb_dim, device=device)
                                  for i in reversed(range(n - 1))])
        from healpix_analyse import HealPixConv
        self.head = HealPixConv(level, widths[0], c_out, kernel_sz=3, device=device)
        nn.init.zeros_(self.head.weight)

    def forward(self, x, c_noise):
        e = self.emb(noise_embedding(c_noise, self.emb_dim))
        h = self.stem(x, e)
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h, e)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)
        for up, merge, blk in zip(self.ups, self.merge, self.dec):
            h = blk(merge(torch.cat([up(h), skips.pop()], dim=1)), e)
        return self.head(h)


class ResidualDiffusion(nn.Module):
    """EDM denoiser D(r; sigma, context) for the residual of one step."""

    def __init__(self, level, n_state, n_forcing, widths=(32, 64, 96, 128), emb_dim=64,
                 n_season=4, n_static=1, pe_frequencies=2, sigma_data=0.5, device=None):
        super().__init__()
        device = torch.device("cpu") if device is None else torch.device(device)
        self.level, self.n_state, self.sigma_data = level, n_state, float(sigma_data)
        self.pe = PositionalEncoding(level, pe_frequencies, device=device)
        # inputs: noisy residual, x_hat, x_t, forcing, static, position, season
        c_in = 3 * n_state + n_forcing + n_static + self.pe.channels + n_season
        self.net = _DenoiserUNet(level, c_in, n_state, widths, emb_dim, device)

    def context(self, x_hat, x_t, forcing, static, season):
        B, N = x_hat.shape[0], x_hat.shape[-1]
        seas = season[:, :, None].expand(-1, -1, N)
        return torch.cat([torch.nan_to_num(x_hat), torch.nan_to_num(x_t), forcing, static,
                          self.pe(B).to(x_hat.dtype), seas], dim=1)

    def denoise(self, r_noisy, sigma, ctx):
        """EDM preconditioning; sigma [B]."""
        sd = self.sigma_data
        s = sigma.view(-1, 1, 1)
        c_skip = sd ** 2 / (s ** 2 + sd ** 2)
        c_out = s * sd / (s ** 2 + sd ** 2).sqrt()
        c_in = 1 / (s ** 2 + sd ** 2).sqrt()
        c_noise = sigma.log() / 4
        F = self.net(torch.cat([c_in * r_noisy, ctx], dim=1), c_noise)
        return c_skip * r_noisy + c_out * F

    def loss(self, r, ctx, p_mean=-1.2, p_std=1.2):
        """r [B, S, N] residual with NaN on land."""
        m = torch.isfinite(r)
        r0 = torch.nan_to_num(r)
        sigma = torch.exp(p_mean + p_std * torch.randn(r.shape[0], device=r.device))
        n = torch.randn_like(r0) * sigma.view(-1, 1, 1)
        d = self.denoise(r0 + n, sigma, ctx)
        w = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        err = torch.where(m, d - r0, torch.zeros_like(d)) ** 2
        return (w.view(-1, 1, 1) * err).sum() / m.sum().clamp_min(1)

    @torch.no_grad()
    def sample(self, ctx, n_steps=18, sigma_min=0.002, sigma_max=80.0, rho=7.0, generator=None):
        """Heun sampler of EDM (deterministic ODE); returns r [B, S, N]."""
        B, N = ctx.shape[0], ctx.shape[-1]
        dev = ctx.device
        i = torch.arange(n_steps, device=dev, dtype=torch.float64)
        t = (sigma_max ** (1 / rho) + i / (n_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        t = torch.cat([t, torch.zeros(1, device=dev, dtype=torch.float64)])
        x = torch.randn((B, self.n_state, N), device=dev, generator=generator) * t[0].float()
        for k in range(n_steps):
            tc, tn = t[k].float(), t[k + 1].float()
            d = (x - self.denoise(x, tc.expand(B), ctx)) / tc
            xn = x + (tn - tc) * d
            if tn > 0:
                d2 = (xn - self.denoise(xn, tn.expand(B), ctx)) / tn
                xn = x + (tn - tc) * 0.5 * (d + d2)
            x = xn
        return x
