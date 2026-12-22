"""Encoder -> dynamics in a latent space -> decoder, on the full sphere.

One step is one pentad.  With ``S`` state channels (the SST anomaly, NaN over
land), ``F`` forcing channels (ERA5 atmosphere, prescribed) and ``n_hist``
input pentads:

* the **encoder** maps [state t-n_hist+1..t, forcing t, land fraction,
  position, season t] at ``level`` to a latent field z_t at ``latent_level``
  (``n_down`` strided convolutions).  Its first convolution is
  ``HealPixConv(missing="local_mean")``: land cells (NaN) are filled by the
  mean of their valid neighbours inside the stencil, no land value is ever
  invented upstream;
* the **forcing encoder** maps [forcing t+1, season t+1, land, position] to
  the latent level the same way;
* the **propagator** advances the latent field one pentad,
  z_{t+1} = exp(-softplus(gamma)) * z_t + P(z_t, e_{t+1}); the per-channel
  decay ``gamma`` is a learned dissipation that keeps long rollouts bounded.
  P alternates local residual blocks (3x3 gauge convolutions) and window
  attention blocks (``HealPixWindowAttention``, basin-scale reach);
* the **decoder** maps z_{t+1} back to the state at ``level``;
* the **small-scale skip** adds back what the latent bottleneck loses from the
  initial state, damped per pixel: x_{t+k} = D(z_{t+k}) + r^k (x_t - D(E(x_t))),
  r in (0, 1) learned per pixel (initially 0.9 per pentad).  At short leads the
  forecast keeps the detail of the initial state (persistence of the small
  scales); at long leads only the latent dynamics remains.

Training losses (see :mod:`healpix_ai.train`): the masked MSE of the decoded
states, plus a latent consistency term ||z_{t+k} - E(true x_{t+k})||^2 (the
propagated latent must stay the encoding of the true state) and the
autoencoder reconstruction ||D(E(true x_{t+k})) - x_{t+k}||^2.

Rollout modes:

* ``"latent"``: encode once, then iterate the propagator in latent space and
  decode every step (the dynamics lives entirely in z);
* ``"reencode"``: decode, then re-encode the decoded state each step; this is
  the mode used with the residual diffusion, whose sampled residual must
  feed back into the next step.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import AttnBlock, ConvNormAct, Down, PositionalEncoding, ResBlock, Up


class _Encoder(nn.Module):
    def __init__(self, level, c_in, widths, missing, device):
        super().__init__()
        self.stem = ConvNormAct(level, c_in, widths[0], missing=missing, device=device)
        self.blocks = nn.ModuleList([ResBlock(level, widths[0], device=device)])
        self.downs = nn.ModuleList()
        for i in range(1, len(widths)):
            self.downs.append(Down(level - i + 1, widths[i - 1], widths[i], device=device))
            self.blocks.append(ResBlock(level - i, widths[i], device=device))

    def forward(self, x):
        h = self.blocks[0](torch.nan_to_num(self.stem(x)))
        for down, block in zip(self.downs, self.blocks[1:]):
            h = block(down(h))
        return h


class _Decoder(nn.Module):
    def __init__(self, level, c_out, widths, device):
        super().__init__()
        n = len(widths)
        self.blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in reversed(range(1, n)):
            self.blocks.append(ResBlock(level - i, widths[i], device=device))
            self.ups.append(Up(level - i + 1, widths[i], widths[i - 1], device=device))
        self.final = ResBlock(level, widths[0], device=device)
        from healpix_analyse import HealPixConv
        self.head = HealPixConv(level, widths[0], c_out, kernel_sz=3, device=device)

    def forward(self, z):
        h = z
        for block, up in zip(self.blocks, self.ups):
            h = up(block(h))
        return self.head(self.final(h))


class LatentForecaster(nn.Module):
    """Encoder, propagator in the latent space, decoder: the SST forecaster."""

    def __init__(self, level: int, n_state: int, n_forcing: int, n_hist: int = 2,
                 widths=(32, 64, 96, 128), n_prop_blocks: int = 4, n_season: int = 4,
                 n_static: int = 1, pe_frequencies: int = 2, prop_attention: bool = True,
                 attn_heads: int = 4, attn_window_level: int | None = None,
                 small_scale_skip: bool = True, dropout: float = 0.0, device=None):
        super().__init__()
        # healpix-analyse layers built with device=None go to CUDA when present: be explicit
        device = torch.device("cpu") if device is None else torch.device(device)
        self.level, self.n_state, self.n_forcing, self.n_hist = level, n_state, n_forcing, n_hist
        self.latent_level = level - (len(widths) - 1)
        if self.latent_level < 0:
            raise ValueError("too many levels down for this level")
        self.pe = PositionalEncoding(level, pe_frequencies, device=device)
        self.pe_lat = PositionalEncoding(self.latent_level, pe_frequencies, device=device)
        ctx = n_static + self.pe.channels + n_season
        self.encoder = _Encoder(level, n_hist * n_state + n_forcing + ctx, widths, "local_mean", device)
        self.forcing_encoder = _Encoder(level, n_forcing + ctx, widths, "centre", device)
        cz = widths[-1]
        self.prop_in = nn.Conv1d(2 * cz + self.pe_lat.channels, cz, 1)
        # local (ResBlock) and, if enabled, basin-scale (window attention) blocks, alternated
        blocks = []
        for i in range(n_prop_blocks):
            if prop_attention and i % 2 == 1 and self.latent_level >= 1:
                blocks.append(AttnBlock(self.latent_level, cz, attn_heads, attn_window_level,
                                        dropout=dropout, device=device))
            else:
                blocks.append(ResBlock(self.latent_level, cz, dropout=dropout, device=device))
        self.prop = nn.ModuleList(blocks)
        self.prop_out = nn.Conv1d(cz, cz, 1)
        nn.init.zeros_(self.prop_out.weight)
        nn.init.zeros_(self.prop_out.bias)
        self.gamma = nn.Parameter(torch.full((cz, 1), -4.0))   # decay ~ softplus(-4) = 0.018 / pentad
        self.decoder = _Decoder(level, n_state, widths, device)
        # damped small-scale skip: pred_k = D(z_k) + r^k (x_t - D(E(x_t))), r per pixel, init 0.9
        self.rho = nn.Parameter(torch.full((n_state, 12 * 4 ** level), 2.2, device=device)) \
            if small_scale_skip else None

    # ---- pieces -------------------------------------------------------
    def _ctx(self, static, season):
        B = static.shape[0]
        seas = season[:, :, None].expand(-1, -1, static.shape[-1])
        return torch.cat([static, self.pe(B).to(static.dtype), seas], dim=1)

    def encode(self, state_hist, forcing, static, season):
        """state_hist [B, n_hist, S, N] (NaN = land), forcing [B, F, N] -> z [B, Cz, Nz]."""
        B = state_hist.shape[0]
        x = torch.cat([state_hist.reshape(B, -1, state_hist.shape[-1]), forcing,
                       self._ctx(static, season)], dim=1)
        return self.encoder(x)

    def encode_forcing(self, forcing, static, season):
        return self.forcing_encoder(torch.cat([forcing, self._ctx(static, season)], dim=1))

    def propagate(self, z, e):
        B = z.shape[0]
        h = self.prop_in(torch.cat([z, e, self.pe_lat(B).to(z.dtype)], dim=1))
        for blk in self.prop:
            h = blk(h)
        decay = torch.exp(-nn.functional.softplus(self.gamma))
        return decay * z + self.prop_out(h)

    def decode(self, z):
        return self.decoder(z)

    def small_decay(self):
        """Per-pixel, per-channel decay per pentad of the small-scale skip, in (0, 1)."""
        return torch.sigmoid(self.rho)

    def _small_scales(self, hist, z):
        """x_t - D(E(x_t)): what the latent bottleneck cannot represent (None if disabled)."""
        if self.rho is None:
            return None
        return torch.nan_to_num(hist[:, -1]) - self.decode(z)

    # ---- rollout ------------------------------------------------------
    def target_latents(self, state, forcing, season, static, rollout: int):
        """Encodings of the true states, z*_{t+k} = E(x_{t+k-n_hist+1..t+k}, f_{t+k}), k = 1..rollout.

        Targets of the latent consistency loss: the propagated z_{t+k} should be
        the encoding of the true state, so that a long rollout stays on the set
        of latents the encoder produces.  -> [B, rollout, Cz, Nz]
        """
        h = self.n_hist
        ckpt = getattr(self, "grad_checkpoint", False) and self.training and torch.is_grad_enabled()
        enc = (lambda *a: torch.utils.checkpoint.checkpoint(self.encode, *a, use_reentrant=False)) \
            if ckpt else self.encode
        return torch.stack([enc(state[:, k:k + h], forcing[:, h - 1 + k], static,
                                season[:, h - 1 + k]) for k in range(1, rollout + 1)], dim=1)

    def _step(self, z, forcing_next, static, season_next):
        """One pentad: encode the forcing, propagate the latent, decode the state."""
        e = self.encode_forcing(forcing_next, static, season_next)
        z = self.propagate(z, e)
        return z, self.decode(z)

    def forward(self, state, forcing, season, static, rollout: int, mode: str = "latent",
                residual_fn=None, return_latents: bool = False):
        """state [B, n_hist+K', S, N], forcing [B, n_hist+K, F, N], season [B, n_hist+K, 4],
        static [B, n_static, N] -> predictions [B, rollout, S, N]
        (and the propagated latents [B, rollout, Cz, Nz] with ``return_latents``).

        Only the first ``n_hist`` pentads of ``state`` are read.  ``residual_fn(pred, k, ctx)``
        (mode "reencode") may add a sampled residual to each step before it is fed back.
        """
        h = self.n_hist
        hist = state[:, :h]
        land = torch.isnan(hist[:, -1:])            # [B, 1, S, N]: keep land NaN in the outputs
        z = self.encode(hist, forcing[:, h - 1], static, season[:, h - 1])
        small, age = self._small_scales(hist, z), 0
        outs, zs = [], []
        ckpt = getattr(self, "grad_checkpoint", False) and self.training and torch.is_grad_enabled()
        for k in range(rollout):
            if ckpt:   # recompute each step in the backward pass: memory independent of the rollout
                z, pred = torch.utils.checkpoint.checkpoint(
                    self._step, z, forcing[:, h + k], static, season[:, h + k], use_reentrant=False)
            else:
                z, pred = self._step(z, forcing[:, h + k], static, season[:, h + k])
            zs.append(z)
            age += 1
            if small is not None:
                pred = pred + self.small_decay() ** age * small
            if residual_fn is not None:
                pred = pred + residual_fn(pred, k, dict(hist=hist, forcing=forcing[:, h + k],
                                                        season=season[:, h + k], static=static))
            outs.append(pred)
            if mode == "reencode" and k + 1 < rollout:
                nxt = pred.masked_fill(land[:, 0], float("nan")).unsqueeze(1)
                hist = torch.cat([hist[:, 1:], nxt], dim=1)
                z = self.encode(hist, forcing[:, h + k], static, season[:, h + k])
                small, age = self._small_scales(hist, z), 0
        out = torch.stack(outs, dim=1)
        out = out.masked_fill(land.expand_as(out), float("nan"))
        return (out, torch.stack(zs, dim=1)) if return_latents else out


def latent_consistency(z_pred, z_true):
    """Mean square distance between propagated and encoded latents, relative to the
    mean square of the encodings (so that shrinking every latent does not lower it)."""
    return ((z_pred - z_true) ** 2).mean() / (z_true ** 2).mean().clamp_min(1e-6)


def masked_mse(pred, target):
    """Mean square error over the finite target cells (ocean for the SST)."""
    m = torch.isfinite(target)
    d = torch.where(m, pred - torch.nan_to_num(target), torch.zeros_like(pred))
    return (d ** 2).sum() / m.sum().clamp_min(1)
