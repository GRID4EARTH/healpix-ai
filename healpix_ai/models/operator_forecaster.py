"""The latent-dynamics forecaster with an interchangeable spatial operator.

Same model as :class:`~healpix_ai.models.forecaster.LatentForecaster` (encoder,
forcing encoder, latent propagator with a learned per-channel decay, decoder,
damped small-scale skip, latent-consistency and reconstruction losses, rollouts),
but every spatial layer comes from :class:`~healpix_ai.models.ops.Ops`, so the
gauge-equivariant HEALPix convolution can be swapped for a HEALPix graph
convolution, a HEALPix graph attention or a planar convolution on a lat/lon grid
without touching anything else.  This is the model of the parameter-efficiency
comparison (experiment E3 of the paper): no window attention in the propagator
(it exists only on HEALPix), the same resampling for every family, and the same
input treatment of land (NaN -> 0 plus a validity channel).

Inputs and outputs stay on HEALPix ``[B, C, N]`` whatever the family; the planar
family projects to a grid after the input channels are assembled and back to
HEALPix after its last layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import PositionalEncoding
from .forecaster import LatentForecaster
from .ops import Ops, Pointwise


class CNA(nn.Module):
    def __init__(self, ops, level, cin, cout):
        super().__init__()
        self.op, self.norm, self.act = ops.local(level, cin, cout), ops.norm(cout), nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.op(x)))


class Res(nn.Module):
    def __init__(self, ops, level, c, dropout=0.0):
        super().__init__()
        self.a, self.b = CNA(ops, level, c, c), CNA(ops, level, c, c)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return x + self.b(self.drop(self.a(x)))


class Encoder(nn.Module):
    def __init__(self, ops, level, cin, widths, dropout=0.0):
        super().__init__()
        self.stem = CNA(ops, level, cin, widths[0])
        self.blocks = nn.ModuleList([Res(ops, level, widths[0], dropout)])
        self.downs = nn.ModuleList()
        for i in range(1, len(widths)):
            self.downs.append(ops.down(level - i + 1, widths[i - 1], widths[i]))
            self.blocks.append(Res(ops, level - i, widths[i], dropout))

    def forward(self, x):
        h = self.blocks[0](self.stem(x))
        for down, blk in zip(self.downs, self.blocks[1:]):
            h = blk(down(h))
        return h


class Decoder(nn.Module):
    def __init__(self, ops, level, cout, widths, dropout=0.0):
        super().__init__()
        n = len(widths)
        self.blocks, self.ups = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(1, n)):
            self.blocks.append(Res(ops, level - i, widths[i], dropout))
            self.ups.append(ops.up(level - i + 1, widths[i], widths[i - 1]))
        self.final = Res(ops, level, widths[0], dropout)
        self.head = ops.local(level, widths[0], cout)

    def forward(self, z):
        h = z
        for blk, up in zip(self.blocks, self.ups):
            h = up(blk(h))
        return self.head(self.final(h))


class OperatorForecaster(LatentForecaster):
    """The latent forecaster with a chosen spatial operator (gauge, gcn, gat or flat)."""

    def __init__(self, level: int, n_state: int, n_forcing: int, n_hist: int = 2,
                 widths=(32, 64, 96), n_prop_blocks: int = 4, n_season: int = 4, n_static: int = 1,
                 pe_frequencies: int = 2, operator: str = "gauge", small_scale_skip: bool = True,
                 dropout: float = 0.0, device=None):
        nn.Module.__init__(self)
        device = torch.device("cpu") if device is None else torch.device(device)
        ops = Ops(operator, device)
        self.operator = operator
        self.level, self.n_state, self.n_forcing, self.n_hist = level, n_state, n_forcing, n_hist
        self.latent_level = level - (len(widths) - 1)
        if self.latent_level < 0:
            raise ValueError("too many levels down for this level")
        self.pe = PositionalEncoding(level, pe_frequencies, device=device)
        pe_lat = PositionalEncoding(self.latent_level, pe_frequencies, device=device)
        self.to_int = ops.to_internal(level)
        self.to_hp = ops.to_healpix(level)
        with torch.no_grad():
            self.register_buffer("pe_lat_int", ops.to_internal(self.latent_level)(pe_lat(1)),
                                 persistent=False)
        ctx = n_static + self.pe.channels + n_season
        # state history (NaN -> 0) + its validity mask + forcing + context
        self.encoder = Encoder(ops, level, 2 * n_hist * n_state + n_forcing + ctx, widths, dropout)
        self.forcing_encoder = Encoder(ops, level, n_forcing + ctx, widths, dropout)
        cz = widths[-1]
        self.prop_in = Pointwise(2 * cz + pe_lat.channels, cz)
        self.prop = nn.ModuleList([Res(ops, self.latent_level, cz, dropout) for _ in range(n_prop_blocks)])
        self.prop_out = Pointwise(cz, cz)
        nn.init.zeros_(self.prop_out.lin.weight)
        nn.init.zeros_(self.prop_out.lin.bias)
        self.gamma = nn.Parameter(torch.full((cz,), -4.0))
        self.decoder = Decoder(ops, level, n_state, widths, dropout)
        self.rho = nn.Parameter(torch.full((n_state, 12 * 4 ** level), 2.2, device=device)) \
            if small_scale_skip else None
        self.to(device)

    def encode(self, state_hist, forcing, static, season):
        B, N = state_hist.shape[0], state_hist.shape[-1]
        h = state_hist.reshape(B, -1, N)
        x = torch.cat([torch.nan_to_num(h), torch.isfinite(h).to(h.dtype), forcing,
                       self._ctx(static, season)], dim=1)
        return self.encoder(self.to_int(x))

    def encode_forcing(self, forcing, static, season):
        return self.forcing_encoder(self.to_int(torch.cat([forcing, self._ctx(static, season)], dim=1)))

    def propagate(self, z, e):
        B = z.shape[0]
        pe = self.pe_lat_int.expand(B, *self.pe_lat_int.shape[1:]).to(z.dtype)
        h = self.prop_in(torch.cat([z, e, pe], dim=1))
        for blk in self.prop:
            h = blk(h)
        decay = torch.exp(-nn.functional.softplus(self.gamma)).view(1, -1, *[1] * (z.dim() - 2))
        return decay * z + self.prop_out(h)

    def decode(self, z):
        return self.to_hp(self.decoder(z))
