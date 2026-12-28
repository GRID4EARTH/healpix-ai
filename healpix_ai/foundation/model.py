"""The masked model: a transformer that reads some tokens of a window and fills in the others.

The encoder sees the visible tokens only, and two more: the cell in the middle of the window, its
NESTED id read digit by digit, and the date.  Each of the two is sometimes replaced by "unknown".  A small
decoder then receives a question for each hidden token (which field, which time, which place) and
answers with its values.  The questions hold no value of the maps.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from ..embedding.model import Block, CellIdEncoder, DateEncoder, rotary
from . import windows as win


@dataclass
class Config:
    dim: int = 256
    depth: int = 8
    heads: int = 8
    decoder_dim: int = 192
    decoder_depth: int = 3
    decoder_heads: int = 6


class Questions(nn.Module):
    """What is known of a token without its values: field, time, ground below it."""

    def __init__(self, dim: int):
        super().__init__()
        self.group = nn.Parameter(torch.randn(win.N_GROUPS, dim) * 0.02)
        self.time = nn.Parameter(torch.randn(win.N_TIMES, 1, 1, dim) * 0.02)
        self.ground = nn.Linear(2 * win.PIXELS, dim)

    def forward(self, ground):                                      # [B, 64, 32] -> [B, 2, 64, G, dim]
        return self.group + self.time + self.ground(ground)[:, None, :, None]


class MaskedModel(nn.Module):
    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.cfg = c = cfg or Config()
        self.register_buffer("used", win.used(), persistent=False)
        self.read = nn.Parameter(torch.randn(win.N_GROUPS, win.N_VALUES, c.dim) / math.sqrt(win.N_VALUES))
        self.where_in, self.where_out = Questions(c.dim), Questions(c.decoder_dim)
        self.cell, self.date = CellIdEncoder(win.CENTRES[-1], c.dim), DateEncoder(c.dim)
        self.hour = nn.Linear(2, c.dim)
        self.unknown = nn.Parameter(torch.randn(2, c.dim) * 0.02)
        self.encoder = nn.ModuleList([Block(c.dim, c.heads) for _ in range(c.depth)])
        self.norm = nn.LayerNorm(c.dim, eps=1e-6)
        self.to_decoder = nn.Linear(c.dim, c.decoder_dim)
        self.decoder = nn.ModuleList([Block(c.decoder_dim, c.decoder_heads) for _ in range(c.decoder_depth)])
        self.norm_out = nn.LayerNorm(c.decoder_dim, eps=1e-6)
        self.write = nn.Parameter(torch.randn(win.N_GROUPS, c.decoder_dim, win.N_VALUES) * 0.02)

    # ---- the two extra tokens
    def lead(self, b, know_cell=None, know_date=None):
        """``[B, 2, dim]``: the cell and the date; ``know_*`` are booleans ``[B]``, all known without them."""
        day = b["date"]
        phase = 2 * math.pi * day[:, 2].float() / 24
        out = [self.cell(b["id"], b["depth"]), self.date(day[:, 0], day[:, 1]) + self.hour(torch.stack([phase.sin(), phase.cos()], -1))]
        for k, know in enumerate((know_cell, know_date)):
            if know is not None:
                out[k] = torch.where(know[:, None], out[k], self.unknown[k])
        return torch.stack(out, 1)

    def encode(self, b, keep=None, know_cell=None, know_date=None):
        """Read the tokens ``keep [B, K]`` (positions in the flat list of tokens; all without it).

        Returns the two extra tokens and the tokens read, ``[B, 2 + K, dim]``.
        """
        x = b["x"] * self.used
        t = (torch.einsum("btpgv,gvd->btpgd", x, self.read) + self.where_in(b["ground"])).flatten(1, 3)
        xy = places(b["xy"])
        if keep is not None:
            t = t.gather(1, keep[..., None].expand(-1, -1, t.shape[-1]))
            xy = xy.gather(1, keep[..., None].expand(-1, -1, 2))
        h = torch.cat([self.lead(b, know_cell, know_date), t], 1)
        cs = rotary(xy, self.cfg.dim // self.cfg.heads)
        for f in self.encoder:
            h = f(h, cs)
        return self.norm(h)

    def forward(self, b, keep, know_cell=None, know_date=None):
        """The values of all the tokens, ``[B, 2, 64, G, V]``; only those of the hidden ones are of interest."""
        h = self.to_decoder(self.encode(b, keep, know_cell, know_date))
        q = self.where_out(b["ground"]).flatten(1, 3)
        q = q.scatter_add(1, keep[..., None].expand(-1, -1, q.shape[-1]), h[:, 2:].to(q.dtype))
        h = torch.cat([h[:, :2].to(q.dtype), q], 1)
        cs = rotary(places(b["xy"]), self.cfg.decoder_dim // self.cfg.decoder_heads)
        for f in self.decoder:
            h = f(h, cs)
        h = self.norm_out(h[:, 2:]).unflatten(1, (win.N_TIMES, win.N_PLACES, win.N_GROUPS))
        return torch.einsum("btpgd,gdv->btpgv", h, self.write)

    def save(self, path, **extra):
        torch.save({"config": asdict(self.cfg), "model": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> "MaskedModel":
        d = torch.load(path, map_location=device, weights_only=True)
        m = cls(Config(**d["config"])).to(device)
        m.load_state_dict(d["model"])
        return m.eval()


def places(xy):
    """``[B, 64, 2]`` -> ``[B, tokens, 2]``: the place of every token of the flat list."""
    return xy[:, None, :, None].expand(-1, win.N_TIMES, -1, win.N_GROUPS, -1).flatten(1, 3)


# ---- what is hidden ----------------------------------------------------------------
def draw_masks(xy, share: float, generator=None):
    """Which tokens to read: ``keep [B, K]`` with ``K = share`` of all the tokens.

    Each window hides either tokens at random, or first a whole disc, or whole fields, or one of
    the two times; random tokens then complete the hidden part to ``1 - share``.
    """
    B, dev = len(xy), xy.device

    def r(*s):
        return torch.rand(*s, device=dev, generator=generator)
    shape = B, win.N_TIMES, win.N_PLACES, win.N_GROUPS
    kind = (4 * r(B)).long()
    middle = xy.gather(1, (win.N_PLACES * r(B)).long()[:, None, None].expand(-1, 1, 2))
    disc = (xy - middle).norm(dim=-1) < 1 + 2.5 * r(B, 1)                                    # radius 400 to 1400 km
    fields = r(B, win.N_GROUPS).argsort(1) < 1 + (4 * r(B, 1)).long()                        # one to four fields
    times = torch.arange(win.N_TIMES, device=dev) == (win.N_TIMES * r(B, 1)).long()
    hide = torch.zeros(shape, dtype=torch.bool, device=dev)
    hide |= (kind == 1)[:, None, None, None] & disc[:, None, :, None]
    hide |= (kind == 2)[:, None, None, None] & fields[:, None, None]
    hide |= (kind == 3)[:, None, None, None] & times[:, :, None, None]
    order = (r(*shape) + 2 * hide).flatten(1).argsort(1)
    return order[:, : int(share * win.N_TOKENS)]


def hidden(keep) -> torch.Tensor:
    """``[B, 2, 64, G]`` booleans: the tokens that are not in ``keep``."""
    m = torch.ones(len(keep), win.N_TOKENS, dtype=torch.bool, device=keep.device)
    return m.scatter(1, keep, False).unflatten(1, (win.N_TIMES, win.N_PLACES, win.N_GROUPS))


def loss_of(out, x, hide, used):
    """Mean over the fields of the squared error of the hidden tokens, in units of the usual anomalies."""
    e = (((out - x) ** 2) * used).sum(-1) / used.sum(-1)                                     # [B, 2, 64, G]
    h = hide.float()
    return ((e * h).sum((0, 1, 2)) / h.sum((0, 1, 2)).clamp_min(1)).mean()
