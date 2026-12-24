"""The HEALPix convolutions as sparse products: 3 to 7 times faster on a GPU without Triton.

healpix-analyse has fast compiled kernels, which need CUDA 12.  On an older GPU it falls back on a
loop that saves memory.  ``speed_up(net)`` replaces this loop by a sparse product with the same
result (to rounding), at the price of more memory.  Where the compiled kernels run, it does nothing.
"""

from __future__ import annotations

import types

import torch
from healpix_analyse import HealPixConv, HealPixConvTranspose


class _Product(torch.autograd.Function):
    """``a @ x`` for a constant sparse ``a``; ``at`` is its transpose, for the gradient."""

    @staticmethod
    def forward(ctx, x, a, at):
        ctx.at = at
        return a @ x

    @staticmethod
    def backward(ctx, g):
        return ctx.at @ g.float(), None, None


def _stencil(conv):
    """The interpolation from the cells to the 9 points of the stencil of each cell, and its transpose."""
    idx, w = conv._tap_idx[:, :, 0].long(), conv._tap_w[:, :, 0].float()       # [9, 4, N]
    p, _, n = idx.shape
    row = torch.arange(p * n, device=idx.device).view(p, 1, n).expand_as(idx)
    a = torch.sparse_coo_tensor(torch.stack([row.reshape(-1), idx.reshape(-1)]), w.reshape(-1), (p * n, conv.K)).coalesce()
    return a.to_sparse_csr(), a.t().coalesce().to_sparse_csr()


def _conv(self, x):
    b, c, n = x.shape
    p = self.weight.shape[-1]
    y = _Product.apply(x.permute(2, 0, 1).reshape(n, b * c).float(), *self._sparse)          # [9 N', B C]
    y = torch.bmm(y.view(p, -1, c), self.weight[0].permute(2, 0, 1)).sum(0) + self.bias
    return y.view(-1, b, y.shape[-1]).permute(1, 2, 0).contiguous()


def _conv_transpose(self, x):
    b, c, n = x.shape
    p = self.weight.shape[-1]
    y = x.permute(2, 0, 1).reshape(1, n * b, c).expand(p, -1, -1)
    y = torch.bmm(y, self.weight[0].permute(2, 1, 0))                                        # [9, N B, C']
    a, at = self._sparse
    y = _Product.apply(y.reshape(p * n, -1).float(), at, a)                                  # [N', B C']
    return y.view(y.shape[0], b, -1).permute(1, 2, 0).contiguous() + self.bias.view(1, -1, 1)


def speed_up(net, force: bool = False):
    """Give the convolutions of ``net`` their sparse form, in place.  Returns ``net``."""
    for m in net.modules():
        if not isinstance(m, HealPixConv) or m.missing != "centre" or m._tap_idx.shape[2] != 1:
            continue
        if not force and not (m.weight.is_cuda and _no_triton()):
            continue
        m._sparse = _stencil(m)
        m.forward = types.MethodType(_conv_transpose if isinstance(m, HealPixConvTranspose) else _conv, m)
    return net


def _no_triton() -> bool:
    if int((torch.version.cuda or "0").split(".")[0]) < 12:
        return True
    try:
        import triton  # noqa: F401
        return False
    except ImportError:
        return True
