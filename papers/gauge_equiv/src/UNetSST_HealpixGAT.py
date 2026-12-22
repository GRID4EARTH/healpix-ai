"""UNetSST_HealpixGAT

Graph-Attention UNet on the HEALPix sphere.

Why this file exists
--------------------
You already have a spherical U-Net based on *spherical convolutions*.
This alternative model replaces the spatial operator by a **Graph Attention
Network (GAT)** defined on the **HEALPix neighbor graph**.

Key design goals
----------------
* Keep the SAME high-level interface as your other models:
    - __init__(...)
    - forward(x) with x shaped [B, C_in, K]
    - fit(...)
    - predict(...)
    - save_checkpoint(...)
    - from_checkpoint(...)
* Full-sphere only (K = 12*nside^2), nested indexing.
* Use your existing geometric pyramid operators:
    - SphereDownGeo
    - SphereUpGeo
  so you can compare apples-to-apples with the convolutional model.

Implementation notes
--------------------
We implement a lightweight multi-head GAT layer without PyG/torch_scatter.
It relies on torch.scatter_reduce_ / scatter_add_ which are available in
modern PyTorch.

Attention is computed on the directed edge list (src -> dst). For the HEALPix
graph we build a symmetric edge list (both directions) and optionally include
self-loops.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import healpy as hp


# -----------------------------------------------------------------------------
# Optional local imports (package vs notebook usage)
# -----------------------------------------------------------------------------
try:
    # Package-style
    from .SphereDownGeo import SphereDownGeo
    from .SphereUpGeo import SphereUpGeo
except Exception:
    # Notebook / flat PYTHONPATH usage
    from SphereDownGeo import SphereDownGeo
    from SphereUpGeo import SphereUpGeo


# -----------------------------------------------------------------------------
# HEALPix graph utilities
# -----------------------------------------------------------------------------

def build_healpix_edge_index(
    nside: int,
    *,
    nest: bool = True,
    include_self: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a symmetric directed edge list for the full-sphere HEALPix graph.

    Parameters
    ----------
    nside : int
        HEALPix resolution.
    nest : bool
        Use nested indexing.
    include_self : bool
        Add self-loops (i -> i). This usually stabilizes training.

    Returns
    -------
    src, dst : np.ndarray
        1D int64 arrays of length E.
        Each edge is src[e] -> dst[e].

    Notes
    -----
    healpy.get_all_neighbours returns up to 8 neighbours; at the poles it may
    return -1 entries. We discard invalid neighbours.
    """
    nside = int(nside)
    N = 12 * nside * nside
    pix = np.arange(N, dtype=np.int64)

    # neigh: (8, N)
    neigh = hp.get_all_neighbours(nside, pix, nest=nest)

    # Build edges i -> j for each valid neighbour
    src_list = []
    dst_list = []
    for k in range(neigh.shape[0]):
        nb = neigh[k]
        m = nb >= 0
        src_list.append(pix[m])
        dst_list.append(nb[m].astype(np.int64))

    src = np.concatenate(src_list, axis=0)
    dst = np.concatenate(dst_list, axis=0)

    # Make symmetric (undirected graph encoded as 2 directed sets)
    src2 = np.concatenate([src, dst], axis=0)
    dst2 = np.concatenate([dst, src], axis=0)

    if include_self:
        self_edges = np.arange(N, dtype=np.int64)
        src2 = np.concatenate([src2, self_edges], axis=0)
        dst2 = np.concatenate([dst2, self_edges], axis=0)

    # Remove duplicates (important when we add symmetry + self loops)
    # We do this in numpy for determinism.
    edges = np.stack([src2, dst2], axis=1)
    edges = np.unique(edges, axis=0)
    src_u = edges[:, 0]
    dst_u = edges[:, 1]
    return src_u.astype(np.int64), dst_u.astype(np.int64)


def _choose_divisor_leq(n: int, max_div: int) -> int:
    """Largest divisor of n that is <= max_div (>=1)."""
    max_div = max(1, int(max_div))
    for d in range(min(n, max_div), 0, -1):
        if n % d == 0:
            return d
    return 1


# -----------------------------------------------------------------------------
# A lightweight multi-head GAT layer (no torch_geometric)
# -----------------------------------------------------------------------------

class HealpixGATConv(nn.Module):
    """Graph Attention layer on a fixed HEALPix edge list.

    Input/Output shapes
    -------------------
    x : [B, C_in, N]
    y : [B, C_out, N]

    Parameters
    ----------
    in_channels, out_channels : int
        Channel sizes.
    src, dst : torch.LongTensor
        Edge list buffers (E,).
        Each edge is src[e] -> dst[e].
    heads : int
        Number of attention heads.
    concat : bool
        If True, concatenate heads in channels.
        If False, average heads (keeps out_channels unchanged).
    dropout : float
        Dropout applied on attention coefficients.
    negative_slope : float
        LeakyReLU slope for attention logits.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        *,
        heads: int = 4,
        concat: bool = True,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        bias: bool = True,
    ):
        super().__init__()

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.concat = bool(concat)
        self.dropout = float(dropout)
        self.negative_slope = float(negative_slope)

        # Make heads compatible with out_channels if we concatenate.
        if self.concat:
            self.heads = _choose_divisor_leq(self.out_channels, heads)
            self.head_dim = self.out_channels // self.heads
            proj_out = self.heads * self.head_dim
            assert proj_out == self.out_channels
        else:
            self.heads = int(heads)
            self.head_dim = self.out_channels

        # Fixed graph structure
        self.register_buffer("src", src.long())
        self.register_buffer("dst", dst.long())

        # Per-head linear projection: W[h] : C_in -> head_dim
        self.W = nn.Parameter(torch.empty(self.heads, self.in_channels, self.head_dim))

        # Attention vectors a_src[h], a_dst[h] in R^{head_dim}
        self.a_src = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(self.heads, self.head_dim))

        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier init is standard for GAT
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(-1))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(-1))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply GAT.

        x: [B, C_in, N]
        returns: [B, C_out, N]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x [B,C,N], got {tuple(x.shape)}")
        B, C_in, N = x.shape
        if C_in != self.in_channels:
            raise ValueError(f"Expected C_in={self.in_channels}, got {C_in}")

        # Move channels-last for easier einsum
        x_bnC = x.permute(0, 2, 1).contiguous()  # [B, N, C_in]

        # Project: Wh = X @ W per head
        # Wh: [B, H, N, D]
        Wh = torch.einsum("bnc,hcd->bhnd", x_bnC, self.W)

        src = self.src
        dst = self.dst
        E = src.numel()

        # Gather per-edge features
        Wh_src = Wh[:, :, src, :]  # [B, H, E, D]
        Wh_dst = Wh[:, :, dst, :]  # [B, H, E, D]

        # Attention logits e_ij = LeakyReLU(a_s^T Wh_i + a_d^T Wh_j)
        e = (
            (Wh_src * self.a_src[None, :, None, :]).sum(-1)
            + (Wh_dst * self.a_dst[None, :, None, :]).sum(-1)
        )  # [B, H, E]
        e = F.leaky_relu(e, negative_slope=self.negative_slope)

        # Softmax over incoming edges for each dst node (per head, per batch)
        # We flatten (B,H) -> BH to reuse scatter ops.
        BH = B * self.heads
        e_flat = e.reshape(BH, E)  # [BH, E]
        dst_flat = dst.view(1, E).expand(BH, E)  # [BH, E]

        # max over edges per dst for numerical stability
        neg_inf = torch.finfo(e_flat.dtype).min
        max_per_dst = torch.full((BH, N), neg_inf, device=x.device, dtype=e_flat.dtype)
        max_per_dst.scatter_reduce_(
            dim=1,
            index=dst_flat,
            src=e_flat,
            reduce="amax",
            include_self=True,
        )

        e_norm = e_flat - max_per_dst.gather(1, dst_flat)
        exp_e = torch.exp(e_norm)

        # sum exp over dst
        sum_exp = torch.zeros((BH, N), device=x.device, dtype=e_flat.dtype)
        sum_exp.scatter_add_(dim=1, index=dst_flat, src=exp_e)

        alpha = exp_e / (sum_exp.gather(1, dst_flat) + 1e-12)  # [BH, E]

        if self.training and self.dropout > 0:
            alpha = F.dropout(alpha, p=self.dropout, inplace=False)

        # Weighted aggregation: out[dst] += alpha * Wh_src
        Wh_src_flat = Wh_src.reshape(BH, E, self.head_dim)  # [BH, E, D]
        out = torch.zeros((BH, N, self.head_dim), device=x.device, dtype=x.dtype)

        idx = dst_flat.unsqueeze(-1).expand(BH, E, self.head_dim)
        out.scatter_add_(dim=1, index=idx, src=alpha.unsqueeze(-1) * Wh_src_flat)

        # Reshape back: [B, H, N, D]
        out = out.view(B, self.heads, N, self.head_dim)

        if self.concat:
            # [B, N, H*D] == [B, N, C_out]
            out = out.permute(0, 2, 1, 3).contiguous().view(B, N, self.out_channels)
        else:
            # Average heads -> [B, N, C_out]
            out = out.mean(dim=1)

        out = out.permute(0, 2, 1).contiguous()  # [B, C_out, N]
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)
        return out


class DoubleGATBlock(nn.Module):
    """U-Net-style "double conv" block, but with GAT layers.

    (GAT -> Norm -> ReLU) x2
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        *,
        heads: int = 4,
        groups: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.gat1 = HealpixGATConv(
            in_channels,
            out_channels,
            src,
            dst,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.gat2 = HealpixGATConv(
            out_channels,
            out_channels,
            src,
            dst,
            heads=heads,
            concat=True,
            dropout=dropout,
        )

        # GroupNorm is stable for [B,C,N] tensors
        gn_groups = min(int(groups), int(out_channels))
        while out_channels % gn_groups != 0 and gn_groups > 1:
            gn_groups //= 2
        if gn_groups < 1:
            gn_groups = 1
        self.norm1 = nn.GroupNorm(gn_groups, out_channels)
        self.norm2 = nn.GroupNorm(gn_groups, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gat1(x)
        x = self.norm1(x)
        x = F.relu(x, inplace=True)
        x = self.gat2(x)
        x = self.norm2(x)
        x = F.relu(x, inplace=True)
        return x


# -----------------------------------------------------------------------------
# UNet model (same high-level API as your spherical-conv U-Net)
# -----------------------------------------------------------------------------

class UNetSST_HealpixGAT(nn.Module):
    """Graph-Attention U-Net for SST anomaly forecasting on HEALPix.

    The input/output conventions are identical to UNetSST_HealpixGeo.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        feature_channels: List[int],
        base_cell_ids,
        nside: int,
        *,
        vars_per_t: int = 7,
        time_steps: int = 12,
        down_mode: str = "smooth",  # forwarded to SphereDownGeo
        residual_clip: float = 4.0,
        tau: float = 4.0,
        gate_scale: float = 0.5,
        gat_heads: int = 4,
        gat_dropout: float = 0.0,
        groups: int = 4,
        device=None,
        nest: bool = True,
    ):
        super().__init__()

        assert len(feature_channels) >= 1
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.feature_channels = list(map(int, feature_channels))
        self.vars_per_t = int(vars_per_t)
        self.time_steps = int(time_steps)
        self.down_mode = str(down_mode)
        self.residual_clip = float(residual_clip)
        self.tau = float(tau)
        self.gate_scale = float(gate_scale)
        self.gat_heads = int(gat_heads)
        self.gat_dropout = float(gat_dropout)
        self.groups = int(groups)
        self.nest = bool(nest)

        expected_ci = self.time_steps * self.vars_per_t + 1
        if self.in_channels != expected_ci:
            print(
                f"[WARN] in_channels={self.in_channels} != time_steps*vars_per_t+1={expected_ci}. "
                "Make sure your encoding matches your data pipeline."
            )

        # SST is assumed to be the last variable within each time-step block
        self.sst_index = self.vars_per_t - 1

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)

        # Full sphere only
        self.base_nside = int(nside)
        N_base = 12 * self.base_nside * self.base_nside
        base_cell_ids = np.asarray(base_cell_ids, dtype=np.int64).reshape(-1)
        if base_cell_ids.size != N_base:
            raise ValueError(
                f"UNetSST_HealpixGAT currently supports full-sphere only: "
                f"len(base_cell_ids)={base_cell_ids.size}, expected {N_base}."
            )
        self.base_cell_ids = np.arange(N_base, dtype=np.int64)

        # nside pyramid
        self.nside_levels = [self.base_nside]
        tmp = self.base_nside
        for _ in range(len(self.feature_channels) - 1):
            tmp //= 2
            if tmp < 1:
                raise ValueError("Too many UNet levels for given nside")
            self.nside_levels.append(tmp)

        # Precompute edges per nside level (CPU numpy -> buffers later)
        self._edges_src: List[torch.Tensor] = []
        self._edges_dst: List[torch.Tensor] = []
        for ns in self.nside_levels:
            src_np, dst_np = build_healpix_edge_index(ns, nest=self.nest, include_self=True)
            self._edges_src.append(torch.as_tensor(src_np, dtype=torch.long))
            self._edges_dst.append(torch.as_tensor(dst_np, dtype=torch.long))

        # Down/Up operators
        self.down_ops = nn.ModuleList(
            [SphereDownGeo(nside_in=ns, mode=self.down_mode, device=self.device) for ns in self.nside_levels[:-1]]
        )
        self.up_ops = nn.ModuleList(
            [SphereUpGeo(nside_out=ns, device=self.device) for ns in reversed(self.nside_levels[1:])]
        )

        # Encoder blocks
        self.enc_blocks = nn.ModuleList()
        # level 0: C_in -> f0
        self.enc_blocks.append(
            DoubleGATBlock(
                self.in_channels,
                self.feature_channels[0],
                self._edges_src[0],
                self._edges_dst[0],
                heads=self.gat_heads,
                groups=self.groups,
                dropout=self.gat_dropout,
            )
        )
        # subsequent: f[i] -> f[i+1]
        for i in range(len(self.feature_channels) - 1):
            self.enc_blocks.append(
                DoubleGATBlock(
                    self.feature_channels[i],
                    self.feature_channels[i + 1],
                    self._edges_src[i + 1],
                    self._edges_dst[i + 1],
                    heads=self.gat_heads,
                    groups=self.groups,
                    dropout=self.gat_dropout,
                )
            )

        # Decoder blocks (after concatenation)
        self.dec_blocks = nn.ModuleList()
        # when decoding from level i to i-1: concat(f_i_up + f_{i-1}_skip) -> f_{i-1}
        for i in range(len(self.feature_channels) - 1, 0, -1):
            in_ch = self.feature_channels[i] + self.feature_channels[i - 1]
            out_ch = self.feature_channels[i - 1]
            level_edges_idx = i - 1
            self.dec_blocks.append(
                DoubleGATBlock(
                    in_ch,
                    out_ch,
                    self._edges_src[level_edges_idx],
                    self._edges_dst[level_edges_idx],
                    heads=self.gat_heads,
                    groups=self.groups,
                    dropout=self.gat_dropout,
                )
            )

        # Final projection at base resolution
        self.out_conv = nn.Conv1d(self.feature_channels[0], self.out_channels, kernel_size=1)

        self.to(self.device)

    # -------------------------- losses / helpers --------------------------

    def temporal_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Weighted multi-horizon MSE (same as your other models)."""
        B, T_out, K = y_pred.shape
        if y_true.shape != (B, T_out, K):
            raise ValueError("y_pred and y_true must have the same shape")

        err = (y_pred - y_true).pow(2)
        k = torch.arange(T_out, device=y_pred.device, dtype=torch.float32)
        w = torch.exp(-k / self.tau).view(1, T_out, 1)
        return (w * err).mean()

    # ------------------------------ forward ------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim() != 3:
            raise ValueError(f"Expected x [B,C,K], got {tuple(x.shape)}")
        B, C, K = x.shape

        N_base = 12 * self.base_nside * self.base_nside
        if K != N_base:
            raise ValueError(
                f"UNetSST_HealpixGAT expects full-sphere K={N_base}, got K={K}."
            )

        # Residual forecast reference: last SST
        dem = x[:, -1:, :]
        phys = x[:, :-1, :]
        T = self.time_steps
        V = self.vars_per_t
        if phys.shape[1] != T * V:
            raise ValueError(
                f"Expected phys channels={T*V}, got {phys.shape[1]} (check encoding)"
            )
        phys_4d = phys.view(B, T, V, K)
        last_sst = phys_4d[:, -1, self.sst_index, :].unsqueeze(1)  # [B,1,K]

        # Encoder
        enc_feats: List[torch.Tensor] = []
        feat = x
        feat = self.enc_blocks[0](feat)
        enc_feats.append(feat)

        for level in range(len(self.feature_channels) - 1):
            feat, _ = self.down_ops[level](feat)
            feat = self.enc_blocks[level + 1](feat)
            enc_feats.append(feat)

        # Decoder
        x_dec = enc_feats[-1]
        up_level = 0
        for enc_level in range(len(self.feature_channels) - 2, -1, -1):
            x_up, _ = self.up_ops[up_level](x_dec)
            skip = enc_feats[enc_level]
            x_cat = torch.cat([x_up, skip], dim=1)
            x_dec = self.dec_blocks[up_level](x_cat)
            up_level += 1

        # Projection to residuals
        residuals = self.out_conv(x_dec)
        residuals = torch.clamp(residuals, -self.residual_clip, self.residual_clip)
        residuals = self.gate_scale * residuals

        # Cumulative update
        outputs = []
        current = last_sst
        for k in range(self.out_channels):
            current = current + residuals[:, k : k + 1, :]
            outputs.append(current)
        return torch.cat(outputs, dim=1)

    # ------------------------------ training ------------------------------

    def fit(
        self,
        x_train,
        y_train,
        x_val=None,
        y_val=None,
        n_epoch: int = 100,
        batch_size: int = 16,
        lr: float = 1e-3,
        optimizer: str = "ADAM",
        view_epoch: int = 10,
        save_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Simple training loop.

        If save_path is provided, a checkpoint is saved at the end of each epoch
        (so you always keep the latest model + the loss history).
        """
        if not torch.is_tensor(x_train):
            x_train = torch.from_numpy(x_train)
        if not torch.is_tensor(y_train):
            y_train = torch.from_numpy(y_train)
        x_train = x_train.float().to(self.device)
        y_train = y_train.float().to(self.device)

        if x_val is not None and y_val is not None:
            if not torch.is_tensor(x_val):
                x_val = torch.from_numpy(x_val)
            if not torch.is_tensor(y_val):
                y_val = torch.from_numpy(y_val)
            x_val = x_val.float().to(self.device)
            y_val = y_val.float().to(self.device)

        N = x_train.shape[0]

        opt_name = optimizer.upper()
        if opt_name == "ADAM":
            opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
        elif opt_name == "LBFGS":
            opt = torch.optim.LBFGS(self.parameters(), lr=lr, max_iter=20, history_size=10)
        else:
            raise ValueError("optimizer must be 'ADAM' or 'LBFGS'.")

        history: Dict[str, Any] = {"train_loss": [], "val_loss": []}

        for epoch in range(1, n_epoch + 1):
            self.train()

            if opt_name == "ADAM":
                perm = torch.randperm(N, device=self.device)
                epoch_loss = 0.0
                n_batch = 0
                for i in range(0, N, batch_size):
                    idx = perm[i : i + batch_size]
                    xb = x_train[idx]
                    yb = y_train[idx]

                    opt.zero_grad(set_to_none=True)
                    y_pred = self(xb)
                    loss = self.temporal_loss(y_pred, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                    opt.step()

                    epoch_loss += float(loss.item())
                    n_batch += 1
                train_loss = epoch_loss / max(n_batch, 1)
            else:
                def closure():
                    opt.zero_grad(set_to_none=True)
                    y_pred = self(x_train)
                    loss = self.temporal_loss(y_pred, y_train)
                    loss.backward()
                    return loss

                loss = opt.step(closure)
                train_loss = float(loss.item())

            val_loss = None
            if x_val is not None and y_val is not None:
                self.eval()
                with torch.no_grad():
                    Nv = x_val.shape[0]
                    if Nv <= batch_size or opt_name == "LBFGS":
                        y_pred_val = self(x_val)
                        val_loss = float(self.temporal_loss(y_pred_val, y_val).item())
                    else:
                        acc = 0.0
                        nb = 0
                        for i in range(0, Nv, batch_size):
                            xb = x_val[i : i + batch_size]
                            yb = y_val[i : i + batch_size]
                            y_pred_val = self(xb)
                            acc += float(self.temporal_loss(y_pred_val, yb).item())
                            nb += 1
                        val_loss = acc / max(nb, 1)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch:
                if val_loss is None:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}")
                else:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

            if save_path is not None:
                self.save_checkpoint(
                    save_path,
                    history=history,
                    optimizer=opt,
                    epoch=epoch,
                    extra={"note": "auto-saved during fit"},
                    save_json_sidecar=True,
                )

        return history

    def predict(self, x_valid, batch_size: int = 16) -> torch.Tensor:
        """Batched inference. Returns CPU tensor [N, out_channels, K]."""
        if not torch.is_tensor(x_valid):
            x_valid = torch.from_numpy(x_valid)
        x_valid = x_valid.float()

        self.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, x_valid.shape[0], batch_size):
                xb = x_valid[i : i + batch_size].to(self.device)
                yb = self(xb)
                preds.append(yb.cpu())
        return torch.cat(preds, dim=0)

    # ------------------------------ I/O utils ------------------------------

    def get_hparams(self) -> Dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "feature_channels": self.feature_channels,
            "nside": self.base_nside,
            "vars_per_t": self.vars_per_t,
            "time_steps": self.time_steps,
            "down_mode": self.down_mode,
            "residual_clip": self.residual_clip,
            "tau": self.tau,
            "gate_scale": self.gate_scale,
            "gat_heads": self.gat_heads,
            "gat_dropout": self.gat_dropout,
            "groups": self.groups,
            "nest": self.nest,
        }

    def parameter_table(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": int(total), "trainable_params": int(trainable)}

    @staticmethod
    def _json_safe(obj):
        if obj is None:
            return None
        if isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, (list, tuple)):
            return [UNetSST_HealpixGAT._json_safe(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): UNetSST_HealpixGAT._json_safe(v) for k, v in obj.items()}
        return str(obj)

    def save_checkpoint(
        self,
        path: str,
        *,
        history: Optional[Dict[str, Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
        save_json_sidecar: bool = True,
    ) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        model_state_cpu = {k: v.detach().cpu() for k, v in self.state_dict().items()}

        ckpt = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_class": self.__class__.__name__,
            "hparams": self.get_hparams(),
            "model_state": model_state_cpu,
            "epoch": epoch,
            "history": history,
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "param_report": self.parameter_table(),
            "versions": {"torch": torch.__version__, "numpy": np.__version__},
            "rng_state": {
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "extra": extra or {},
        }

        torch.save(ckpt, path)

        if save_json_sidecar:
            meta = {
                "timestamp": ckpt["timestamp"],
                "model_class": ckpt["model_class"],
                "epoch": ckpt["epoch"],
                "hparams": ckpt["hparams"],
                "param_report": ckpt["param_report"],
                "history": ckpt["history"],
                "versions": ckpt["versions"],
                "extra": ckpt["extra"],
            }
            json_path = os.path.splitext(path)[0] + ".json"
            with open(json_path, "w") as f:
                json.dump(self._json_safe(meta), f, indent=2)

        return path

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        *,
        device: Optional[torch.device] = None,
        map_location: Optional[str] = "cpu",
        strict: bool = True,
    ) -> Tuple["UNetSST_HealpixGAT", Dict[str, Any]]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        h = ckpt["hparams"].copy()

        nside = int(h["nside"])
        base_cell_ids = np.arange(12 * nside * nside, dtype=np.int64)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = cls(
            in_channels=h["in_channels"],
            out_channels=h["out_channels"],
            feature_channels=h["feature_channels"],
            base_cell_ids=base_cell_ids,
            nside=nside,
            vars_per_t=h.get("vars_per_t", 7),
            time_steps=h.get("time_steps", 12),
            down_mode=h.get("down_mode", "smooth"),
            residual_clip=h.get("residual_clip", 4.0),
            tau=h.get("tau", 4.0),
            gate_scale=h.get("gate_scale", 0.5),
            gat_heads=h.get("gat_heads", 4),
            gat_dropout=h.get("gat_dropout", 0.0),
            groups=h.get("groups", 4),
            nest=h.get("nest", True),
            device=device,
        )

        model.load_state_dict(ckpt["model_state"], strict=strict)
        model.to(device)
        return model, ckpt
