# UNetSST_HealpixGCN.py
# ================================================================
# U-Graph Convolutional Network (U-GCN) on HEALPix
#
# - Same external API as UNetSST_HealpixGeo:
#     __init__(...), forward(x), fit(...), predict(...),
#     save_checkpoint(...), from_checkpoint(...)
#
# - Multi-scale geometry is still handled by SphereDownGeo / SphereUpGeo.
# - At each scale, spatial mixing is done by a GCN layer:
#       X' = sigma( A_hat X W )
#   where A_hat is the symmetrically-normalized adjacency (with self loops)
#   of the HEALPix pixel graph at the given NSIDE.
#
# Notes:
# - This implementation assumes FULL-SPHERE nested indexing: pixels are [0..12*nside^2-1].
# - healpy.get_all_neighbours gives up to 8 neighbors (some can be -1 at boundaries).
# - We build an undirected adjacency + self loops.
# ================================================================

import os
import json
import time
import random
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import healpy as hp

from SphereDownGeo import SphereDownGeo
from SphereUpGeo import SphereUpGeo


# ---------------------------------------------------------------
# Utilities: build HEALPix adjacency (symmetric normalized)
# ---------------------------------------------------------------
def build_healpix_adjacency(
    nside: int,
    nest: bool = True,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build the sparse matrix A_hat = D^{-1/2} (A + I) D^{-1/2}
    for the HEALPix neighbor graph at a given NSIDE.

    Returns
    -------
    A_hat : torch.sparse_coo_tensor of shape [N, N], where N = 12*nside^2

    Implementation details
    ----------------------
    - We create edges (i -> j) for each valid neighbor, and also (j -> i).
    - We add self-loops (i -> i).
    - All edges initially have weight 1.
    - We then apply symmetric normalization with degrees computed on (A+I).
    """
    nside = int(nside)
    N = 12 * nside * nside

    # healpy returns array of shape [8, N] with neighbours or -1
    neigh = hp.get_all_neighbours(nside, np.arange(N), nest=nest)  # [8, N]
    neigh = np.asarray(neigh, dtype=np.int64)

    rows = []
    cols = []

    # Directed edges i -> neigh_k(i)
    src = np.arange(N, dtype=np.int64)
    for k in range(neigh.shape[0]):
        dst = neigh[k]
        m = dst >= 0
        rows.append(src[m])
        cols.append(dst[m])

    # Stack edges
    rows = np.concatenate(rows, axis=0)
    cols = np.concatenate(cols, axis=0)

    # Make graph undirected: add reversed edges
    rows_und = np.concatenate([rows, cols], axis=0)
    cols_und = np.concatenate([cols, rows], axis=0)

    # Add self loops
    self_idx = np.arange(N, dtype=np.int64)
    rows_all = np.concatenate([rows_und, self_idx], axis=0)
    cols_all = np.concatenate([cols_und, self_idx], axis=0)

    # Build COO with unit weights
    indices = torch.as_tensor(
        np.stack([rows_all, cols_all], axis=0),
        device=device,
        dtype=torch.long,
    )
    values = torch.ones(indices.shape[1], device=device, dtype=dtype)

    A = torch.sparse_coo_tensor(indices, values, size=(N, N), device=device, dtype=dtype).coalesce()

    # Degree: deg[i] = sum_j A[i,j]
    # We can compute deg from sparse indices/values
    idx = A.indices()
    val = A.values()
    deg = torch.zeros(N, device=device, dtype=dtype)
    deg.index_add_(0, idx[0], val)

    # Symmetric normalization: val_ij <- val_ij / sqrt(deg_i * deg_j)
    di = deg[idx[0]].clamp_min(1e-12)
    dj = deg[idx[1]].clamp_min(1e-12)
    val_norm = val / torch.sqrt(di * dj)

    A_hat = torch.sparse_coo_tensor(idx, val_norm, size=(N, N), device=device, dtype=dtype).coalesce()
    return A_hat


# ---------------------------------------------------------------
# Core GCN operator (diffusion + channel mixing)
# ---------------------------------------------------------------
class HealpixGraphConv(nn.Module):
    """
    A single GCN layer on HEALPix:

        X_out = Conv1x1( A_hat @ X_in )

    with input X_in shaped [B, C_in, N] and output [B, C_out, N].

    We store A_hat as sparse buffers (indices/values) so that:
    - it moves correctly with .to(device)
    - we can rebuild it with the right dtype at runtime
    """

    def __init__(
        self,
        A_hat: torch.Tensor,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
    ):
        super().__init__()
        assert A_hat.is_sparse, "A_hat must be a sparse COO tensor"

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        # Store sparse structure as buffers
        A_hat = A_hat.coalesce()
        self.register_buffer("A_idx", A_hat.indices())
        self.register_buffer("A_val", A_hat.values())
        self.A_size = A_hat.size()

        # Channel mixing after diffusion (equivalent to W in GCN)
        self.lin = nn.Conv1d(self.in_channels, self.out_channels, kernel_size=1, bias=bias)

    def _get_A(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.sparse_coo_tensor(
            self.A_idx.to(device),
            self.A_val.to(device=device, dtype=dtype),
            size=self.A_size,
            device=device,
            dtype=dtype,
        ).coalesce()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, C_in, N]
        """
        B, C, N = x.shape
        assert C == self.in_channels, f"Expected C_in={self.in_channels}, got {C}"
        assert N == self.A_size[0], f"Adjacency built for N={self.A_size[0]}, got N={N}"

        A = self._get_A(x.device, x.dtype)

        # Diffusion on the last dimension:
        # For each (b,c): y[b,c,:] = A @ x[b,c,:]
        x_bc = x.reshape(B * C, N).T  # [N, B*C]
        y_bc = torch.sparse.mm(A, x_bc)  # [N, B*C]
        y = y_bc.T.reshape(B, C, N)  # [B, C, N]

        # Channel mixing
        y = self.lin(y)  # [B, C_out, N]
        return y


class GraphDoubleConv(nn.Module):
    """
    Two GCN layers with normalization and ReLU, U-Net style:

        GraphConv -> GroupNorm -> ReLU -> GraphConv -> GroupNorm -> ReLU
    """

    def __init__(
        self,
        A_hat: torch.Tensor,
        in_channels: int,
        out_channels: int,
        groups: int = 4,
    ):
        super().__init__()

        self.gc1 = HealpixGraphConv(A_hat, in_channels, out_channels, bias=True)
        self.gc2 = HealpixGraphConv(A_hat, out_channels, out_channels, bias=True)

        # Choose GroupNorm groups that divide out_channels
        gn_groups = min(int(groups), int(out_channels))
        while gn_groups > 1 and (out_channels % gn_groups != 0):
            gn_groups //= 2
        if gn_groups < 1:
            gn_groups = 1

        self.norm1 = nn.GroupNorm(gn_groups, out_channels)
        self.norm2 = nn.GroupNorm(gn_groups, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gc1(x)
        x = self.norm1(x)
        x = F.relu(x, inplace=True)

        x = self.gc2(x)
        x = self.norm2(x)
        x = F.relu(x, inplace=True)
        return x


# ---------------------------------------------------------------
# U-GCN model for SST anomaly forecasting
# ---------------------------------------------------------------
class UNetSST_HealpixGCN(nn.Module):
    """
    U-GCN on HEALPix, matching the external behavior of UNetSST_HealpixGeo.

    Differences vs spherical-convolution U-Net
    -----------------------------------------
    - Spatial mixing at each scale uses a graph adjacency A_hat (HEALPix neighbors)
      rather than a spherical kernel.
    - Down/Up are still handled by SphereDownGeo / SphereUpGeo for multi-resolution.

    Input:
        x : [B, C_in, K]  with K = 12*nside^2 (full sphere)
    Output:
        y_pred : [B, out_channels, K]
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        feature_channels,
        base_cell_ids,
        nside,
        *,
        vars_per_t=7,
        time_steps=12,
        down_mode="smooth",
        residual_clip=4.0,
        tau=4.0,
        gate_scale=0.5,
        weight_norm="l1",
        device=None,
    ):
        super().__init__()

        assert len(feature_channels) >= 1, "feature_channels must have at least one level."

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.feature_channels = list(feature_channels)
        self.vars_per_t = int(vars_per_t)
        self.time_steps = int(time_steps)
        self.down_mode = str(down_mode)
        self.residual_clip = float(residual_clip)
        self.tau = float(tau)
        self.gate_scale = float(gate_scale)
        self.weight_norm = str(weight_norm)

        expected_ci = self.time_steps * self.vars_per_t + 1
        if self.in_channels != expected_ci:
            print(
                f"[WARN] in_channels={self.in_channels} != time_steps*vars_per_t+1={expected_ci}. "
                f"Make sure your encoding matches the expected layout."
            )

        # SST assumed last in vars_per_t block
        self.sst_index = self.vars_per_t - 1

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Full-sphere only (same assumption as your U-Net)
        self.base_nside = int(nside)
        N_base = 12 * self.base_nside * self.base_nside

        if torch.is_tensor(base_cell_ids):
            base_cell_ids = base_cell_ids.detach().cpu().numpy()
        base_cell_ids = np.asarray(base_cell_ids, dtype=np.int64).reshape(-1)
        if base_cell_ids.size != N_base:
            raise ValueError(
                f"UNetSST_HealpixGCN currently supports full-sphere only.\n"
                f"Got len(base_cell_ids)={base_cell_ids.size}, expected {N_base}."
            )
        self.base_cell_ids = np.arange(N_base, dtype=np.int64)

        # Build nside pyramid (same logic)
        self.nside_levels = [self.base_nside]
        tmp_nside = self.base_nside
        for _ in range(len(self.feature_channels) - 1):
            tmp_nside //= 2
            if tmp_nside < 1:
                raise ValueError("Too many levels in feature_channels for given nside.")
            self.nside_levels.append(tmp_nside)

        # Down/Up operators (reuse your proven geometry operators)
        self.down_ops = nn.ModuleList()
        for nl in self.nside_levels[:-1]:
            self.down_ops.append(
                SphereDownGeo(
                    nside_in=nl,
                    mode=self.down_mode,
                    device=self.device,
                    weight_norm=self.weight_norm,
                )
            )

        self.up_ops = nn.ModuleList()
        for nl in reversed(self.nside_levels[1:]):
            self.up_ops.append(
                SphereUpGeo(
                    nside_out=nl,
                    device=self.device,
                    weight_norm=self.weight_norm,
                )
            )

        # Prebuild adjacency per level (important: each level has different N)
        # We build on the target device for speed.
        self.A_levels: List[torch.Tensor] = []
        for nl in self.nside_levels:
            A = build_healpix_adjacency(nl, nest=True, device=self.device, dtype=torch.float32)
            self.A_levels.append(A)

        # Encoder convs (GCN blocks)
        self.enc_convs = nn.ModuleList()
        self.enc_convs.append(
            GraphDoubleConv(self.A_levels[0], self.in_channels, self.feature_channels[0], groups=4)
        )
        for i in range(len(self.feature_channels) - 1):
            # Note: at level i+1 adjacency is A_levels[i+1]
            self.enc_convs.append(
                GraphDoubleConv(self.A_levels[i + 1], self.feature_channels[i], self.feature_channels[i + 1], groups=4)
            )

        # Decoder convs (GCN blocks on concatenated features)
        self.dec_convs = nn.ModuleList()
        L = len(self.feature_channels) - 1
        for i in range(L, 0, -1):
            # Decoder step output resolution is nside_levels[i-1] -> adjacency A_levels[i-1]
            A_dec = self.A_levels[i - 1]
            in_ch = self.feature_channels[i] + self.feature_channels[i - 1]
            out_ch = self.feature_channels[i - 1]
            self.dec_convs.append(GraphDoubleConv(A_dec, in_ch, out_ch, groups=4))

        # Final projection to forecast residuals
        self.out_conv = nn.Conv1d(self.feature_channels[0], self.out_channels, kernel_size=1)

        self.to(self.device)

    # ------------------------------
    # Loss (same as your U-Net)
    # ------------------------------
    def temporal_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        B, T_out, K = y_pred.shape
        assert y_true.shape == (B, T_out, K)
        err = (y_pred - y_true).pow(2)

        k = torch.arange(T_out, device=y_pred.device, dtype=torch.float32)
        w = torch.exp(-k / self.tau).view(1, T_out, 1)
        return (w * err).mean()

    # ------------------------------
    # Forward
    # ------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        B, C, K = x.shape

        N_base = 12 * self.base_nside * self.base_nside
        assert K == N_base, f"Expected K={N_base}, got K={K}"

        # Extract last SST (residual forecasting scheme)
        phys = x[:, :-1, :]
        T = self.time_steps
        V = self.vars_per_t
        if phys.shape[1] != T * V:
            raise ValueError(f"Expected {T*V} physical channels, got {phys.shape[1]}")

        phys_4d = phys.view(B, T, V, K)
        last_sst = phys_4d[:, -1, self.sst_index, :].unsqueeze(1)  # [B,1,K]

        feat = x  # [B, C_in, K]

        # Encoder
        enc_feats = []
        feat = self.enc_convs[0](feat)
        enc_feats.append(feat)

        for level in range(len(self.feature_channels) - 1):
            feat, _ = self.down_ops[level](feat)
            feat = self.enc_convs[level + 1](feat)
            enc_feats.append(feat)

        # Decoder
        x_dec = enc_feats[-1]
        up_level = 0
        L = len(self.feature_channels) - 1

        for enc_level in range(L - 1, -1, -1):
            x_up, _ = self.up_ops[up_level](x_dec)
            skip = enc_feats[enc_level]
            x_cat = torch.cat([x_up, skip], dim=1)
            x_dec = self.dec_convs[up_level](x_cat)
            up_level += 1

        # Residual heads + cumulative update
        residuals = self.out_conv(x_dec)  # [B, out_channels, K]
        residuals = torch.clamp(residuals, -self.residual_clip, self.residual_clip)
        residuals = self.gate_scale * residuals

        current = last_sst
        outs = []
        for k in range(self.out_channels):
            current = current + residuals[:, k:k+1, :]
            outs.append(current)

        return torch.cat(outs, dim=1)

    # ------------------------------
    # fit / predict: compatible with your notebooks
    # ------------------------------
    def fit(
        self,
        x_train,
        y_train,
        x_val=None,
        y_val=None,
        n_epoch: int = 100,
        batch_size: int = 16,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        optimizer: str = "ADAM",
        view_epoch: int = 10,
    ):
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
            opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        elif opt_name == "LBFGS":
            opt = torch.optim.LBFGS(self.parameters(), lr=lr, max_iter=20, history_size=10)
        else:
            raise ValueError("optimizer must be 'ADAM' or 'LBFGS'.")

        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, n_epoch + 1):
            self.train()

            if opt_name == "ADAM":
                perm = torch.randperm(N, device=self.device)
                epoch_loss = 0.0
                n_batch = 0

                for i in range(0, N, batch_size):
                    idx = perm[i: i + batch_size]
                    xb = x_train[idx]
                    yb = y_train[idx]

                    opt.zero_grad()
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
                    opt.zero_grad()
                    y_pred = self(x_train)
                    loss = self.temporal_loss(y_pred, y_train)
                    loss.backward()
                    return loss

                loss = opt.step(closure)
                train_loss = float(loss.item())

            # Validation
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
                        n_b = 0
                        for i in range(0, Nv, batch_size):
                            xb = x_val[i: i + batch_size]
                            yb = y_val[i: i + batch_size]
                            y_pred_val = self(xb)
                            acc += float(self.temporal_loss(y_pred_val, yb).item())
                            n_b += 1
                        val_loss = acc / max(n_b, 1)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch:
                if val_loss is not None:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")
                else:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}")

        return history

    def predict(self, x_valid, batch_size: int = 16) -> torch.Tensor:
        if not torch.is_tensor(x_valid):
            x_valid = torch.from_numpy(x_valid)
        x_valid = x_valid.float()

        self.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, x_valid.shape[0], batch_size):
                xb = x_valid[i: i + batch_size].to(self.device)
                yb = self(xb)
                preds.append(yb.cpu())
        return torch.cat(preds, dim=0)

    # ------------------------------
    # Checkpoint helpers (same philosophy as your Healpix U-Net)
    # ------------------------------
    def get_hparams(self) -> Dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "feature_channels": list(self.feature_channels),
            "nside": int(self.base_nside),
            "vars_per_t": self.vars_per_t,
            "time_steps": self.time_steps,
            "down_mode": self.down_mode,
            "residual_clip": self.residual_clip,
            "tau": self.tau,
            "gate_scale": self.gate_scale,
            "weight_norm": self.weight_norm,
        }

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _json_safe(obj: Any) -> Any:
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
            return [UNetSST_HealpixGCN._json_safe(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): UNetSST_HealpixGCN._json_safe(v) for k, v in obj.items()}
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
                "history": ckpt["history"],
                "versions": ckpt["versions"],
                "extra": ckpt["extra"],
                "params": {"trainable": int(self.count_parameters(True)), "total": int(self.count_parameters(False))},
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
    ) -> Tuple["UNetSST_HealpixGCN", Dict[str, Any]]:
        # IMPORTANT: torch>=2.6 uses weights_only=True by default; we want full object.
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
            weight_norm=h.get("weight_norm", "l1"),
            device=device,
        )

        model.load_state_dict(ckpt["model_state"], strict=strict)
        model.to(device)
        return model, ckpt
