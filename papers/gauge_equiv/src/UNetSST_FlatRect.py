# ================================================================
#  UNetSST_FlatRect.py
#  Flat U-Net on an equirectangular grid:
#      H = 4 * nside
#      W = 8 * nside
#  Longitude periodic boundary only.
#
#  Includes conversion helpers:
#    - flatHW_to_healpixK : [B,C,H,W] -> [B,C,K] with lat-dependent weighting
#    - healpixK_to_flatHW_nearest : [B,C,K] -> [B,C,H,W] (fast nearest)
# ================================================================

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import healpy as hp
from typing import Any, Dict, Optional, Tuple, Union
import os
from Healpix2grid import HealpixNestToRingGrid, RingGridToHealpixNest

# ---------------------------------------------------------------------
# Longitude-periodic convolution (wrap in W only).
# We implement periodic padding manually then do a standard Conv2d.
# ---------------------------------------------------------------------
class PeriodicLonConv2d(nn.Module):
    """
    2D convolution with periodic boundary in longitude only (width dimension).

    - Along W (last dimension): circular padding
    - Along H (latitude): zero padding (or reflect if you prefer)

    This avoids discontinuity at the dateline (lon = +/-180) while keeping
    a "hard" boundary at poles/edges in latitude direction.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
        padding_lat: str = "zeros",  # "zeros" or "reflect"
    ):
        super().__init__()
        self.ks = int(kernel_size)
        self.pad = self.ks // 2
        self.padding_lat = padding_lat

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=self.ks, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        """
        p = self.pad
        if p == 0:
            return self.conv(x)

        # 1) periodic pad in longitude (W)
        # pad format for F.pad is (pad_left, pad_right, pad_top, pad_bottom)
        x = F.pad(x, (p, p, 0, 0), mode="circular")

        # 2) pad in latitude (H)
        if self.padding_lat == "reflect":
            x = F.pad(x, (0, 0, p, p), mode="reflect")
        else:
            x = F.pad(x, (0, 0, p, p), mode="constant", value=0.0)

        return self.conv(x)


# ---------------------------------------------------------------------
# Basic U-Net blocks (DoubleConv, Down, Up) built on PeriodicLonConv2d
# ---------------------------------------------------------------------
class DoubleConv2D(nn.Module):
    """
    Double convolution block:
        Conv -> Norm -> ReLU -> Conv -> Norm -> ReLU

    Uses PeriodicLonConv2d for longitude periodicity.
    GroupNorm is often more stable than BatchNorm for small batch sizes.
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, gn_groups: int = 8):
        super().__init__()
        # Choose a valid GN group count that divides out_ch
        g = min(gn_groups, out_ch)
        while g > 1 and (out_ch % g != 0):
            g //= 2
        if g < 1:
            g = 1

        self.net = nn.Sequential(
            PeriodicLonConv2d(in_ch, out_ch, kernel_size=kernel_size, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.ReLU(inplace=True),

            PeriodicLonConv2d(out_ch, out_ch, kernel_size=kernel_size, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """
    Down block:
        (pool) -> DoubleConv2D
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, pool_type: str = "max"):
        super().__init__()
        pool_type = pool_type.lower()
        if pool_type == "avg":
            self.pool = nn.AvgPool2d(2)
        else:
            self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv2D(in_ch, out_ch, kernel_size=kernel_size)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """
    Up block:
        upsample -> concat(skip) -> DoubleConv2D

    We keep the spatial sizes consistent by interpolating to skip's shape.
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.conv = DoubleConv2D(in_ch + skip_ch, out_ch, kernel_size=kernel_size)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

'''
# ---------------------------------------------------------------------
# Conversion helper: Flat [B,C,H,W] -> Healpix [B,C,K]
# with latitude-dependent weighting on bilinear weights.
#
# Idea:
# - Standard bilinear sampling uses 4 neighbors with weights w00,w01,w10,w11
# - On equirectangular grid, pixel area ~ cos(latitude)
# - We multiply each bilinear weight by cos(lat_of_that_neighbor) and renormalize
#   => reduces the over-weighting of high-latitude pixels when mapping to equal-area HEALPix
# ---------------------------------------------------------------------
_FLAT2HP_CACHE = {}

def flatHW_to_healpixK(
    x: torch.Tensor,
    *,
    nest: bool = True,
    eps: float = 1e-12
) -> torch.Tensor:
    """
    Convert equirectangular grid to HEALPix (nested) by sampling values at
    HEALPix pixel centers.

    Input
    -----
    x : [B,C,H,W] where:
        H = 4*nside-1
        W = 4*nside     (recommended for your comparison)
        (works with other W too, but your project targets W=6*nside)
    Output
    ------
    y : [B,C,K] with K = 12*nside^2

    Latitude-dependent weighting:
    - We do a bilinear gather in index space.
    - The 4 bilinear weights are multiplied by cos(latitude_of_neighbor)
      then renormalized.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")

    B, C, H, W = x.shape
    nside=W//8
    if 2**np.log2(nside)!=nside:
        raise ValueError(f"Expected W=4*nside={4*nside}, got W={W} with nside!=2**k")

    device = x.device
    dtype = x.dtype

    key = (nside, H, W, nest, device.type)
    cached = _FLAT2HP_CACHE.get(key, None)

    if cached is None or cached["device"] != device:
        # Build mapping from HEALPix pixel centers -> (y,x) fractional indices in the flat grid
        K = 12 * nside * nside
        th, ph = hp.pix2ang(nside, np.arange(K), nest=nest)  # theta in [0,pi], phi in [0,2pi)

        # We use the same convention as your earlier spline example:
        # y index grows with theta (north->south)
        # x index grows with wrapped longitude
        # Add 0.5 offset if you want "pixel center" conventions; here we stay continuous.
        y = (H * (th / math.pi)).astype(np.float64)          # [0..H]
        xw = np.mod(3.0 * math.pi - ph, 2.0 * math.pi)       # wrap longitude
        i_x = (W * (xw / (2.0 * math.pi))).astype(np.float64)  # [0..W]

        # Convert to torch
        y_t = torch.from_numpy(y).to(device=device, dtype=torch.float32)
        x_t = torch.from_numpy(i_x).to(device=device, dtype=torch.float32)

        # Clamp latitude indices into [0, H-1-eps] to avoid y1==H
        y_t = torch.clamp(y_t, 0.0, (H - 1) - 1e-6)

        # Longitude periodic: wrap into [0,W)
        x_t = torch.remainder(x_t, float(W))

        # Integer neighbors
        y0 = torch.floor(y_t).to(torch.long)
        x0 = torch.floor(x_t).to(torch.long)
        y1 = torch.clamp(y0 + 1, max=H - 1)
        x1 = (x0 + 1) % W

        # Fractions
        dy = (y_t - y0.to(torch.float32)).to(torch.float32)
        dx = (x_t - x0.to(torch.float32)).to(torch.float32)

        # Standard bilinear weights
        w00 = (1.0 - dx) * (1.0 - dy)
        w01 = dx * (1.0 - dy)
        w10 = (1.0 - dx) * dy
        w11 = dx * dy

        # Latitude (in radians) of neighbors for area weighting
        # lat = pi/2 - theta ; theta ~ (y/H)*pi
        # Use neighbor row centers: (y_idx + 0.5)/H
        y0f = (y0.to(torch.float32) + 0.5) / float(H)
        y1f = (y1.to(torch.float32) + 0.5) / float(H)
        th0 = math.pi * y0f
        th1 = math.pi * y1f
        lat0 = (math.pi / 2.0) - th0
        lat1 = (math.pi / 2.0) - th1

        # area factor ~ cos(lat)
        a0 = torch.cos(lat0).clamp_min(0.0)
        a1 = torch.cos(lat1).clamp_min(0.0)

        # Apply latitude weighting to the four bilinear neighbors:
        # weights on rows y0 use a0; rows y1 use a1
        w00a = w00 * a0
        w01a = w01 * a0
        w10a = w10 * a1
        w11a = w11 * a1

        wsum = (w00a + w01a + w10a + w11a).clamp_min(eps)
        w00a /= wsum
        w01a /= wsum
        w10a /= wsum
        w11a /= wsum

        cached = dict(
            device=device,
            y0=y0, y1=y1, x0=x0, x1=x1,
            w00=w00a, w01=w01a, w10=w10a, w11=w11a,
            K=12 * nside * nside
        )
        _FLAT2HP_CACHE[key] = cached

    # Gather 4 neighbors and apply weighted sum
    y0, y1 = cached["y0"], cached["y1"]
    x0, x1 = cached["x0"], cached["x1"]
    w00, w01 = cached["w00"].to(dtype=dtype), cached["w01"].to(dtype=dtype)
    w10, w11 = cached["w10"].to(dtype=dtype), cached["w11"].to(dtype=dtype)
    K = cached["K"]

    # x[:, :, y, x] gather using advanced indexing
    v00 = x[:, :, y0, x0]  # [B,C,K]
    v01 = x[:, :, y0, x1]
    v10 = x[:, :, y1, x0]
    v11 = x[:, :, y1, x1]

    y_hp = (v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11)  # [B,C,K]
    return y_hp


# ---------------------------------------------------------------------
# Healpix [B,C,K] -> Flat [B,C,H,W] (fast nearest neighbor)
# Useful for quick comparisons / visualization / training flat model
# from healpix tensors without expensive interpolation.
# ---------------------------------------------------------------------
_HP2FLAT_CACHE = {}

def healpixK_to_flatHW_nearest(
    xk: torch.Tensor,
    *,
    nside: int,
    H: int,
    W: int,
    nest: bool = True,
) -> torch.Tensor:
    """
    Fast nearest-neighbor resampling from HEALPix -> flat grid.

    xk : [B,C,K], K = 12*nside^2
    returns: [B,C,H,W]
    """
    if xk.ndim != 3:
        raise ValueError(f"Expected [B,C,K], got {tuple(xk.shape)}")
    B, C, K = xk.shape
    K_expected = 12 * nside * nside
    if K != K_expected:
        raise ValueError(f"Expected K={K_expected}, got K={K}")

    device = xk.device
    dtype = xk.dtype

    key = (nside, H, W, nest, device.type)
    ipix = _HP2FLAT_CACHE.get(key, None)

    if ipix is None or ipix.device != device:
        # Build angular directions of flat grid pixels, then map to healpix index
        yy = torch.linspace(0, 1, H, device=device, dtype=torch.float32)
        xx = torch.linspace(0, 1, W, device=device, dtype=torch.float32)
        Y, X = torch.meshgrid(yy, xx, indexing="ij")

        theta = math.pi * Y
        phi = torch.remainder(2.0 * math.pi * (1.0 - X), 2.0 * math.pi)

        theta_np = theta.detach().cpu().numpy().reshape(-1)
        phi_np = phi.detach().cpu().numpy().reshape(-1)

        ip = hp.ang2pix(nside, theta_np, phi_np, nest=nest).astype(np.int64)
        ipix = torch.from_numpy(ip).to(device=device, dtype=torch.long)
        _HP2FLAT_CACHE[key] = ipix

    out = xk[..., ipix].view(B, C, H, W).to(dtype=dtype)
    return out
'''

# ---------------------------------------------------------------------
# Full flat U-Net
# ---------------------------------------------------------------------
class UNetSST_FlatRect(nn.Module):
    """
    Flat U-Net designed to be compared with HEALPix U-Net.

    Geometry
    --------
    - Input grid is equirectangular:
        H = 4 * nside
        W = 8 * nside
      (W=8*nside provides "more longitude pixels" while keeping equatorial
       scale comparable; it is not equal-area, hence the conversion weighting.)

    - Convolutions use periodic padding in longitude (W) only.

    Input
    -----
    x : [B, C_in, H, W]
        C_in = time_steps * vars_per_t + 1 (DEM)
        H = 4*nside
        W = 8*nside

    Output
    ------
    y_pred : [B, out_channels, H, W]
        out_channels = forecast horizons (e.g. 12)
    """
    def __init__(
        self,
        *,
        nside: int,
        in_channels: int,
        out_channels: int,
        feature_channels,
        vars_per_t: int = 7,
        time_steps: int = 12,
        residual_clip: float = 4.0,
        tau: float = 4.0,
        gate_scale: float = 0.5,
        kernel_size: int = 3,
        pool_type: str = "max",
        device=None,
    ):
        super().__init__()

        self.nside = int(nside)
        self.H = 4 * self.nside - 1
        self.W = 8 * self.nside  # conseillé
        self.to_nest = RingGridToHealpixNest(nside, W=self.W, flip_lon=True)

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.feature_channels = list(feature_channels)

        self.vars_per_t = int(vars_per_t)
        self.time_steps = int(time_steps)
        self.residual_clip = float(residual_clip)
        self.tau = float(tau)
        self.gate_scale = float(gate_scale)

        expected_ci = self.time_steps * self.vars_per_t + 1
        if self.in_channels != expected_ci:
            print(
                f"[WARN] in_channels={self.in_channels} != time_steps*vars_per_t+1={expected_ci}. "
                f"Check your encoding."
            )

        # SST is assumed to be the last variable in the vars_per_t block
        self.sst_index = self.vars_per_t - 1

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # ---------------- Encoder ----------------
        self.inc = DoubleConv2D(self.in_channels, self.feature_channels[0], kernel_size=kernel_size)

        self.downs = nn.ModuleList()
        for i in range(len(self.feature_channels) - 1):
            self.downs.append(
                Down(
                    self.feature_channels[i],
                    self.feature_channels[i + 1],
                    kernel_size=kernel_size,
                    pool_type=pool_type,
                )
            )

        # ---------------- Decoder ----------------
        self.ups = nn.ModuleList()
        for i in range(len(self.feature_channels) - 1, 0, -1):
            self.ups.append(
                Up(
                    in_ch=self.feature_channels[i],
                    skip_ch=self.feature_channels[i - 1],
                    out_ch=self.feature_channels[i - 1],
                    kernel_size=kernel_size,
                )
            )

        # Final projection to residuals
        self.outc = nn.Conv2d(self.feature_channels[0], self.out_channels, kernel_size=1)

        self.to(self.device)

        # ---- hparams for checkpoint rebuild ----
        self.hparams = dict(
            nside=self.nside,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            feature_channels=list(self.feature_channels),
            vars_per_t=self.vars_per_t,
            time_steps=self.time_steps,
            residual_clip=self.residual_clip,
            tau=self.tau,
            gate_scale=self.gate_scale,
            kernel_size=kernel_size,
            pool_type=pool_type,
        )
        self.history = None  # will be filled by fit()


    # -----------------------------------------------------------------
    # Temporal loss: horizon-weighted MSE on flat grid
    # -----------------------------------------------------------------
    def temporal_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        y_pred, y_true: [B, T_out, H, W]
        Weighted horizon loss: w_k = exp(-k/tau)
        """
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shape mismatch: pred={tuple(y_pred.shape)} true={tuple(y_true.shape)}")
        B, T_out, H, W = y_pred.shape

        err = self.to_nest(y_pred - y_true).pow(2) # do the loss on the healpix grid
        k = torch.arange(T_out, device=y_pred.device, dtype=torch.float32)
        w = torch.exp(-k / self.tau).view(1, T_out, 1)
        return (w * err).mean()

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C_in, H, W] with H=4*nside, W=8*nside
        returns: [B, out_channels, H, W]
        """
        x = x.to(self.device)
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")

        B, C, H, W = x.shape
        if H != self.H or W != self.W:
            raise ValueError(f"Expected [H,W]=[{self.H},{self.W}], got [{H},{W}]")

        # Split DEM and phys channels (same convention as your spherical code)
        dem = x[:, -1:, :, :]      # [B,1,H,W]
        phys = x[:, :-1, :, :]     # [B, T*V, H,W]

        T = self.time_steps
        V = self.vars_per_t
        if phys.shape[1] != T * V:
            raise ValueError(f"Expected phys channels {T*V}, got {phys.shape[1]}")

        phys_5d = phys.view(B, T, V, H, W)
        last_sst = phys_5d[:, -1, self.sst_index, :, :].unsqueeze(1)  # [B,1,H,W]

        # ---------------- Encoder ----------------
        enc_feats = []

        z = self.inc(x)
        enc_feats.append(z)

        for down in self.downs:
            z = down(z)
            enc_feats.append(z)

        # ---------------- Decoder ----------------
        z = enc_feats[-1]
        skips = reversed(enc_feats[:-1])

        for up, skip in zip(self.ups, skips):
            z = up(z, skip)

        # ---------------- Residual forecast ----------------
        residuals = self.outc(z)  # [B,T_out,H,W]
        residuals = torch.clamp(residuals, -self.residual_clip, self.residual_clip)
        residuals = self.gate_scale * residuals

        # cumulative scheme
        current = last_sst
        outs = []
        for k in range(residuals.shape[1]):
            current = current + residuals[:, k:k+1, :, :]
            outs.append(current)
        y_pred = torch.cat(outs, dim=1)  # [B,T_out,H,W]
        return y_pred

    # -----------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------
    def fit(
        self,
        x_train,
        y_train,
        x_val=None,
        y_val=None,
        n_epoch: int = 50,
        view_epoch: int = 10,
        optimizer: str = "ADAM",
        batch_size: int = 8,
        lr: float = 1e-3,
        verbose: bool = True,
    ):
        """
        x_* : [N, C_in, H, W]
        y_* : [N, T_out, H, W]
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

        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, n_epoch + 1):
            self.train()

            if opt_name == "ADAM":
                perm = torch.randperm(N, device=self.device)
                epoch_loss = 0.0
                n_batch = 0

                for i in range(0, N, batch_size):
                    idx = perm[i:i + batch_size]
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

                train_loss = epoch_loss / max(1, n_batch)

            else:
                def closure():
                    opt.zero_grad(set_to_none=True)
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
                        nb = 0
                        for i in range(0, Nv, batch_size):
                            xb = x_val[i:i + batch_size]
                            yb = y_val[i:i + batch_size]
                            y_pred_val = self(xb)
                            acc += float(self.temporal_loss(y_pred_val, yb).item())
                            nb += 1
                        val_loss = acc / max(1, nb)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if verbose and (epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch):
                if val_loss is not None:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")
                else:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}")
        
        self.history = history

        return history

    # -----------------------------------------------------------------
    # Batched prediction
    # -----------------------------------------------------------------
    def predict(self, x_valid, batch_size: int = 8) -> torch.Tensor:
        """
        x_valid: [N, C_in, H, W]
        returns: [N, out_channels, H, W] on CPU
        """
        if not torch.is_tensor(x_valid):
            x_valid = torch.from_numpy(x_valid)
        x_valid = x_valid.float()

        self.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, x_valid.shape[0], batch_size):
                xb = x_valid[i:i + batch_size].to(self.device)
                yb = self(xb)
                preds.append(yb.cpu())
        return torch.cat(preds, dim=0)

    # -----------------------------------------------------------------
    # save model information
    # -----------------------------------------------------------------
    def save_checkpoint(
        self,
        path: Union[str, os.PathLike],
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        history: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Save a training checkpoint (model weights + hparams + history + optional optimizer).

        Notes
        -----
        - This uses torch.save() and will be loadable with torch.load(..., weights_only=False).
        - 'history' defaults to self.history if not provided.
        """
        if history is None:
            history = self.history

        ckpt: Dict[str, Any] = {
            "format": "UNetSST_FlatRect.checkpoint",
            "torch_version": torch.__version__,
            "hparams": dict(self.hparams) if hasattr(self, "hparams") else {},
            "model_state": self.state_dict(),
            "history": history,
            "epoch": epoch,
        }
        if optimizer is not None:
            ckpt["optim_state"] = optimizer.state_dict()
        if extra is not None:
            ckpt["extra"] = extra

        path = str(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(ckpt, path)
        return ckpt

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, os.PathLike],
        *,
        device: Optional[torch.device] = None,
        map_location: Optional[Union[str, torch.device]] = "cpu",
        strict: bool = True,
    ) -> Tuple["UNetSST_FlatRect", Dict[str, Any]]:
        """
        Rebuild a model from a checkpoint created by save_checkpoint().

        Important (PyTorch >= 2.6)
        --------------------------
        We explicitly load with weights_only=False because the checkpoint
        contains Python objects (dicts, strings, etc).
        Only do this if you trust the checkpoint source.
        """
        ckpt = torch.load(str(path), map_location=map_location, weights_only=False)

        h = ckpt.get("hparams", {}).copy()
        # Recreate model
        model = cls(**h, device=device)

        # Load weights
        model.load_state_dict(ckpt["model_state"], strict=strict)

        # Restore history if present
        model.history = ckpt.get("history", None)

        # Move to requested device
        if device is not None:
            model.to(device)

        return model, ckpt


