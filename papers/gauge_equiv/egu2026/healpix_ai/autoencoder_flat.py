"""
autoencoder_flat.py
===================
Multi-scale latent-space autoencoder on a flat equirectangular grid,
designed as a direct counterpart to HealPixAutoEncoder for fair comparison.

Grid layout
-----------
  Width  W = 8 * nside   (longitude, periodic)
  Height H = 4 * nside - 1  (latitude, non-periodic)

  H is always odd.  Downsampling uses ceil_mode=True so that
  ceil((4n-1)/2) = 2n (integer), making all sub-levels even.
  Upsampling targets the exact stored shape to recover H exactly.

Asymmetric padding strategy
----------------------------
  Longitude (W, last dim)   : circular  — the globe wraps at ±180°
  Latitude  (H, second-last): replicate — poles are not a mirror boundary
                               (configurable via lat_pad_mode)

Loss space
----------
  By default the loss is computed in flat (equirectangular) space.
  Setting healpix_loss=True in fit() converts both prediction and target
  to HEALPix NESTED format via a user-supplied to_nest_fn callable before
  computing MSE.  This makes the metric directly comparable to
  HealPixAutoEncoder runs.

Pooling
-------
  down_mode="mean"  →  average pooling  (default, matches HealPixDown smooth)
  down_mode="max"   →  max pooling      (matches HealPixDown max)

Data format
-----------
  Input / output : (B, C, H, W)  with H = 4*nside-1, W = 8*nside
"""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, torch.Tensor]


def _find_groups(num_channels: int, max_groups: int = 8) -> int:
    """Largest divisor of num_channels that is <= max_groups."""
    g = min(max_groups, num_channels)
    while num_channels % g != 0:
        g -= 1
    return max(g, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Block 1: Asymmetric padding  (circular lon / replicate lat)
# ─────────────────────────────────────────────────────────────────────────────

class SphericalFlatPad(nn.Module):
    """
    Geophysically-aware padding for equirectangular grids.

    Longitude (W, last dim)    : circular padding  — wrap-around at ±180°.
    Latitude  (H, second-last) : replicate or zero — poles are not mirrored.

    Parameters
    ----------
    pad : int
        Number of pixels added on each side (= kernel_sz // 2 for SAME conv).
    lat_mode : str
        Latitude padding mode: ``"replicate"`` (default) or ``"zeros"``.
    """

    def __init__(self, pad: int, lat_mode: str = "replicate"):
        super().__init__()
        if lat_mode not in ("replicate", "zeros"):
            raise ValueError(
                f"lat_mode must be 'replicate' or 'zeros', got '{lat_mode}'"
            )
        self.pad = pad
        self.lat_mode = lat_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, H, W)
        p = self.pad
        # Step 1 — longitude: circular wrap along W (last axis)
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        # Step 2 — latitude: replicate/zero along H (second-to-last axis)
        x = F.pad(x, (0, 0, p, p), mode=self.lat_mode)
        return x

    def extra_repr(self) -> str:
        return f"pad={self.pad}, lat_mode={self.lat_mode!r}"


# ─────────────────────────────────────────────────────────────────────────────
# Block 2: Double convolution with asymmetric padding
# ─────────────────────────────────────────────────────────────────────────────

class FlatDoubleConv(nn.Module):
    """
    Two Conv2d layers each preceded by a SphericalFlatPad.

    Equivalent to HealPixDoubleConv but on a flat equirectangular grid.
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_sz:    int = 3,
        lat_mode:     str = "replicate",
    ):
        super().__init__()
        pad = kernel_sz // 2

        self.net = nn.Sequential(
            SphericalFlatPad(pad, lat_mode),
            nn.Conv2d(in_channels,  out_channels, kernel_size=kernel_sz,
                      padding=0, bias=False),
            nn.GroupNorm(num_groups=_find_groups(out_channels), num_channels=out_channels),
            nn.GELU(),
            SphericalFlatPad(pad, lat_mode),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_sz,
                      padding=0, bias=False),
            nn.GroupNorm(num_groups=_find_groups(out_channels), num_channels=out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Block 3: Downsampling  (÷2 in both H and W)
# ─────────────────────────────────────────────────────────────────────────────

class FlatDown(nn.Module):
    """
    Resolution reduction by factor 2.

    ``ceil_mode=True`` is required when H is odd (case 4*nside-1):
    ceil((4n-1)/2) = 2n, so height becomes even from level 1 onward.

    Parameters
    ----------
    mode : str
        ``"mean"`` (average pooling, default) or ``"max"`` (max pooling).
        Mirrors the down_mode option of HealPixDown.
    """

    def __init__(self, mode: str = "mean"):
        super().__init__()
        if mode not in ("mean", "max"):
            raise ValueError(f"down_mode must be 'mean' or 'max', got '{mode}'")
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "mean":
            return F.avg_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)
        else:
            return F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}"


# ─────────────────────────────────────────────────────────────────────────────
# Block 4: Upsampling  (×2 in both H and W)
# ─────────────────────────────────────────────────────────────────────────────

class FlatUp(nn.Module):
    """
    Bilinear upsampling to an explicit target size.

    The ``size`` argument is mandatory because level-0 height is odd
    (4*nside-1): scale_factor=2 from level-1 would yield 4*nside, not
    4*nside-1.
    """

    def forward(
        self,
        x:    torch.Tensor,
        size: Tuple[int, int],
    ) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


# ─────────────────────────────────────────────────────────────────────────────
# Main autoencoder
# ─────────────────────────────────────────────────────────────────────────────

class FlatAutoEncoder(nn.Module):
    """
    Flat-grid autoencoder with multi-scale latent space.
    Mirror architecture of HealPixAutoEncoder for fair comparison.

    Input/output grid : (B, C, 4*nside-1, 8*nside).

    Each encoder level contributes a sub-vector z_i to the global latent
    code z = [z_0 | z_1 | ... | z_L].  The decoder reinjects each z_i at
    the corresponding spatial scale.

    Parameters
    ----------
    nside : int
        Base resolution; grid size is (4*nside-1, 8*nside).
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    feature_channels : list[int]
        Channel counts at each encoder/decoder level (finest to coarsest).
    latent_dim : int
        Total latent vector dimension (split across levels).
        Use ``-1`` for U-Net mode: no compression, encoder feature maps
        are passed directly as additive skip connections to the decoder.
    down_mode : str
        Pooling strategy: ``"mean"`` (default) or ``"max"``.
    kernel_sz : int
        Convolution kernel size (must be odd).
    lat_pad_mode : str
        Latitude padding: ``"replicate"`` (default) or ``"zeros"``.
    to_nest_fn : callable, optional
        Function converting flat maps to HEALPix NESTED format.
        Expected signature: ``to_nest_fn(x: Tensor(...,H,W)) -> Tensor(...,npix)``.
        Typically a ``RingGridToHealpixNest(nside)`` instance; nside is baked in.
        Required only when ``healpix_loss=True`` is passed to ``fit()``.
    device : str | torch.device, optional
    dtype : torch.dtype
    """

    def __init__(
        self,
        nside:            int,
        in_channels:      int,
        out_channels:     int,
        feature_channels: List[int],
        *,
        latent_dim:       int                      = 48,
        down_mode:        str                      = "mean",
        kernel_sz:        int                      = 3,
        lat_pad_mode:     str                      = "replicate",
        to_nest_fn:       Optional[Callable]       = None,
        device:           Optional[Union[str, torch.device]] = None,
        dtype:            torch.dtype              = torch.float32,
    ):
        super().__init__()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.dtype  = dtype

        self.nside            = int(nside)
        self.in_channels      = int(in_channels)
        self.out_channels     = int(out_channels)
        self.feature_channels = list(feature_channels)
        self.latent_dim       = int(latent_dim)
        self.requested_latent_dim = int(latent_dim)
        self.unet_mode        = self.latent_dim < 0
        self.down_mode        = str(down_mode)
        self.kernel_sz        = int(kernel_sz)
        self.lat_pad_mode     = str(lat_pad_mode)
        self.to_nest_fn       = to_nest_fn   # not an nn.Module — stored as plain attr

        if len(self.feature_channels) < 1:
            raise ValueError("feature_channels must have at least one level.")

        # ── nside at each encoder/decoder level ───────────────────────────
        self.nside_levels: List[int] = [self.nside]
        tmp = self.nside
        for _ in range(len(self.feature_channels) - 1):
            tmp //= 2
            if tmp < 1:
                raise ValueError("Too many levels for the given nside.")
            self.nside_levels.append(tmp)

        n_levels = len(self.feature_channels)
        L = n_levels - 1   # number of down/up steps

        # ── Grid shape at each level ──────────────────────────────────────
        # Level 0 : H = 4*nside-1 (odd),  W = 8*nside
        # Level k : H = ceil(H_{k-1}/2),  W = W_{k-1} // 2
        # ceil is needed because H0 is odd → ceil((4n-1)/2) = 2n
        self.grid_shapes: List[Tuple[int, int]] = []
        _H, _W = 4 * self.nside - 1, 8 * self.nside
        for _ in self.nside_levels:
            self.grid_shapes.append((_H, _W))
            _H = math.ceil(_H / 2)
            _W = _W // 2

        # ── Latent budget per level ───────────────────────────────────────
        # latent_dim > 0  ->  compressed multi-scale latent code
        # latent_dim < 0  ->  "pure U-Net" mode: no compression, encoder
        #                     feature maps are passed as identity skip connections.
        self.latent_splits: List[int] = []
        if self.unet_mode:
            for i in range(n_levels):
                H, W = self.grid_shapes[i]
                self.latent_splits.append(self.feature_channels[i] * H * W)
            self.latent_dim = sum(self.latent_splits)
        else:
            # Derived from grid_shapes so it stays consistent for any grid size.
            raw_weights = [math.log2(H * W + 1) for H, W in self.grid_shapes]
            total_w = sum(raw_weights)
            remainder = self.latent_dim
            for k, w in enumerate(raw_weights):
                if k < n_levels - 1:
                    d = max(2, round(self.latent_dim * w / total_w))
                    self.latent_splits.append(d)
                    remainder -= d
                else:
                    self.latent_splits.append(max(2, remainder))
            # Fix rounding drift
            self.latent_splits[-1] += self.latent_dim - sum(self.latent_splits)

        # ════════════════════════════════════════════════════════════════════
        # ENCODER
        # ════════════════════════════════════════════════════════════════════
        self.enc_convs       = nn.ModuleList()
        self.down_ops        = nn.ModuleList()
        self.scale_to_latent = nn.ModuleList()

        # Level 0
        self.enc_convs.append(
            FlatDoubleConv(self.in_channels, self.feature_channels[0],
                           self.kernel_sz, self.lat_pad_mode)
        )

        # Levels 1 … L
        for i in range(L):
            self.down_ops.append(FlatDown(self.down_mode))
            self.enc_convs.append(
                FlatDoubleConv(self.feature_channels[i], self.feature_channels[i + 1],
                               self.kernel_sz, self.lat_pad_mode)
            )

        # Per-level projection: feature map → z_i  (Identity in U-Net mode)
        for i in range(n_levels):
            H, W = self.grid_shapes[i]
            flat_dim = self.feature_channels[i] * H * W
            if self.unet_mode:
                self.scale_to_latent.append(nn.Identity())
            else:
                self.scale_to_latent.append(nn.Linear(flat_dim, self.latent_splits[i]))

        # ════════════════════════════════════════════════════════════════════
        # DECODER
        # ════════════════════════════════════════════════════════════════════
        self.scale_from_latent = nn.ModuleList()
        self.up_ops            = nn.ModuleList()
        self.dec_convs         = nn.ModuleList()

        # Per-level projection: z_i → feature map  (Identity in U-Net mode)
        for i in range(n_levels):
            H, W = self.grid_shapes[i]
            flat_dim = self.feature_channels[i] * H * W
            if self.unet_mode:
                self.scale_from_latent.append(nn.Identity())
            else:
                self.scale_from_latent.append(nn.Linear(self.latent_splits[i], flat_dim))

        # Upsampling + convolution at each decoder step
        for j in range(L):
            enc_lvl = L - 1 - j
            self.up_ops.append(FlatUp())
            self.dec_convs.append(
                FlatDoubleConv(self.feature_channels[enc_lvl + 1],
                               self.feature_channels[enc_lvl],
                               self.kernel_sz, self.lat_pad_mode)
            )

        # Final 1×1 convolution to output channels
        self.out_conv = nn.Conv2d(self.feature_channels[0], self.out_channels,
                                  kernel_size=1)

        self.to(self.device)

    # ═════════════════════════════════════════════════════════════════════════
    # ENCODE  —  multi-scale
    # ═════════════════════════════════════════════════════════════════════════
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode an equirectangular map into a multi-scale latent vector.

        Parameters
        ----------
        x : (B, C_in, H, W)  with H = 4*nside-1, W = 8*nside

        Returns
        -------
        z : (B, latent_dim)
        """
        x    = x.to(self.device)
        feat = x
        z_parts: List[torch.Tensor] = []

        for i in range(len(self.enc_convs)):
            feat = self.enc_convs[i](feat)

            # Project this level's features into its latent sub-vector
            B    = feat.shape[0]
            z_i  = self.scale_to_latent[i](feat.reshape(B, -1))
            z_parts.append(z_i)

            # Downsample unless we are at the deepest level
            if i < len(self.down_ops):
                feat = self.down_ops[i](feat)

        return torch.cat(z_parts, dim=-1)

    # ═════════════════════════════════════════════════════════════════════════
    # DECODE  —  multi-scale
    # ═════════════════════════════════════════════════════════════════════════
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode a multi-scale latent vector back to an equirectangular map.

        Parameters
        ----------
        z : (B, latent_dim)

        Returns
        -------
        out : (B, C_out, H, W)  with H = 4*nside-1, W = 8*nside
        """
        z = z.to(self.device)
        B = z.shape[0]
        n_levels = len(self.feature_channels)
        L = n_levels - 1

        # Split z into per-level sub-vectors
        z_parts = torch.split(z, self.latent_splits, dim=-1)

        # Initialise from the deepest (coarsest) level
        deepest  = n_levels - 1
        H_d, W_d = self.grid_shapes[deepest]
        ch_d     = self.feature_channels[deepest]
        x_dec    = (
            self.scale_from_latent[deepest](z_parts[deepest])
            .view(B, ch_d, H_d, W_d)
        )

        for j in range(L):
            # Upsample to the exact target shape stored in grid_shapes
            enc_lvl          = L - 1 - j
            target_H, target_W = self.grid_shapes[enc_lvl]
            x_dec = self.up_ops[j](x_dec, size=(target_H, target_W))
            x_dec = self.dec_convs[j](x_dec)

            # Inject the matching scale's latent contribution
            H_j, W_j = self.grid_shapes[enc_lvl]
            ch_j     = self.feature_channels[enc_lvl]
            scale_inject = (
                self.scale_from_latent[enc_lvl](z_parts[enc_lvl])
                .view(B, ch_j, H_j, W_j)
            )
            x_dec = x_dec + scale_inject

        return self.out_conv(x_dec)

    # ═════════════════════════════════════════════════════════════════════════
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        return self.decode(self.encode(x))

    # ─────────────────────────────────────────────────────────────────────────
    # Utility methods  (same interface as HealPixAutoEncoder)
    # ─────────────────────────────────────────────────────────────────────────

    def predict_latent(self, x: ArrayLike, batch_size: int = 16) -> torch.Tensor:
        """Encode a dataset into latent vectors (no gradient)."""
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        x = x.float()
        self.eval()
        zs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                zs.append(
                    self.encode(x[start:start + batch_size].to(self.device)).cpu()
                )
        return torch.cat(zs, dim=0)

    def predict(self, x: ArrayLike, batch_size: int = 16) -> torch.Tensor:
        """Full forward pass on a dataset (no gradient)."""
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        x = x.float()
        self.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                preds.append(
                    self(x[start:start + batch_size].to(self.device)).cpu()
                )
        return torch.cat(preds, dim=0)

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def latent_structure(self) -> str:
        """Print the multi-scale latent layout for debugging."""
        mode = "pure_unet" if self.unet_mode else "compressed_latent"
        lines = [
            f"Latent dim = {self.latent_dim}  split across "
            f"{len(self.latent_splits)} levels (mode={mode}):"
        ]
        offset = 0
        for i, (d, ns) in enumerate(zip(self.latent_splits, self.nside_levels)):
            H, W = self.grid_shapes[i]
            ch   = self.feature_channels[i]
            lines.append(
                f"  level {i}: z[{offset}:{offset + d}]  "
                f"({d} dims)  ←  nside={ns}, grid=({H}×{W}), channels={ch}"
            )
            offset += d
        msg = "\n".join(lines)
        print(msg)
        return msg

    # ─────────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        x_train:      ArrayLike,
        y_train:      ArrayLike,
        x_val:        Optional[ArrayLike] = None,
        y_val:        Optional[ArrayLike] = None,
        n_epoch:      int   = 100,
        batch_size:   int   = 16,
        lr:           float = 1e-3,
        weight_decay: float = 1e-6,
        view_epoch:   int   = 10,
        loss_fn:      Optional[Any]      = None,
        healpix_loss: bool               = False,
        to_nest_fn:   Optional[Callable] = None,
    ) -> Dict[str, List]:
        """
        Adam training loop — same interface as HealPixAutoEncoder.

        Parameters
        ----------
        x_train / y_train : (N, C, H, W)  with H = 4*nside-1, W = 8*nside
        healpix_loss : bool
            If True, both prediction and target are converted to HEALPix
            NESTED format before the loss is computed.  This makes the loss
            directly comparable to a HealPixAutoEncoder run.
        to_nest_fn : callable, optional
            Conversion function with signature
            ``to_nest_fn(x: Tensor(...,H,W)) -> Tensor(...,npix)``.
            Typically a ``RingGridToHealpixNest(nside)`` instance; nside is baked in.
            Falls back to ``self.to_nest_fn`` if not provided here.
            Required when ``healpix_loss=True``.
        """
        # Resolve which to_nest callable to use
        _to_nest = to_nest_fn or self.to_nest_fn
        if healpix_loss and _to_nest is None:
            raise ValueError(
                "healpix_loss=True requires a to_nest_fn callable. "
                "Pass it here or supply it in __init__."
            )

        base_loss = loss_fn or F.mse_loss

        def _loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            if healpix_loss:
                # Convert both maps to HEALPix space then compute MSE there.
                # nside is already baked into the RingGridToHealpixNest module,
                # so we call it with a single argument.
                pred   = _to_nest(pred)
                target = _to_nest(target)
            return base_loss(pred, target)

        def _to_tensor(arr):
            if not torch.is_tensor(arr):
                arr = torch.from_numpy(np.asarray(arr))
            return arr.float().to(self.device)

        x_train = _to_tensor(x_train)
        y_train = _to_tensor(y_train)
        has_val = (x_val is not None) and (y_val is not None)
        if has_val:
            x_val = _to_tensor(x_val)
            y_val = _to_tensor(y_val)

        opt     = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        history: Dict[str, List] = {"train_loss": [], "val_loss": []}
        N = x_train.shape[0]

        for epoch in range(1, n_epoch + 1):
            self.train()
            perm = torch.randperm(N, device=self.device)
            epoch_loss, nb = 0.0, 0

            for start in range(0, N, batch_size):
                idx       = perm[start:start + batch_size]
                xb, yb    = x_train[idx], y_train[idx]

                opt.zero_grad()
                loss = _loss(self(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                opt.step()

                epoch_loss += loss.item()
                nb         += 1

            train_loss = epoch_loss / max(nb, 1)
            val_loss   = None

            if has_val:
                self.eval()
                with torch.no_grad():
                    acc, nbv = 0.0, 0
                    for start in range(0, x_val.shape[0], batch_size):
                        xb = x_val[start:start + batch_size]
                        yb = y_val[start:start + batch_size]
                        acc += _loss(self(xb), yb).item()
                        nbv += 1
                    val_loss = acc / max(nbv, 1)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch:
                suffix = f"  val={val_loss:.6f}" if val_loss is not None else ""
                mode   = " [HEALPix loss]" if healpix_loss else ""
                print(
                    f"[Epoch {epoch:4d}/{n_epoch}]{mode} "
                    f"train={train_loss:.6f}{suffix}"
                )

        return history
