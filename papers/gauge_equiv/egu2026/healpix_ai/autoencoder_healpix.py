"""
autoencoder_healpix.py
======================
Gauge-separable spherical autoencoder on HEALPix grids.

Architecture: gauge-separable design
--------------------------------------
With n_gauges=G, the number of spatial parameters is *identical* to
n_gauges=1.  The G gauges multiply the number of intermediate channels
(G*C_out) but not the number of convolution weights.

Building blocks
~~~~~~~~~~~~~~~
HealPixGaugeSepConv  (gauge-separable convolution)
    Input  : [B, G*C_in, K]
    View   : [B*G, C_in,  K]   — processes each gauge independently
    Conv   : HealPixConv(C_in, C_out, n_gauges=1)   ← weights [C_in, C_out, P]
    Output : [B, G*C_out, K]
    Params : C_in * C_out * P   (same as n=1)

HealPixGaugeExpConv  (first layer: gauge expansion)
    Input  : [B, C_in, K]
    Conv   : HealPixConv(C_in, C_out, n_gauges=G, share_weights=True)
             weights [C_in, C_out, P]  shared across the G gauges
    Output : [B, G*C_out, K]
    Params : C_in * C_out * P   (same as n=1)

HealPixGaugeDoubleConv  (double-conv at level i)
    mode='enc' (first level)       : GaugeExp  + GaugeSep  → [B, G*C_out, K]
    mode='enc_deep' (levels > 0)   : GaugeSep  + GaugeSep  → [B, G*C_out, K]
    mode='dec'                     : GaugeSep  + GaugeSep  → [B, G*C_out, K]
    (the G*C → C reduction is performed by gauge pooling before the final out_conv)

Parameter count (double-conv)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    n=1     : C_in*C_out*P + C_out²*P  = (C_in+C_out)*C_out*P
    n=G enc : same  (GaugeExp or GaugeSep + GaugeSep)
    n=G dec : same  (GaugeSep + GaugeSep)
"""

import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from healpix_analyse.convol import HealPixConv
from healpix_analyse.down   import HealPixDown
from healpix_analyse.up     import HealPixUp

ArrayLike = Union[np.ndarray, torch.Tensor]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_groups(num_channels: int, max_groups: int = 8) -> int:
    """Largest divisor of num_channels that is <= max_groups."""
    g = min(max_groups, num_channels)
    while num_channels % g != 0:
        g -= 1
    return max(g, 1)


# ---------------------------------------------------------------------------
# HealPixGaugeExpConv  —  gauge expansion (first layer)
# ---------------------------------------------------------------------------

class HealPixGaugeExpConv(nn.Module):
    """
    Gauge expansion convolution: applies the SAME kernel [C_in, C_out, P]
    for each of the G gauge orientations (share_weights=True).

    Input  : [B, C_in, K]
    Output : [B, G*C_out, K]
    Params : C_in * C_out * P  (same as n_gauges=1)
    """

    def __init__(
        self,
        nside:              int,
        in_channels:        int,
        out_channels:       int,
        kernel_sz:          int,
        n_gauges:           int,
        gauge_type:         str,
        singularity_lonlat,
        ellipsoid:          str,
        device,
        dtype:              torch.dtype,
    ):
        super().__init__()
        self.G = n_gauges
        self.out_ch = out_channels
        self.conv = HealPixConv(
            nside, in_channels, out_channels,
            kernel_sz=kernel_sz,
            n_gauges=n_gauges,
            gauge_type=gauge_type,
            singularity_lonlat=singularity_lonlat,
            ellipsoid=ellipsoid,
            device=device,
            dtype=dtype,
            share_weights=True,    # ← shared kernel across gauges
        )
        C_tot = n_gauges * out_channels
        self.norm = nn.GroupNorm(_find_groups(C_tot), C_tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.conv(x)), inplace=True)


# ---------------------------------------------------------------------------
# HealPixCrossGaugeMix  —  pointwise cross-gauge mixing (Option B)
# ---------------------------------------------------------------------------

class HealPixCrossGaugeMix(nn.Module):
    """
    Pointwise cross-gauge mixing (1×1) without spatial dependency.

    After a gauge-separable spatial convolution that produces G independent
    groups of C channels, this block lets all G*C channels interact freely at
    each pixel via a Conv1d(G*C, G*C, kernel_size=1).

    This allows the model to learn *which* combination of gauges is relevant
    before the final gauge pooling, without additional spatial cost.

    Input  : [B, G*C, K]
    Output : [B, G*C, K]
    Params : (G*C)²  — grows with G, but not with the spatial kernel size
    """

    def __init__(self, n_gauges: int, channels: int):
        super().__init__()
        C_tot = n_gauges * channels
        self.mix  = nn.Conv1d(C_tot, C_tot, kernel_size=1, bias=True)
        self.norm = nn.GroupNorm(_find_groups(C_tot), C_tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.mix(x)), inplace=True)


# ---------------------------------------------------------------------------
# HealPixGaugeSepConv  —  gauge-separable convolution
# ---------------------------------------------------------------------------

class HealPixGaugeSepConv(nn.Module):
    """
    Gauge-separable convolution: processes each set of C_in channels
    (one per gauge) with the SAME HealPixConv(C_in, C_out, n_gauges=1) kernel.

    Input  : [B, G*C_in, K]
    Output : [B, G*C_out, K]
    Params : C_in * C_out * P  (same as n_gauges=1)
    """

    def __init__(
        self,
        nside:              int,
        in_channels:        int,   # C_in  (per gauge)
        out_channels:       int,   # C_out (per gauge)
        n_gauges:           int,
        kernel_sz:          int,
        gauge_type:         str,
        singularity_lonlat,
        ellipsoid:          str,
        device,
        dtype:              torch.dtype,
    ):
        super().__init__()
        self.G    = n_gauges
        self.C_in = in_channels
        self.C_out = out_channels
        # standard conv n_gauges=1 — shared across the G gauges
        self.conv = HealPixConv(
            nside, in_channels, out_channels,
            kernel_sz=kernel_sz,
            n_gauges=1,
            gauge_type=gauge_type,
            singularity_lonlat=singularity_lonlat,
            ellipsoid=ellipsoid,
            device=device,
            dtype=dtype,
        )
        C_tot = n_gauges * out_channels
        self.norm = nn.GroupNorm(_find_groups(C_tot), C_tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, K = x.shape
        # [B, G*C_in, K] → [B*G, C_in, K]
        x = x.view(B * self.G, self.C_in, K)
        x = self.conv(x)                     # [B*G, C_out, K]
        x = x.view(B, self.G * self.C_out, K)
        return F.relu(self.norm(x), inplace=True)


# ---------------------------------------------------------------------------
# HealPixGaugeDoubleConv  —  unified double-conv block
# ---------------------------------------------------------------------------

class HealPixGaugeDoubleConv(nn.Module):
    """
    Gauge-separable double convolution for encoder and decoder.

    mode='enc_first'  (first encoder level)
        conv1 : GaugeExpConv (C_in  → G*C_out)   ← gauge expansion, shared weights
        conv2 : see below
        Output : [B, G*C_out, K]

    mode='enc_deep'   (encoder levels > 0)
        conv1 : GaugeSepConv (C_in/gauge → C_out/gauge)
        conv2 : see below
        Output : [B, G*C_out, K]

    mode='dec'        (decoder, all levels)
        same as enc_deep

    conv2 behaviour depending on cross_gauge_mix
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    cross_gauge_mix=False (default — Option A)
        conv2 : GaugeSepConv  — independent spatial processing per gauge
        Params conv2 : C_out * C_out * P   (same as n=1)

    cross_gauge_mix=True  (Option B)
        conv2 : CrossGaugeMix — Conv1d(G*C_out, G*C_out, 1) without spatial extent
        Params conv2 : (G*C_out)²
        Allows the G gauges to interact before the final gauge pooling.

    When n_gauges==1, both options are equivalent to a standard double convolution.
    """

    def __init__(
        self,
        mode:               str,
        nside:              int,
        in_channels:        int,   # *total* input channels (G*C or raw C_in)
        out_channels:       int,   # channels per gauge in output
        kernel_sz:          int,
        n_gauges:           int,
        gauge_type:         str,
        singularity_lonlat,
        ellipsoid:          str,
        device,
        dtype:              torch.dtype,
        cross_gauge_mix:    bool = False,   # Option B: cross-gauge mixing 1x1
    ):
        super().__init__()
        if mode not in ('enc_first', 'enc_deep', 'dec'):
            raise ValueError(f"mode must be 'enc_first', 'enc_deep' or 'dec', got '{mode}'")
        self.mode            = mode
        self.G               = n_gauges
        self.cross_gauge_mix = bool(cross_gauge_mix)

        _kw = dict(
            nside=nside,
            kernel_sz=kernel_sz,
            n_gauges=n_gauges,
            gauge_type=gauge_type,
            singularity_lonlat=singularity_lonlat,
            ellipsoid=ellipsoid,
            device=device,
            dtype=dtype,
        )

        # ── conv1 : spatial, always ─────────────────────────────────────────
        if mode == 'enc_first':
            self.conv1 = HealPixGaugeExpConv(
                nside=nside,
                in_channels=in_channels,
                out_channels=out_channels,
                **{k: v for k, v in _kw.items() if k != 'nside'}
            )
        else:
            # 'enc_deep' or 'dec': input is G*C_in, so C_in per gauge
            assert in_channels % n_gauges == 0, (
                f"in_channels={in_channels} must be divisible by n_gauges={n_gauges}"
            )
            C_in_per_gauge = in_channels // n_gauges
            self.conv1 = HealPixGaugeSepConv(
                nside=nside,
                in_channels=C_in_per_gauge,
                out_channels=out_channels,
                **{k: v for k, v in _kw.items() if k != 'nside'}
            )

        # ── conv2 : gauge-separable spatial (Option A) or cross-gauge mixing (Option B)
        if self.cross_gauge_mix and n_gauges > 1:
            # Option B : Conv1d(G*C_out, G*C_out, 1) — all gauges interact
            self.conv2 = HealPixCrossGaugeMix(n_gauges, out_channels)
        else:
            # Option A : independent spatial processing per gauge
            self.conv2 = HealPixGaugeSepConv(
                nside=nside,
                in_channels=out_channels,
                out_channels=out_channels,
                **{k: v for k, v in _kw.items() if k != 'nside'}
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return x   # [B, G*C_out, K]


# ---------------------------------------------------------------------------
# HealPixAutoEncoder
# ---------------------------------------------------------------------------

class HealPixAutoEncoder(nn.Module):
    """
    Gauge-equivariant spherical autoencoder on HEALPix grids
    with a **multi-scale latent space**.

    Gauge-separable architecture
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Level 0 (encoder) : GaugeExpConv + GaugeSepConv → G*feat[0] channels
    Levels > 0 (enc)  : GaugeSepConv + GaugeSepConv → G*feat[i] channels
    All levels (dec)  : GaugeSepConv + GaugeSepConv → G*feat[i] channels
    Final output      : gauge pool → feat[0] → Conv1d → out_channels

    Spatial convolution parameters
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Identical to n_gauges=1 for all blocks.  The G gauges only multiply
    the number of intermediate *channels*, not the weights.

    Multi-scale latent space
    ~~~~~~~~~~~~~~~~~~~~~~~~~
    z = [z_0 | z_1 | ... | z_L]  with z_i ∈ R^{latent_splits[i]}.
    Each z_i captures features at spatial scale i.

    Parameters
    ----------
    nside : int
        Base HEALPix resolution.
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    feature_channels : list[int]
        Channel counts at each encoder/decoder level (finest to coarsest).
    latent_dim : int
        Total latent vector dimension (split across levels).
        Use ``-1`` for U-Net mode: no compression, feature maps are passed
        directly as additive skip connections.
    down_mode : str
        Downsampling strategy for HealPixDown (default ``"smooth"``).
    weight_norm : str
        Weight normalisation for HealPixDown (default ``"l1"``).
    kernel_sz : int
        Convolution kernel size (default ``3``).
    n_gauges : int
        Number of gauge orientations (default ``1``).
    gauge_type : str
        Gauge field type passed to HealPixConv (default ``"phi"``).
    singularity_lonlat : optional
        Singularity longitude/latitude, forwarded to HealPixConv.
    ellipsoid : str
        Reference ellipsoid for HealPixConv (default ``"WGS84"``).
    cross_gauge_mix : bool
        If True, use Option B cross-gauge mixing (Conv1d 1x1) for the
        second convolution in each double-conv block.
    device : str or torch.device, optional
        Target device. Defaults to CUDA if available, else CPU.
    dtype : torch.dtype
        Floating-point precision (default ``torch.float32``).
    """

    def __init__(
        self,
        nside:              int,
        in_channels:        int,
        out_channels:       int,
        feature_channels:   List[int],
        *,
        latent_dim:         int           = 48,
        down_mode:          str           = "smooth",
        weight_norm:        str           = "l1",
        kernel_sz:          int           = 3,
        n_gauges:           int           = 1,
        gauge_type:         str           = "phi",
        singularity_lonlat: Optional[Any] = None,
        ellipsoid:          str           = "WGS84",
        cross_gauge_mix:    bool          = False,
        device:             Optional[Union[str, torch.device]] = None,
        dtype:              torch.dtype   = torch.float32,
        cell_ids:           Optional[np.ndarray] = None,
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
        self.unet_mode        = self.latent_dim < 0
        self.down_mode        = str(down_mode)
        self.weight_norm      = str(weight_norm)
        self.kernel_sz        = int(kernel_sz)
        self.n_gauges         = int(n_gauges)
        self.gauge_type       = str(gauge_type)
        self.singularity_lonlat = singularity_lonlat
        self.ellipsoid        = str(ellipsoid)
        self.cross_gauge_mix  = bool(cross_gauge_mix)

        # Regional pixel subset (cell_ids mode)
        self.K_full = 12 * self.nside ** 2
        self.register_buffer(
            "_cell_ids",
            torch.from_numpy(np.asarray(cell_ids, dtype=np.int64)) if cell_ids is not None else None,
            persistent=True,
        )
        self.N_cells = int(len(cell_ids)) if cell_ids is not None else self.K_full

        if len(self.feature_channels) < 1:
            raise ValueError("feature_channels must have at least one level.")

        # ----- nside per level -----
        self.nside_levels = [self.nside]
        tmp = self.nside
        for _ in range(len(self.feature_channels) - 1):
            tmp //= 2
            if tmp < 1:
                raise ValueError("Too many levels in feature_channels for the given nside.")
            self.nside_levels.append(tmp)

        n_levels = len(self.feature_channels)
        L = n_levels - 1

        G = self.n_gauges

        # ----- Latent budget per level -----
        self.latent_splits: List[int] = []
        if self.unet_mode:
            for i in range(n_levels):
                ns   = self.nside_levels[i]
                npix = 12 * ns ** 2
                ch   = G * self.feature_channels[i]
                self.latent_splits.append(ch * npix)
            self.latent_dim = int(sum(self.latent_splits))
        else:
            raw_weights = [math.log2(12 * ns ** 2 + 1) for ns in self.nside_levels]
            total_w     = sum(raw_weights)
            remainder   = self.latent_dim
            for k, w in enumerate(raw_weights):
                if k < n_levels - 1:
                    d = max(2, round(self.latent_dim * w / total_w))
                    self.latent_splits.append(d)
                    remainder -= d
                else:
                    self.latent_splits.append(max(2, remainder))
            diff = self.latent_dim - sum(self.latent_splits)
            self.latent_splits[-1] += diff

        # ----- kwargs communs aux double-convs -----
        _ckw = dict(
            kernel_sz=self.kernel_sz,
            n_gauges=G,
            gauge_type=self.gauge_type,
            singularity_lonlat=self.singularity_lonlat,
            ellipsoid=self.ellipsoid,
            device=self.device,
            dtype=self.dtype,
            cross_gauge_mix=self.cross_gauge_mix,
        )

        def _dconv(mode, lvl_nside, in_ch, out_ch):
            return HealPixGaugeDoubleConv(
                mode=mode,
                nside=lvl_nside,
                in_channels=in_ch,
                out_channels=out_ch,
                **_ckw,
            )

        # ============================================================
        # ENCODEUR
        # ============================================================
        self.enc_convs    = nn.ModuleList()
        self.down_ops     = nn.ModuleList()
        self.scale_to_latent = nn.ModuleList()

        # Level 0 : expansion from raw in_channels → G*feat[0]
        self.enc_convs.append(
            _dconv('enc_first', self.nside_levels[0], self.in_channels, self.feature_channels[0])
        )

        # Subsequent levels : input G*feat[i] → G*feat[i+1]
        for i in range(L):
            self.down_ops.append(
                HealPixDown(
                    nside_in=self.nside_levels[i],
                    mode=self.down_mode,
                    weight_norm=self.weight_norm,
                    device=self.device,
                    dtype=self.dtype,
                )
            )
            in_ch = G * self.feature_channels[i]
            self.enc_convs.append(
                _dconv('enc_deep', self.nside_levels[i + 1], in_ch, self.feature_channels[i + 1])
            )

        # Projections to latent space : flatten G*feat[i]*npix → z_i
        for i in range(n_levels):
            ns   = self.nside_levels[i]
            npix = 12 * ns ** 2
            if self.unet_mode:
                ch       = G * self.feature_channels[i]
                flat_dim = ch * npix
                self.scale_to_latent.append(nn.Identity())
            else:
                flat_dim = G * self.feature_channels[i] * npix
                self.scale_to_latent.append(
                    nn.Linear(flat_dim, self.latent_splits[i])
                )

        # ============================================================
        # DECODEUR
        # ============================================================
        self.scale_from_latent = nn.ModuleList()
        self.up_ops    = nn.ModuleList()
        self.dec_convs = nn.ModuleList()

        # Projections from latent space : z_i → G*feat[i]*npix
        for i in range(n_levels):
            ns   = self.nside_levels[i]
            npix = 12 * ns ** 2
            ch   = G * self.feature_channels[i]
            if self.unet_mode:
                self.scale_from_latent.append(nn.Identity())
            else:
                self.scale_from_latent.append(
                    nn.Linear(self.latent_splits[i], ch * npix)
                )

        # Upsampling + double-convs
        for j in range(L):
            enc_lvl    = L - 1 - j
            fine_nside = self.nside_levels[enc_lvl]
            # HealPixUp(nside_in) produces nside_out = nside_in*2 = fine_nside
            self.up_ops.append(HealPixUp(nside_in=fine_nside // 2, device=self.device))

            in_ch  = G * self.feature_channels[enc_lvl + 1]
            out_ch = self.feature_channels[enc_lvl]
            self.dec_convs.append(_dconv('dec', fine_nside, in_ch, out_ch))

        # Output layer : gauge pool then Conv1d → out_channels
        # [B, G*feat[0], K] → pool → [B, feat[0], K] → [B, out_channels, K]
        self.out_conv = nn.Conv1d(self.feature_channels[0], self.out_channels, kernel_size=1)

        self.to(self.device)

    # -----------------------------------------------------------------
    @staticmethod
    def _apply_down(
        down_op: HealPixDown, feat: torch.Tensor
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """HealPixDown expects [B, N]; flatten channels then reshape back."""
        B, C, K = feat.shape
        y, cell_ids = down_op(feat.reshape(B * C, K))
        K_out = y.shape[-1]
        return y.reshape(B, C, K_out), cell_ids

    @staticmethod
    def _apply_up(
        up_op: HealPixUp, feat: torch.Tensor
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """HealPixUp expects [B, N]; flatten channels then reshape back."""
        B, C, K = feat.shape
        y, cell_ids = up_op(feat.reshape(B * C, K))
        K_out = y.shape[-1]
        return y.reshape(B, C, K_out), cell_ids

    # =================================================================
    # ENCODE  –  multi-scale
    # =================================================================
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a HEALPix map into a multi-scale latent vector.

        Parameters
        ----------
        x : torch.Tensor, shape (B, in_channels, K)
            Input HEALPix map in NESTED ordering.

        Returns
        -------
        z : torch.Tensor, shape (B, latent_dim)
            Concatenated multi-scale latent code [z_0, z_1, ..., z_L].
        """
        x = x.to(self.device)
        B, C, N = x.shape

        if self._cell_ids is not None:
            if N != self.N_cells:
                raise ValueError(
                    f"cell_ids mode: expected {self.N_cells} regional pixels, got {N}. "
                    f"nside={self.nside}, K_full={self.K_full}."
                )
            # Scatter regional input to full sphere (zeros at non-region pixels)
            x_full = torch.zeros(B, C, self.K_full, dtype=x.dtype, device=self.device)
            x_full[:, :, self._cell_ids] = x
            x = x_full
        else:
            if N != self.K_full:
                raise ValueError(
                    f"Expected full-sphere K={self.K_full} pixels at nside={self.nside}, got {N}. "
                    f"Pass cell_ids to the constructor to work on a regional subset."
                )

        feat = x
        z_parts: List[torch.Tensor] = []

        for i in range(len(self.enc_convs)):
            feat = self.enc_convs[i](feat)            # [B, G*feat[i], K_i]
            B    = feat.shape[0]
            z_i  = self.scale_to_latent[i](feat.reshape(B, -1))
            z_parts.append(z_i)
            if i < len(self.down_ops):
                feat, _ = self._apply_down(self.down_ops[i], feat)

        return torch.cat(z_parts, dim=-1)

    # =================================================================
    # DECODE  –  multi-scale
    # =================================================================
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode a multi-scale latent vector back to a HEALPix map.

        Parameters
        ----------
        z : torch.Tensor, shape (B, latent_dim)
            Concatenated multi-scale latent code produced by ``encode()``.

        Returns
        -------
        out : torch.Tensor, shape (B, out_channels, K)
            Reconstructed HEALPix map in NESTED ordering.
        """
        z  = z.to(self.device)
        B  = z.shape[0]
        G  = self.n_gauges
        n_levels = len(self.feature_channels)
        L  = n_levels - 1

        z_parts = torch.split(z, self.latent_splits, dim=-1)

        # Start from the deepest (coarsest) level
        deepest = n_levels - 1
        ns      = self.nside_levels[deepest]
        npix    = 12 * ns ** 2
        ch      = G * self.feature_channels[deepest]
        x_dec   = self.scale_from_latent[deepest](z_parts[deepest]).view(B, ch, npix)

        for j in range(L):
            x_dec, _ = self._apply_up(self.up_ops[j], x_dec)
            x_dec    = self.dec_convs[j](x_dec)      # [B, G*feat[enc_lvl], K]

            # Inject the corresponding latent sub-vector
            enc_lvl = L - 1 - j
            ns_j    = self.nside_levels[enc_lvl]
            npix_j  = 12 * ns_j ** 2
            ch_j    = G * self.feature_channels[enc_lvl]
            scale_inject = (
                self.scale_from_latent[enc_lvl](z_parts[enc_lvl])
                .view(B, ch_j, npix_j)
            )
            x_dec = x_dec + scale_inject

        # Gauge pooling : [B, G*feat[0], K] → [B, feat[0], K]
        feat0 = self.feature_channels[0]
        x_dec = x_dec.view(B, G, feat0, -1).mean(dim=1)  # [B, feat[0], K]

        output = self.out_conv(x_dec)

        # Gather regional output
        if self._cell_ids is not None:
            output = output[:, :, self._cell_ids]

        return output

    # =================================================================
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        return self.decode(self.encode(x))

    # -----------------------------------------------------------------
    def predict_latent(self, x: ArrayLike, batch_size: int = 16) -> torch.Tensor:
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        x = x.float()
        self.eval()
        zs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                zs.append(self.encode(x[start:start + batch_size].to(self.device)).cpu())
        return torch.cat(zs, dim=0)

    def predict(self, x: ArrayLike, batch_size: int = 16) -> torch.Tensor:
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        x = x.float()
        self.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                preds.append(self(x[start:start + batch_size].to(self.device)).cpu())
        return torch.cat(preds, dim=0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def latent_structure(self) -> str:
        """Print the multi-scale latent layout for debugging."""
        lines = [
            f"Latent dim = {self.latent_dim}  split across {len(self.latent_splits)} levels",
            f"  n_gauges={self.n_gauges}  (gauge-separable architecture)",
        ]
        offset = 0
        for i, (d, ns) in enumerate(zip(self.latent_splits, self.nside_levels)):
            npix = 12 * ns ** 2
            feat = self.feature_channels[i]
            lines.append(
                f"  level {i}: z[{offset}:{offset+d}]  ({d} dims)"
                f"  ←  nside={ns}, npix={npix}"
                f"  intermediate_channels={self.n_gauges}x{feat}={self.n_gauges*feat}"
            )
            offset += d
        msg = "\n".join(lines)
        print(msg)
        return msg

    # -----------------------------------------------------------------
    def fit(
        self,
        x_train: ArrayLike,
        y_train: ArrayLike,
        x_val:   Optional[ArrayLike] = None,
        y_val:   Optional[ArrayLike] = None,
        n_epoch:    int   = 100,
        batch_size: int   = 16,
        lr:         float = 1e-3,
        weight_decay: float = 1e-6,
        view_epoch:   int   = 10,
        loss_fn:      Optional[Any] = None,
    ) -> Dict[str, List]:
        loss_fn = loss_fn or F.mse_loss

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
        history = {"train_loss": [], "val_loss": []}
        N = x_train.shape[0]

        for epoch in range(1, n_epoch + 1):
            self.train()
            perm       = torch.randperm(N, device=self.device)
            epoch_loss = 0.0
            nb         = 0

            for start in range(0, N, batch_size):
                idx     = perm[start:start + batch_size]
                xb, yb  = x_train[idx], y_train[idx]
                opt.zero_grad()
                loss = loss_fn(self(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                opt.step()
                epoch_loss += loss.item()
                nb += 1

            train_loss = epoch_loss / max(nb, 1)
            val_loss   = None

            if has_val:
                self.eval()
                with torch.no_grad():
                    acc, nbv = 0.0, 0
                    for start in range(0, x_val.shape[0], batch_size):
                        acc  += loss_fn(
                            self(x_val[start:start + batch_size]),
                            y_val[start:start + batch_size],
                        ).item()
                        nbv  += 1
                    val_loss = acc / max(nbv, 1)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch:
                if val_loss is None:
                    print(f"[Epoch {epoch:4d}/{n_epoch}] train={train_loss:.6f}")
                else:
                    print(f"[Epoch {epoch:4d}/{n_epoch}] train={train_loss:.6f}  val={val_loss:.6f}")

        return history

    # -----------------------------------------------------------------
    def get_hparams(self) -> Dict[str, Any]:
        """Return the minimal set of hyperparameters needed to rebuild this model."""
        return {
            "nside":              int(self.nside),
            "in_channels":        self.in_channels,
            "out_channels":       self.out_channels,
            "feature_channels":   list(self.feature_channels),
            "latent_dim":         self.latent_dim,
            "down_mode":          self.down_mode,
            "weight_norm":        self.weight_norm,
            "kernel_sz":          self.kernel_sz,
            "n_gauges":           self.n_gauges,
            "gauge_type":         self.gauge_type,
            "singularity_lonlat": self.singularity_lonlat,
            "ellipsoid":          self.ellipsoid,
            "cross_gauge_mix":    self.cross_gauge_mix,
            "cell_ids":           self._cell_ids.cpu().numpy().tolist() if self._cell_ids is not None else None,
        }

    @staticmethod
    def _json_safe(obj: Any) -> Any:
        """Recursively convert non-JSON-serialisable types."""
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, (list, tuple)):
            return [HealPixAutoEncoder._json_safe(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): HealPixAutoEncoder._json_safe(v) for k, v in obj.items()}
        return str(obj)

    def save_checkpoint(
        self,
        path:              str,
        *,
        history:           Optional[Dict[str, Any]]        = None,
        optimizer:         Optional[torch.optim.Optimizer] = None,
        epoch:             Optional[int]                   = None,
        extra:             Optional[Dict[str, Any]]        = None,
        save_json_sidecar: bool                            = True,
    ) -> str:
        """
        Save a training checkpoint to disk.

        Parameters
        ----------
        path : str
            Destination .pt file path.
        history : dict or None
            Return value from fit().
        optimizer : torch.optim.Optimizer or None
            If provided, its state dict is stored.
        epoch : int or None
            Last completed epoch.
        extra : dict or None
            Any additional metadata.
        save_json_sidecar : bool
            Write a .json summary alongside the .pt file.

        Returns
        -------
        path : str
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        ckpt = {
            "timestamp":       time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_class":     self.__class__.__name__,
            "hparams":         self.get_hparams(),
            "model_state":     {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "epoch":           epoch,
            "history":         history,
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "param_report":    {
                "total":     self.count_parameters(),
                "trainable": self.count_parameters(),
            },
            "versions":        {"torch": torch.__version__, "numpy": np.__version__},
            "rng_state": {
                "torch_cpu":  torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy":      np.random.get_state(),
                "python":     random.getstate(),
            },
            "extra": extra or {},
        }
        torch.save(ckpt, path)

        if save_json_sidecar:
            meta = {k: ckpt[k] for k in (
                "timestamp", "model_class", "hparams", "epoch",
                "history", "versions", "extra", "param_report",
            )}
            json_path = os.path.splitext(path)[0] + ".json"
            with open(json_path, "w") as f:
                json.dump(self._json_safe(meta), f, indent=2)
        return path

    @classmethod
    def from_checkpoint(
        cls,
        path:         str,
        *,
        device:       Optional[torch.device] = None,
        map_location: str                    = "cpu",
        strict:       bool                   = True,
    ) -> Tuple["HealPixAutoEncoder", Dict[str, Any]]:
        """
        Rebuild a HealPixAutoEncoder from a checkpoint created by save_checkpoint().

        Parameters
        ----------
        path : str
            Path to the .pt checkpoint file.
        device : torch.device or None
        map_location : str
        strict : bool

        Returns
        -------
        model : HealPixAutoEncoder
        ckpt  : dict — the full checkpoint dictionary
        """
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        h    = ckpt["hparams"].copy()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        _cell_ids_list = h.get("cell_ids", None)
        _cell_ids = np.array(_cell_ids_list, dtype=np.int64) if _cell_ids_list is not None else None

        model = cls(
            nside             = int(h["nside"]),
            in_channels       = h["in_channels"],
            out_channels      = h["out_channels"],
            feature_channels  = h["feature_channels"],
            latent_dim        = h.get("latent_dim",        48),
            down_mode         = h.get("down_mode",         "smooth"),
            weight_norm       = h.get("weight_norm",       "l1"),
            kernel_sz         = h.get("kernel_sz",         3),
            n_gauges          = h.get("n_gauges",          1),
            gauge_type        = h.get("gauge_type",        "phi"),
            singularity_lonlat= h.get("singularity_lonlat", None),
            ellipsoid         = h.get("ellipsoid",         "WGS84"),
            cross_gauge_mix   = h.get("cross_gauge_mix",   False),
            device            = device,
            cell_ids          = _cell_ids,
        )
        model.load_state_dict(ckpt["model_state"], strict=strict)
        model.to(device)
        return model, ckpt

    def extra_repr(self) -> str:
        region_str = f"region={self.N_cells}/{self.K_full} px, " if self._cell_ids is not None else ""
        return (
            f"nside={self.nside}, depth={len(self.feature_channels)}, "
            f"features={self.feature_channels}, "
            f"{region_str}"
            f"in={self.in_channels}, out={self.out_channels}, "
            f"G={self.n_gauges}, gauge={self.gauge_type!r}, "
            f"latent_dim={self.latent_dim}, "
            f"params={self.count_parameters():,}"
        )
