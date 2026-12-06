import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import healpy as hp

from healpix_analyse.down import HealPixDown
from healpix_analyse.up   import HealPixUp

ArrayLike = Union[np.ndarray, torch.Tensor]


def _find_groups(num_channels: int, max_groups: int = 8) -> int:
    """Largest divisor of num_channels that is <= max_groups."""
    g = min(max_groups, num_channels)
    while num_channels % g != 0:
        g -= 1
    return max(g, 1)


_GRAPH_CACHE: Dict[Tuple[int, bool, int, str, int], Dict[str, torch.Tensor]] = {}


def _build_healpix_graph(
    nside: int,
    *,
    use_second_order: bool = False,
    n_orientation_bins: int = 8,
    orientation_mode: str = "none",
    nest: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Build a fixed HEALPix graph for one resolution level.

    The graph stores first-order neighbours and, optionally, second-order
    neighbours. Edge attributes are defined in the tangent plane of each
    source pixel and can be used to build anisotropic GNN layers.
    """
    cache_key = (nside, use_second_order, n_orientation_bins, orientation_mode, int(nest))
    if cache_key in _GRAPH_CACHE:
        return _GRAPH_CACHE[cache_key]

    npix = hp.nside2npix(nside)
    neigh = hp.get_all_neighbours(nside, np.arange(npix), nest=nest).T.astype(np.int64)

    vec = np.asarray(hp.pix2vec(nside, np.arange(npix), nest=nest)).T.astype(np.float64)
    theta, phi = hp.pix2ang(nside, np.arange(npix), nest=nest)

    e_theta = np.stack([
        np.cos(theta) * np.cos(phi),
        np.cos(theta) * np.sin(phi),
        -np.sin(theta),
    ], axis=-1)
    e_phi = np.stack([
        -np.sin(phi),
        np.cos(phi),
        np.zeros_like(phi),
    ], axis=-1)

    neighbour_sets: List[List[int]] = []
    for i in range(npix):
        first = [int(j) for j in neigh[i].tolist() if j >= 0 and j != i]
        if use_second_order:
            second_set = set()
            for j in first:
                second = hp.get_all_neighbours(nside, j, nest=nest)
                for k in second.tolist():
                    if k >= 0 and k != i and k not in first:
                        second_set.add(int(k))
            nodes = first + sorted(second_set)
        else:
            nodes = first
        neighbour_sets.append(nodes)

    max_deg = max(len(v) for v in neighbour_sets)
    index = np.full((npix, max_deg), -1, dtype=np.int64)
    hop = np.zeros((npix, max_deg), dtype=np.int64)
    dist = np.zeros((npix, max_deg), dtype=np.float32)
    angle = np.zeros((npix, max_deg), dtype=np.float32)
    orient_bin = np.zeros((npix, max_deg), dtype=np.int64)
    mask = np.zeros((npix, max_deg), dtype=np.float32)

    first_neighbour_sets = [set([int(j) for j in neigh[i].tolist() if j >= 0 and j != i]) for i in range(npix)]

    for i in range(npix):
        vi = vec[i]
        et = e_theta[i]
        ep = e_phi[i]
        first_set = first_neighbour_sets[i]

        for col, j in enumerate(neighbour_sets[i]):
            vj = vec[j]
            index[i, col] = j
            hop[i, col] = 1 if j in first_set else 2
            mask[i, col] = 1.0

            dot = np.clip(np.dot(vi, vj), -1.0, 1.0)
            d = math.acos(float(dot))
            delta = vj - dot * vi
            a = float(np.dot(delta, et))
            b = float(np.dot(delta, ep))
            ang = math.atan2(b, a)
            if ang < 0.0:
                ang += 2.0 * math.pi

            dist[i, col] = d
            angle[i, col] = ang
            orient_bin[i, col] = int(math.floor((ang / (2.0 * math.pi)) * n_orientation_bins)) % max(n_orientation_bins, 1)

    graph = {
        "index": torch.from_numpy(index),
        "hop": torch.from_numpy(hop),
        "dist": torch.from_numpy(dist),
        "angle": torch.from_numpy(angle),
        "orient_bin": torch.from_numpy(orient_bin),
        "mask": torch.from_numpy(mask),
    }
    _GRAPH_CACHE[cache_key] = graph
    return graph


class HealPixGraphConv(nn.Module):
    """
    Fixed-graph HEALPix message passing layer.

    The layer supports several options:
      - isotropic aggregation (mean/sum/max)
      - first-order or first+second-order neighbourhoods
      - optional directional weighting using either discrete angle bins
        or continuous edge attributes in the local tangent plane
    """

    def __init__(
        self,
        nside: int,
        in_channels: int,
        out_channels: int,
        *,
        use_second_order: bool = False,
        aggregation: str = "mean",
        gnn_operator: str = "sage",
        orientation_mode: str = "none",
        n_orientation_bins: int = 8,
        use_edge_distance: bool = True,
        nest: bool = True,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        self.nside = int(nside)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.use_second_order = bool(use_second_order)
        self.aggregation = str(aggregation)
        self.gnn_operator = str(gnn_operator)
        self.orientation_mode = str(orientation_mode)
        self.n_orientation_bins = int(n_orientation_bins)
        self.use_edge_distance = bool(use_edge_distance)
        self.nest = bool(nest)
        self.dtype = dtype

        graph = _build_healpix_graph(
            self.nside,
            use_second_order=self.use_second_order,
            n_orientation_bins=self.n_orientation_bins,
            orientation_mode=self.orientation_mode,
            nest=self.nest,
        )
        self.register_buffer("neigh_index", graph["index"].long(), persistent=False)
        self.register_buffer("hop", graph["hop"].long(), persistent=False)
        self.register_buffer("dist", graph["dist"].to(dtype), persistent=False)
        self.register_buffer("angle", graph["angle"].to(dtype), persistent=False)
        self.register_buffer("orient_bin", graph["orient_bin"].long(), persistent=False)
        self.register_buffer("mask", graph["mask"].to(dtype), persistent=False)

        self.lin_self = nn.Conv1d(self.in_channels, self.out_channels, kernel_size=1)
        self.lin_neigh = nn.Conv1d(self.in_channels, self.out_channels, kernel_size=1)

        if self.gnn_operator == "gated":
            self.gate_proj = nn.Conv1d(self.in_channels, self.out_channels, kernel_size=1)
        else:
            self.gate_proj = None

        if self.orientation_mode == "discrete":
            self.orientation_embedding = nn.Embedding(self.n_orientation_bins, self.out_channels)
        else:
            self.orientation_embedding = None

        if self.orientation_mode == "continuous":
            edge_dim = 3 if self.use_edge_distance else 2
            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_dim, self.out_channels),
                nn.SiLU(),
                nn.Linear(self.out_channels, self.out_channels),
            )
        else:
            self.edge_mlp = None

        if self.use_second_order:
            self.hop_embedding = nn.Embedding(3, self.out_channels)
        else:
            self.hop_embedding = None

        if device is not None:
            self.to(device)

    def _gather_neighbours(self, x: torch.Tensor) -> torch.Tensor:
        """Gather neighbour features into shape (B, C, Npix, Nneigh)."""
        bsz, channels, npix = x.shape
        pad = torch.zeros(bsz, channels, 1, device=x.device, dtype=x.dtype)
        x_pad = torch.cat([x, pad], dim=-1)
        gather_idx = self.neigh_index.clamp(min=0, max=npix).to(x.device)
        neigh = x_pad[:, :, gather_idx]
        neigh = neigh * self.mask.to(x.device).unsqueeze(0).unsqueeze(0)
        return neigh

    def _edge_weights(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Return optional per-edge, per-output-channel multiplicative weights."""
        bsz = x.shape[0]
        npix, nneigh = self.neigh_index.shape
        device = x.device
        dtype = x.dtype

        weights = torch.ones(bsz, self.out_channels, npix, nneigh, device=device, dtype=dtype)

        if self.use_edge_distance:
            weights = weights / (1.0 + self.dist.to(device).unsqueeze(0).unsqueeze(0))

        if self.orientation_mode == "discrete":
            emb = self.orientation_embedding(self.orient_bin.to(device))
            emb = torch.sigmoid(emb).permute(2, 0, 1).unsqueeze(0)
            weights = weights * emb
        elif self.orientation_mode == "continuous":
            angle = self.angle.to(device)
            feats = [torch.cos(angle), torch.sin(angle)]
            if self.use_edge_distance:
                feats = [self.dist.to(device)] + feats
            edge_feat = torch.stack(feats, dim=-1)
            gates = self.edge_mlp(edge_feat).permute(2, 0, 1).unsqueeze(0)
            weights = weights * torch.sigmoid(gates)

        if self.hop_embedding is not None:
            hop_emb = self.hop_embedding(self.hop.to(device)).permute(2, 0, 1).unsqueeze(0)
            weights = weights * torch.sigmoid(hop_emb)

        return weights * self.mask.to(device).unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("HealPixGraphConv expects input shape (B, C, Npix).")

        x_self = self.lin_self(x)
        neigh = self._gather_neighbours(x)

        bsz, _, npix, nneigh = neigh.shape
        neigh_2d = neigh.reshape(bsz, self.in_channels, npix * nneigh)
        neigh_msg = self.lin_neigh(neigh_2d).reshape(bsz, self.out_channels, npix, nneigh)

        edge_w = self._edge_weights(x)
        neigh_msg = neigh_msg * edge_w

        if self.gnn_operator == "gated":
            neigh_gate = self.gate_proj(neigh_2d).reshape(bsz, self.out_channels, npix, nneigh)
            neigh_msg = neigh_msg * torch.sigmoid(neigh_gate)

        mask = self.mask.to(x.device).unsqueeze(0).unsqueeze(0)
        if self.aggregation == "sum":
            agg = neigh_msg.sum(dim=-1)
        elif self.aggregation == "max":
            neg_inf = torch.finfo(neigh_msg.dtype).min
            masked = torch.where(mask > 0, neigh_msg, neg_inf)
            agg = masked.max(dim=-1).values
            agg = torch.where(torch.isfinite(agg), agg, torch.zeros_like(agg))
        else:
            denom = mask.sum(dim=-1).clamp(min=1.0)
            agg = neigh_msg.sum(dim=-1) / denom

        if self.gnn_operator == "gcn":
            # GCN (Kipf & Welling): symmetric normalization by (degree + 1).
            # The self-loop is counted as one extra neighbour, so the
            # denominator is the effective degree + 1 rather than degree alone.
            degree = self.mask.to(x.device).sum(dim=-1)              # (npix,)
            norm = (degree + 1.0).clamp(min=1.0)                     # (npix,)
            norm = norm.unsqueeze(0).unsqueeze(0)                     # (1, 1, npix)
            out = (x_self + agg) / norm
        else:
            # GraphSAGE: separate linear projections for self and neighbours,
            # no degree normalisation.
            out = x_self + agg

        return out


class HealPixGraphDoubleConv(nn.Module):
    """Two graph convolutions with non-linearity and normalisation."""

    def __init__(self, in_channels: int, out_channels: int, *, nside: int, **kwargs: Any):
        super().__init__()
        self.conv1 = HealPixGraphConv(nside=nside, in_channels=in_channels, out_channels=out_channels, **kwargs)
        self.conv2 = HealPixGraphConv(nside=nside, in_channels=out_channels, out_channels=out_channels, **kwargs)
        self.norm1 = nn.GroupNorm(num_groups=_find_groups(out_channels), num_channels=out_channels)
        self.norm2 = nn.GroupNorm(num_groups=_find_groups(out_channels), num_channels=out_channels)
        self.act = nn.GELU()

        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act(x + residual)
        return x


class HealPixGNNAutoEncoder(nn.Module):
    """
    HEALPix autoencoder based on fixed-graph message passing.

    The public API mirrors the existing gauge-equivariant autoencoder:
      - same encode / decode / forward methods
      - same predict / predict_latent / fit helpers
      - same latent multi-scale design

    Additional optional arguments let the user choose the graph operator,
    the neighbourhood order and the type of directional weighting.
    """

    def __init__(
        self,
        nside: int,
        in_channels: int,
        out_channels: int,
        feature_channels: List[int],
        *,
        latent_dim: int = 48,
        down_mode: str = "smooth",
        weight_norm: str = "l1",
        kernel_sz: int = 3,
        n_gauges: int = 1,
        gauge_type: str = "phi",
        singularity_lonlat: Optional[Any] = None,
        ellipsoid: str = "WGS84",
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        gnn_operator: str = "sage",
        aggregation: str = "mean",
        use_second_order: bool = False,
        orientation_mode: str = "none",
        n_orientation_bins: int = 8,
        use_edge_distance: bool = True,
        nest: bool = True,
    ):
        super().__init__()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.dtype = dtype

        self.nside = int(nside)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.feature_channels = list(feature_channels)
        self.latent_dim = int(latent_dim)
        self.requested_latent_dim = int(latent_dim)
        self.unet_mode = self.latent_dim < 0
        self.down_mode = str(down_mode)
        self.weight_norm = str(weight_norm)
        self.kernel_sz = int(kernel_sz)
        self.n_gauges = int(n_gauges)
        self.gauge_type = str(gauge_type)
        self.singularity_lonlat = singularity_lonlat
        self.ellipsoid = str(ellipsoid)

        self.gnn_operator = str(gnn_operator)
        self.aggregation = str(aggregation)
        self.use_second_order = bool(use_second_order)
        self.orientation_mode = str(orientation_mode)
        self.n_orientation_bins = int(n_orientation_bins)
        self.use_edge_distance = bool(use_edge_distance)
        self.nest = bool(nest)

        if len(self.feature_channels) < 1:
            raise ValueError("feature_channels must have at least one level.")

        self.nside_levels = [self.nside]
        tmp = self.nside
        for _ in range(len(self.feature_channels) - 1):
            tmp //= 2
            if tmp < 1:
                raise ValueError("Too many levels in feature_channels for the given nside.")
            self.nside_levels.append(tmp)

        n_levels = len(self.feature_channels)
        L = n_levels - 1

        # latent_dim > 0  ->  compressed multi-scale latent code
        # latent_dim < 0  ->  "pure U-Net" mode: no compression, encoder
        #                     feature maps are passed as identity skip connections.
        self.latent_splits: List[int] = []
        if self.unet_mode:
            for i in range(n_levels):
                ns = self.nside_levels[i]
                npix = 12 * ns ** 2
                ch = self.n_gauges * self.feature_channels[i]
                self.latent_splits.append(ch * npix)
            self.latent_dim = sum(self.latent_splits)
        else:
            raw_weights = [math.log2(12 * ns ** 2 + 1) for ns in self.nside_levels]
            total_w = sum(raw_weights)
            remainder = self.latent_dim
            for k, w in enumerate(raw_weights):
                if k < n_levels - 1:
                    d = max(2, round(self.latent_dim * w / total_w))
                    self.latent_splits.append(d)
                    remainder -= d
                else:
                    self.latent_splits.append(max(2, remainder))
            # Adjustment if rounding caused mismatch
            diff = self.latent_dim - sum(self.latent_splits)
            self.latent_splits[-1] += diff

        def _graph_kwargs(lvl_nside: int) -> Dict[str, Any]:
            return dict(
                nside=lvl_nside,
                use_second_order=self.use_second_order,
                aggregation=self.aggregation,
                gnn_operator=self.gnn_operator,
                orientation_mode=self.orientation_mode,
                n_orientation_bins=self.n_orientation_bins,
                use_edge_distance=self.use_edge_distance,
                nest=self.nest,
                device=self.device,
                dtype=self.dtype,
            )

        self.enc_convs = nn.ModuleList()
        self.down_ops = nn.ModuleList()
        self.scale_to_latent = nn.ModuleList()

        first_out_ch = self.n_gauges * self.feature_channels[0]
        self.enc_convs.append(
            HealPixGraphDoubleConv(
                in_channels=self.in_channels,
                out_channels=first_out_ch,
                **_graph_kwargs(self.nside_levels[0]),
            )
        )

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
            in_ch = self.n_gauges * self.feature_channels[i]
            out_ch = self.n_gauges * self.feature_channels[i + 1]
            self.enc_convs.append(
                HealPixGraphDoubleConv(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    **_graph_kwargs(self.nside_levels[i + 1]),
                )
            )

        # Per-level projection: feature map → z_i  (Identity in U-Net mode)
        for i in range(n_levels):
            ns = self.nside_levels[i]
            npix = 12 * ns ** 2
            ch = self.n_gauges * self.feature_channels[i]
            flat_dim = ch * npix
            if self.unet_mode:
                self.scale_to_latent.append(nn.Identity())
            else:
                self.scale_to_latent.append(nn.Linear(flat_dim, self.latent_splits[i]))

        self.scale_from_latent = nn.ModuleList()
        self.up_ops = nn.ModuleList()
        self.dec_convs = nn.ModuleList()

        # Per-level projection: z_i → feature map  (Identity in U-Net mode)
        for i in range(n_levels):
            ns = self.nside_levels[i]
            npix = 12 * ns ** 2
            ch = self.n_gauges * self.feature_channels[i]
            flat_dim = ch * npix
            if self.unet_mode:
                self.scale_from_latent.append(nn.Identity())
            else:
                self.scale_from_latent.append(nn.Linear(self.latent_splits[i], flat_dim))

        for j in range(L):
            enc_lvl = L - 1 - j
            fine_nside = self.nside_levels[enc_lvl]
            # HealPixUp(nside_in) produces nside_out = nside_in*2 = fine_nside
            self.up_ops.append(HealPixUp(nside_in=fine_nside // 2, device=self.device))

            in_ch = self.n_gauges * self.feature_channels[enc_lvl + 1]
            out_ch = self.n_gauges * self.feature_channels[enc_lvl]
            self.dec_convs.append(
                HealPixGraphDoubleConv(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    **_graph_kwargs(fine_nside),
                )
            )

        final_ch = self.n_gauges * self.feature_channels[0]
        self.out_conv = nn.Conv1d(final_ch, self.out_channels, kernel_size=1)

        self.to(self.device)

    @staticmethod
    def _apply_down(down_op: HealPixDown, feat: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """HealPixDown expects [B, N]; flatten channels then reshape back."""
        bsz, channels, npix = feat.shape
        y, cell_ids = down_op(feat.reshape(bsz * channels, npix))
        npix_out = y.shape[-1]
        return y.reshape(bsz, channels, npix_out), cell_ids

    @staticmethod
    def _apply_up(up_op: HealPixUp, feat: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """HealPixUp expects [B, N]; flatten channels then reshape back."""
        bsz, channels, npix = feat.shape
        y, cell_ids = up_op(feat.reshape(bsz * channels, npix))
        npix_out = y.shape[-1]
        return y.reshape(bsz, channels, npix_out), cell_ids

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        feat = x
        z_parts: List[torch.Tensor] = []

        for i in range(len(self.enc_convs)):
            feat = self.enc_convs[i](feat)
            bsz = feat.shape[0]
            z_i = self.scale_to_latent[i](feat.reshape(bsz, -1))
            z_parts.append(z_i)
            if i < len(self.down_ops):
                feat, _ = self._apply_down(self.down_ops[i], feat)

        return torch.cat(z_parts, dim=-1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.to(self.device)
        bsz = z.shape[0]
        n_levels = len(self.feature_channels)
        L = n_levels - 1
        z_parts = torch.split(z, self.latent_splits, dim=-1)

        deepest = n_levels - 1
        ns = self.nside_levels[deepest]
        npix = 12 * ns ** 2
        ch = self.n_gauges * self.feature_channels[deepest]
        x_dec = self.scale_from_latent[deepest](z_parts[deepest]).view(bsz, ch, npix)

        for j in range(L):
            x_dec, _ = self._apply_up(self.up_ops[j], x_dec)
            x_dec = self.dec_convs[j](x_dec)

            enc_lvl = L - 1 - j
            ns_j = self.nside_levels[enc_lvl]
            npix_j = 12 * ns_j ** 2
            ch_j = self.n_gauges * self.feature_channels[enc_lvl]
            scale_inject = self.scale_from_latent[enc_lvl](z_parts[enc_lvl]).view(bsz, ch_j, npix_j)
            x_dec = x_dec + scale_inject

        return self.out_conv(x_dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        z = self.encode(x)
        return self.decode(z)

    def predict_latent(self, x: ArrayLike, batch_size: int = 16) -> torch.Tensor:
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        x = x.float()

        self.eval()
        zs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                xb = x[start:start + batch_size].to(self.device)
                zs.append(self.encode(xb).cpu())
        return torch.cat(zs, dim=0)

    def predict(self, x: ArrayLike, batch_size: int = 16) -> torch.Tensor:
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        x = x.float()

        self.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                xb = x[start:start + batch_size].to(self.device)
                preds.append(self(xb).cpu())
        return torch.cat(preds, dim=0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def latent_structure(self) -> str:
        """Print the multi-scale latent layout for debugging."""
        mode = "pure_unet" if self.unet_mode else "compressed_latent"
        lines = [f"Latent dim = {self.latent_dim}  split across {len(self.latent_splits)} levels (mode={mode}):"]
        offset = 0
        for i, (d, ns) in enumerate(zip(self.latent_splits, self.nside_levels)):
            npix = 12 * ns ** 2
            ch = self.n_gauges * self.feature_channels[i]
            lines.append(
                f"  level {i}: z[{offset}:{offset + d}]  "
                f"({d} dims)  ←  nside={ns}, npix={npix}, channels={ch}"
            )
            offset += d
        msg = "\n".join(lines)
        print(msg)
        return msg

    def fit(
        self,
        x_train: ArrayLike,
        y_train: ArrayLike,
        x_val: Optional[ArrayLike] = None,
        y_val: Optional[ArrayLike] = None,
        n_epoch: int = 100,
        batch_size: int = 16,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        view_epoch: int = 10,
        loss_fn: Optional[Any] = None,
    ) -> Dict[str, List]:
        loss_fn = loss_fn or F.mse_loss

        def _to_tensor(arr: ArrayLike) -> torch.Tensor:
            if not torch.is_tensor(arr):
                arr = torch.from_numpy(np.asarray(arr))
            return arr.float().to(self.device)

        x_train = _to_tensor(x_train)
        y_train = _to_tensor(y_train)

        has_val = (x_val is not None) and (y_val is not None)
        if has_val:
            x_val = _to_tensor(x_val)
            y_val = _to_tensor(y_val)

        opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        history = {"train_loss": [], "val_loss": []}
        n_train = x_train.shape[0]

        for epoch in range(1, n_epoch + 1):
            self.train()
            perm = torch.randperm(n_train, device=self.device)
            epoch_loss = 0.0
            nbatches = 0

            for start in range(0, n_train, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = x_train[idx], y_train[idx]

                opt.zero_grad()
                pred = self(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                opt.step()

                epoch_loss += float(loss.item())
                nbatches += 1

            train_loss = epoch_loss / max(nbatches, 1)
            val_loss = None

            if has_val:
                self.eval()
                with torch.no_grad():
                    acc = 0.0
                    nbv = 0
                    for start in range(0, x_val.shape[0], batch_size):
                        xb = x_val[start:start + batch_size]
                        yb = y_val[start:start + batch_size]
                        acc += float(loss_fn(self(xb), yb).item())
                        nbv += 1
                    val_loss = acc / max(nbv, 1)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch:
                if val_loss is None:
                    print(f"[Epoch {epoch:4d}/{n_epoch}] train={train_loss:.6f}")
                else:
                    print(f"[Epoch {epoch:4d}/{n_epoch}] train={train_loss:.6f} val={val_loss:.6f}")

        return history


# Drop-in alias for pipelines that expect the original class name.
HealPixAutoEncoder = HealPixGNNAutoEncoder
