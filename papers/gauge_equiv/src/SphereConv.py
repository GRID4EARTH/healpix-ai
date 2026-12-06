import torch
import torch.nn as nn
import torch.nn.functional as F
from SphericalStencil import SphericalStencil
import numpy as np

def Build_Conv_Healpix_Matrix(nside, kernel_sz, n_gauges):
    """
    Construit une matrice clairsemée M de géométrie pure pour une convolution
    sphérique sur une sphère HEALPix complète.

    Paramètres
    ----------
    nside : int
        Résolution HEALPix.
    kernel_sz : int
        Taille du noyau (p.ex. 3 pour un noyau 3x3).
    n_gauges : int
        Nombre de jauges G.

    Retourne
    --------
    weights : torch.Tensor
        Les valeurs non nulles de M.
    indices : torch.LongTensor
        Les indices [2, nnz] de M.
    size : tuple
        La taille de la matrice M : (N, P_tot * N)
        avec N = 12*nside^2, P_tot = kernel_sz^2 * n_gauges.
    """

    N = 12 * nside * nside
    P = kernel_sz * kernel_sz
    G = max(1, int(n_gauges))

    # On construit un stencil sur la sphère entière, avec G jauges.
    # L'initialisation avec cell_ids=np.arange(N) déclenche automatiquement
    # prepare_torch(..., G) et bind_support_torch_multi (si G>1).
    stencil = SphericalStencil(
        nside=nside,
        kernel_sz=kernel_sz,
        nest=True,
        gauge_type="phi",
        n_gauges=G,
        cell_ids=np.arange(N, dtype=np.int64),
        device="cuda:0",        # peu importe ici, on recastera dans SphereConvolSharedGauge
        dtype=torch.float64,
    )

    # Récupération des indices/poids de voisinage par jauge.
    # Pour G>1 : (G, 4, K*P)
    # Pour G==1 : on n'a que pos_safe_t / w_norm_t -> on les met sous forme (1, 4, K*P)
    if G > 1:
        pos_multi = stencil.pos_safe_t_multi  # (G, 4, N*P)
        w_multi = stencil.w_norm_t_multi      # (G, 4, N*P)
    else:
        pos_multi = stencil.pos_safe_t[None, ...]  # (1, 4, N*P)
        w_multi = stencil.w_norm_t[None, ...]      # (1, 4, N*P)

    # Par sécurité
    assert pos_multi.shape[0] == G
    _, _, MP = pos_multi.shape
    assert MP == N * P, "Incohérence : deuxième dimension doit être N*P."

    device = pos_multi.device
    # On travaille en double pour l'instant, SphereConvolSharedGauge recastera.
    w_multi = w_multi.to(device=device)

    rows_all = []
    cols_all = []
    vals_all = []

    # indices des pixels 0..N-1
    k_idx = torch.arange(N, device=device, dtype=torch.long)  # [N]

    # Pour chaque jauge g et chaque position p du noyau, on crée un bloc de colonnes
    # correspondant aux N pixels cibles.
    #
    # Colonne globale (par pixel) : col = (g*P + p) * N + k
    #
    # Les 4 voisins de (g, p, k) sont dans :
    #   m_index = k*P + p
    #   rows = pos_multi[g, :, m_index]
    #   vals = w_multi[g, :, m_index]
    for g in range(G):
        pos_g = pos_multi[g]  # [4, N*P]
        w_g = w_multi[g]      # [4, N*P]

        for p in range(P):
            # indices dans la seconde dimension [0..N*P-1] => k*P + p
            m_indices = k_idx * P + p  # [N]

            # voisins et poids : [4, N]
            rows_gp = pos_g[:, m_indices]  # [4, N]
            vals_gp = w_g[:, m_indices]    # [4, N]

            # colonnes pour cette jauge / position
            col_base = (g * P + p) * N
            cols_gp = col_base + k_idx  # [N]

            # On répète cols_gp sur les 4 voisins
            cols_gp = cols_gp.unsqueeze(0).expand(4, N)  # [4, N]

            rows_all.append(rows_gp.reshape(-1))
            cols_all.append(cols_gp.reshape(-1))
            vals_all.append(vals_gp.reshape(-1))

    rows = torch.cat(rows_all, dim=0)  # [4 * G * P * N]
    cols = torch.cat(cols_all, dim=0)  # [4 * G * P * N]
    vals = torch.cat(vals_all, dim=0)  # [4 * G * P * N]

    indices = torch.stack([rows, cols], dim=0)  # [2, nnz]

    P_tot = P * G
    size = (N, P_tot * N)

    return vals, indices, size

class SphereConvolSharedGauge(nn.Module):
    """
    Spherical convolution on a full HEALPix sphere with shared kernel
    across G gauges.

    Geometry is encoded in a fixed sparse matrix M built once for
    (nside, kernel_sz, n_gauges). The kernel parameters do *not*
    depend on G.

    Input:
        x : [B, C_in, N]  (N = 12 * nside^2, nested ordering)

    Output:
        y : [B, G, C_out, N]
            G = n_gauges (number of spherical gauges / orientations)
    """

    def __init__(
        self,
        nside: int,
        in_channels: int,
        out_channels: int,
        kernel_sz: int = 3,
        n_gauges: int = 1,
        device=None,
        dtype=torch.float32,
        kernel=None,
    ):
        super().__init__()

        self.nside = int(nside)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_sz = int(kernel_sz)
        self.G = int(max(1, n_gauges))  # number of gauges

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        # -----------------------------------------
        # 1) Build sparse geometry matrix M
        # -----------------------------------------

        # We reuse your helper to build the HEALPix conv matrix
        # Build_Conv_Healpix_Matrix(nside, kernel_sz, n_gauges)
        # must return (weights, indices, size)
        self.M_weights, self.M_indices, self.M_size = Build_Conv_Healpix_Matrix(
            self.nside,
            self.kernel_sz,
            self.G,
        )

        # Register indices & values as buffers (move with .to(device))
        self.register_buffer("M_indices_buf", self.M_indices)
        self.register_buffer("M_values_buf", self.M_weights)

        # Deduce geometry sizes
        N = self.M_size[0]            # number of pixels (should be 12*nside^2)
        P_tot = self.M_size[1] // N   # total stencil size = P * G
        self.N = int(N)
        self.P_tot = int(P_tot)
        self.P = self.kernel_sz * self.kernel_sz
        
        self.M = self._build_sparse_M(device,dtype)
        
        assert self.P_tot % self.G == 0, (
            f"P_tot={self.P_tot} is not divisible by G={self.G}. "
            "Check Build_Conv_Healpix_Matrix for n_gauges>1."
        )
        assert self.P_tot == self.P * self.G, (
            f"Expected P_tot={self.P * self.G}, got {self.P_tot}"
        )

        # -----------------------------------------
        # 2) Learnable kernel shared across gauges
        # -----------------------------------------
        # Only kernel_sz*kernel_sz positions, independent of G.
        if kernel is None:
            self.kernel = nn.Parameter(
                torch.randn(self.in_channels, self.out_channels, self.P, device=device, dtype=dtype) * 0.02
            )
        else:
            self.kernel = nn.Parameter(kernel)

        self.to(self.device)

    def _build_sparse_M(self, device, dtype):
        """
        Rebuild the sparse COO matrix M on the correct device/dtype.

        M : [N, P_tot * N]
        """
        return torch.sparse_coo_tensor(
            self.M_indices_buf.to(device=device),
            self.M_values_buf.to(device=device,dtype=dtype),
            size=self.M_size,
            device=device,
            dtype=dtype,
        ).coalesce().to_sparse_csr().to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, C_in, N]  (full-sphere HEALPix, nested)

        Returns
        -------
        y : [B, G, C_out, N]
            G = number of gauges
        """
        x = x.to(self.device)
        B, Cin, N = x.shape
        assert Cin == self.in_channels, (
            f"SphereConvolSharedGauge: expected C_in={self.in_channels}, got {Cin}"
        )
        assert N == self.N, (
            f"SphereConvolSharedGauge: expected N={self.N}, got {N}"
        )

        # x @ M : [B, C_in, N] @ [N, P_tot*N] -> [B, C_in, P_tot*N]
        v = torch.matmul(x, self.M)  # dense result

        # Reshape into patches: [B, C_in, P_tot, N]
        v = v.view(B, Cin, self.P_tot, N)  # [B, C_in, P*G, N]

        # Split gauges: [B, C_in, G, P, N]
        v = v.view(B, Cin, self.G, self.P, N)

        # Apply the SAME kernel to each gauge:
        #   v: [B, C_in, G, P, N]
        #   kernel: [C_in, C_out, P]
        # Target y_g: [B, G, C_out, N]
        #   y[b, g, o, n] = sum_{c,k} v[b,c,g,k,n] * kernel[c,o,k]
        y = torch.einsum("bcgkn,cok->bgon", v, self.kernel)

        return y
        
class SphereGaugeMixer(nn.Module):
    """
    Learnable gauge mixing: Conv1d(G*C_out -> C_out).
    This mixes ONLY channels (not space), preserving HEALPix geometry.
    """

    def __init__(self, G: int, C_out: int):
        super().__init__()
        self.G = G
        self.C_out = C_out
        self.mix = nn.Conv1d(G * C_out, C_out, kernel_size=1)

        # Orthogonal init for stability
        nn.init.orthogonal_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, y_raw: torch.Tensor) -> torch.Tensor:
        """
        y_raw : [B, G*C_out, N]
        return: [B, C_out, N]
        """
        return self.mix(y_raw)

class SphereDoubleConvGeo(nn.Module):
    """
    Double spherical convolution with gauge expansion.

    Design:
    -------
    - One shared spherical kernel
    - G rotated responses are concatenated as channels
    - NO gauge mixing
    - Number of parameters independent of n_gauges

    Input:
        x : [B, Cin, K]

    Output:
        y : [B, G*Cout, K]
    """

    def __init__(
        self,
        nside,
        in_channels,
        out_channels,
        kernel_sz,
        n_gauges=1,
        groups=8,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()

        self.nside = int(nside)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_sz = int(kernel_sz)
        self.G = int(n_gauges)
        self.P = kernel_sz * kernel_sz

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        # -------------------------------------------------
        # Shared spherical stencil (handles multi-gauge)
        # -------------------------------------------------
        self.stencil = SphericalStencil(
            nside=self.nside,
            kernel_sz=self.kernel_sz,
            n_gauges=self.G,
            nest=True,
            cell_ids=np.arange(12*nside**2),
            device=self.device,
            dtype=self.dtype,
        )

        # -------------------------------------------------
        # Shared kernels (DO NOT depend on G)
        # -------------------------------------------------
        self.W1 = nn.Parameter(
            0.02 * torch.randn(in_channels, out_channels, self.P, device=device, dtype=dtype)
        )
        self.W2 = nn.Parameter(
            0.02 * torch.randn(out_channels * self.G, out_channels, self.P, device=device, dtype=dtype)
        )

        # -------------------------------------------------
        # Normalization
        # Channels ARE expanded by G
        # -------------------------------------------------
        C1 = out_channels * self.G
        C2 = out_channels * self.G

        g1 = min(groups, C1)
        while C1 % g1 != 0:
            g1 -= 1

        g2 = min(groups, C2)
        while C2 % g2 != 0:
            g2 -= 1

        self.norm1 = nn.GroupNorm(g1, C1)
        self.norm2 = nn.GroupNorm(g2, C2)

        self.to(self.device)

    # -------------------------------------------------
    # Forward
    # -------------------------------------------------
    def forward(self, x):
        """
        x : [B, Cin, K]
        """
        B, Cin, K = x.shape
        x = x.to(self.device)

        # First spherical conv → gauge expansion
        y1 = self.stencil.Convol_torch(x, self.W1)  # [B, G*Cout, K]
        y1 = self.norm1(y1)
        y1 = F.relu(y1, inplace=True)

        # Second spherical conv (still gauge-expanded)
        y2 = self.stencil.Convol_torch(y1, self.W2)  # [B, G*Cout, K]
        y2 = self.norm2(y2)
        y2 = F.relu(y2, inplace=True)

        return y2

'''
class SphereDoubleConvGeo(nn.Module):
    """
    Spherical DoubleConv with multi-gauge geometry but shared kernels.

    Pipeline:
        1) SphereConvolSharedGauge -> [B, G, C_out, N]
        2) concat gauges -> [B, G*C_out, N]
        3) SphereGaugeMixer(G*C_out -> C_out)
        4) GroupNorm + ReLU
        5) repeat 1-4 for second conv

    Total kernel params:
        Conv1: C_in * C_out * K^2
        Conv2: C_out * C_out * K^2
    which do NOT depend on G. Only the gauge mixers add
    a small overhead: 2 * (C_out * (G*C_out) + C_out).
    """

    def __init__(
        self,
        nside: int,
        in_channels: int,
        out_channels: int,
        kernel_sz: int = 3,
        n_gauges: int = 1,
        groups: int = 4,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()

        self.nside = int(nside)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_sz = int(kernel_sz)
        self.G = int(max(1, n_gauges))

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        # ------------------------------------------------
        # First spherical conv (shared kernel across G)
        # ------------------------------------------------
        self.sconv1 = SphereConvolSharedGauge(
            nside=self.nside,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_sz=self.kernel_sz,
            n_gauges=self.G,
            device=self.device,
            dtype=self.dtype,
        )
        #self.mix1 = SphereGaugeMixer(self.G, self.out_channels)

        # ------------------------------------------------
        # Second spherical conv (same idea)
        # ------------------------------------------------
        self.sconv2 = SphereConvolSharedGauge(
            nside=self.nside,
            in_channels=self.out_channels*self.G,   # after mix1
            out_channels=self.out_channels,
            kernel_sz=self.kernel_sz,
            n_gauges=self.G,
            device=self.device,
            dtype=self.dtype,
        )
        #self.mix2 = SphereGaugeMixer(self.G, self.out_channels)

        # ------------------------------------------------
        # GroupNorm (on C_out) + ReLU
        # ------------------------------------------------
        gn_groups = min(groups, self.out_channels*self.G)
        while self.out_channels % gn_groups != 0 and gn_groups > 1:
            gn_groups //= 2
        if gn_groups <= 0:
            gn_groups = 1
        self.gn_groups = gn_groups

        self.norm1 = nn.GroupNorm(self.gn_groups, self.out_channels*self.G)
        self.norm2 = nn.GroupNorm(self.gn_groups, self.out_channels*self.G)

        self.to(self.device)


    def forward(self, x):
        """
        x : [B, C_in, N]
        """
        B, Cin, N = x.shape
        assert Cin == self.in_channels, f"Expected {self.in_channels} channels, got {Cin}"

        # ------------------------------------------------
        # 1) First spherical convolution (shared kernel)
        # ------------------------------------------------
        y1_g = self.sconv1(x)      # [B, G, C_out, N]

        # Flatten gauges into channels: [B, G*C_out, N]
        # ⚠️ utiliser reshape (ou contiguous() + view)
        y1_flat = y1_g.reshape(B, self.G * self.out_channels, N)
        # ou, si tu préfères :
        # y1_flat = y1_g.contiguous().view(B, self.G * self.out_channels, N)

        # Gauge mixing + norm + relu: [B, C_out, N]
        #y1 = self.mix1(y1_flat)    # [B, C_out, N]
        y1 = self.norm1(y1_flat)
        y1 = F.relu(y1, inplace=True)

        # ------------------------------------------------
        # 2) Second spherical convolution (shared kernel)
        # ------------------------------------------------
        y2_g = self.sconv2(y1)     # [B, G, C_out, N]

        # Flatten gauges again
        y2_flat = y2_g.reshape(B, self.G * self.out_channels, N)
        # ou : y2_flat = y2_g.contiguous().view(B, self.G * self.out_channels, N)

        #y2 = self.mix2(y2_flat)    # [B, C_out, N]
        y2 = self.norm2(y2_flat)
        y2 = F.relu(y2, inplace=True)

        return y2
 '''   
