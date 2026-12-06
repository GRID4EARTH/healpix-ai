import torch
import torch.nn as nn
import numpy as np

from SphereDownGeo import SphereDownGeo


class SphereUpGeo(nn.Module):
    """
    Geometric HEALPix upsampling operator.

    Base definition:
        x_up = M^T @ x
    where M is the downsampling matrix from SphereDownGeo.

    Important: M^T alone is the *adjoint* of the down operator, but it does
    not guarantee amplitude preservation (down->up typically attenuates peaks).

    We provide optional diagonal normalizations that are cheap and usually
    improve "round-trip" consistency:
      - up_norm="adjoint":      x_up = M^T x
      - up_norm="col_l1":       x_up = (M^T x) / col_sum
                                where col_sum[i] = sum_k M[k,i]
                                => if down uses L1 rows, then constant fields
                                   are preserved by up as well.
      - up_norm="diag_l2":      x_up = (M^T x) / diag(M^T M)
                                where diag[i] = sum_k M[k,i]^2
                                => corrects local amplitude in a least-squares
                                   diagonal-preconditioner sense.

    Notes:
      - This class assumes *linear* downsampling ("smooth"). For maxpool, there
        is no linear transpose; you would need unpool indices instead.
    """

    def __init__(
        self,
        nside_out: int,
        radius_deg: float | None = None,
        sigma_deg: float | None = None,
        weight_norm: str = "l1",
        up_norm: str = "col_l1",
        eps: float = 1e-12,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        self.nside_out = int(nside_out)
        assert (self.nside_out & (self.nside_out - 1)) == 0, "nside_out must be a power of 2."
        self.nside_in = self.nside_out * 2

        self.N_out = 12 * self.nside_out * self.nside_out
        self.N_in = 12 * self.nside_in * self.nside_in

        up_norm = str(up_norm).lower().strip()
        if up_norm not in ("adjoint", "col_l1", "diag_l2"):
            raise ValueError("up_norm must be 'adjoint', 'col_l1', or 'diag_l2'.")
        self.up_norm = up_norm
        self.eps = float(eps)

        # Build the DOWN operator at fine resolution (nside_in -> nside_out)
        # and reuse its sparse matrix M.
        tmp_down = SphereDownGeo(
            nside_in=self.nside_in,
            mode="smooth",
            radius_deg=radius_deg,
            sigma_deg=sigma_deg,
            weight_norm=weight_norm,
            device=self.device,
            dtype=self.dtype,
        )

        M_down = torch.sparse_coo_tensor(
            tmp_down.M_indices,
            tmp_down.M_values,
            size=(tmp_down.N_out, tmp_down.N_in),
            device=self.device,
            dtype=self.dtype,
        ).coalesce()

        # We keep M^T as sparse buffers
        M_up = self._transpose_sparse(M_down)  # [N_in, N_out]
        self.register_buffer("M_indices", M_up.indices())
        self.register_buffer("M_values", M_up.values())
        self.M_size = M_up.size()

        # Precompute diagonal normalizers on the fine grid (length N_in)
        # col_sum[i] = sum_k M_down[k,i]
        # diag_l2[i] = sum_k M_down[k,i]^2  (diag of M^T M)
        idx = M_down.indices()    # [2, nnz] with rows=idx[0], cols=idx[1]
        vals = M_down.values()    # [nnz]

        cols = idx[1]             # fine-grid index i
        col_sum = torch.zeros(self.N_in, device=self.device, dtype=self.dtype)
        col_l2  = torch.zeros(self.N_in, device=self.device, dtype=self.dtype)

        col_sum.scatter_add_(0, cols, vals)
        col_l2.scatter_add_(0, cols, vals * vals)

        self.register_buffer("col_sum", col_sum)
        self.register_buffer("col_l2", col_l2)

        self.cell_ids_in = np.arange(self.N_in, dtype=np.int64)
        self.M_T = torch.sparse_coo_tensor(
            self.M_indices.to(device=self.device),
            self.M_values.to(device=self.device, dtype=self.dtype),
            size=self.M_size,
            device=self.device,
            dtype=self.dtype,
        ).coalesce().to_sparse_csr().to(self.device)

    @staticmethod
    def _transpose_sparse(M: torch.Tensor) -> torch.Tensor:
        M = M.coalesce()
        idx = M.indices()
        vals = M.values()
        R, C = M.size()
        idx_T = torch.stack([idx[1], idx[0]], dim=0)
        return torch.sparse_coo_tensor(idx_T, vals, size=(C, R), device=M.device, dtype=M.dtype).coalesce()

    def forward(self, x: torch.Tensor):
        """
        x: [B, C, N_out]  -> x_up: [B, C, N_in]
        """
        B, C, N_out = x.shape
        assert N_out == self.N_out, f"Expected N_out={self.N_out}, got {N_out}"

        x_bc = x.reshape(B * C, N_out)              # [B*C, N_out]
        x_up_bc_T = torch.sparse.mm(self.M_T, x_bc.T)    # [N_in, B*C]
        x_up = x_up_bc_T.T.reshape(B, C, self.N_in) # [B, C, N_in]

        # Optional diagonal correction
        if self.up_norm == "col_l1":
            denom = self.col_sum.to(device=x.device, dtype=x.dtype).clamp_min(self.eps)
            x_up = x_up / denom.view(1, 1, -1)

        elif self.up_norm == "diag_l2":
            denom = self.col_l2.to(device=x.device, dtype=x.dtype).clamp_min(self.eps)
            x_up = x_up / denom.view(1, 1, -1)

        # up_norm == "adjoint" => do nothing

        return x_up, self.cell_ids_in

'''
class SphereUpGeo(nn.Module):
    """
    Geometric HEALPix upsampling operator (transpose of SphereDownGeo).

    Given an input map x[B, C, N_out] at resolution nside_out (nested, full
    sphere), this module produces a smoothed map x_up[B, C, N_in] at:

        nside_in = 2 * nside_out

    The operation is:

        x_up[b, c, :] = M^T @ x[b, c, :]

    where M is the same downsampling matrix as in SphereDownGeo and
    M^T has shape (N_in, N_out).

    Parameters
    ----------
    nside_out : int
        Coarse HEALPix resolution (nested). Must be a power of 2.
    radius_deg : float or None
        Angular radius used to build the downsampling kernel (same semantics
        as in SphereDownGeo). If None, a default based on fine pixel size is
        used.
    sigma_deg : float or None
        Gaussian width in degrees. If None, sigma_deg = radius_deg / 2.
    device : torch.device or str or None
        Device for the sparse matrix.
    dtype : torch.dtype
        Data type for matrix values.
    """

    def __init__(self,
                 nside_out: int,
                 radius_deg: float | None = None,
                 sigma_deg: float | None = None,
                 device=None,
                 dtype=torch.float32):
        super().__init__()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        self.nside_out = int(nside_out)
        assert (self.nside_out & (self.nside_out - 1)) == 0, "nside_out must be a power of 2."
        self.nside_in = self.nside_out * 2
        assert self.nside_in <= 8192, "nside_in is very large, be careful with memory."

        self.N_out = 12 * self.nside_out * self.nside_out
        self.N_in = 12 * self.nside_in * self.nside_in

        # We reuse exactly the same logic as SphereDownGeo to build M,
        # then immediately transpose it.
        tmp_down = SphereDownGeo(
            nside_in=self.nside_in,
            radius_deg=radius_deg,
            sigma_deg=sigma_deg,
            device=self.device,
            dtype=self.dtype,
        )
        # tmp_down maps from nside_in -> nside_out, but its matrix M has
        # shape (N_out, N_in). We want M^T : (N_in, N_out).
        M_down = torch.sparse_coo_tensor(
            tmp_down.M_indices,
            tmp_down.M_values,
            size=(tmp_down.N_out, tmp_down.N_in),
            device=self.device,
            dtype=self.dtype,
        ).coalesce()
        M_up = self._transpose_sparse(M_down)   # [N_in, N_out]

        # Fine-grid cell ids are [0 .. N_in-1]
        self.cell_ids_in = np.arange(self.N_in, dtype=np.int64)

        self.register_buffer("M_indices", M_up.indices())
        self.register_buffer("M_values", M_up.values())
        self.M_size = M_up.size()

    @staticmethod
    def _transpose_sparse(M: torch.Tensor) -> torch.Tensor:
        """
        Return the transpose of a sparse COO matrix M (coalesced).

        If M has size (R, C), the result has size (C, R).
        """
        M = M.coalesce()
        idx = M.indices()
        vals = M.values()
        R, C = M.size()
        idx_T = torch.stack([idx[1], idx[0]], dim=0)
        M_T = torch.sparse_coo_tensor(
            idx_T, vals, size=(C, R), device=M.device, dtype=M.dtype
        )
        return M_T.coalesce()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Apply transpose smoothing / upsampling:

            x    : [B, C, N_out] at nside_out
            x_up : [B, C, N_in]  at nside_in = 2 * nside_out

        Implementation:
            flatten (B,C) -> (B*C),
            apply sparse matrix multiplication M^T @ x^T,
            reshape back.
        """
        B, C, N_out = x.shape
        assert N_out == self.N_out, f"Expected N_out={self.N_out}, got {N_out}"

        M_T = torch.sparse_coo_tensor(
            self.M_indices,
            self.M_values,
            size=self.M_size,
            device=x.device,
            dtype=x.dtype,
        )
        # M_T : [N_in, N_out]

        x_bc = x.reshape(B * C, N_out)      # [B*C, N_out]
        x_up_bc_T = torch.sparse.mm(M_T, x_bc.T)  # [N_in, B*C]
        x_up_bc = x_up_bc_T.T                    # [B*C, N_in]

        x_up = x_up_bc.reshape(B, C, self.N_in)  # [B, C, N_in]
        return x_up, self.cell_ids_in
'''
