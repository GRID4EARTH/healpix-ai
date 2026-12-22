import torch
import torch.nn as nn
import numpy as np
import healpy as hp


class SphereDownGeo(nn.Module):
    """
    Geometric HEALPix downsampling operator (full sphere, NESTED indexing).

    This module reduces resolution by a factor 2:
        nside_out = nside_in // 2

    Modes
    -----
    - mode="smooth": linear downsampling y = M @ x  (M sparse)
    - mode="maxpool": non-linear max over the 4 children (fast)

    Weight normalization (smooth mode)
    ---------------------------------
    - weight_norm="l1": sum(w) = 1  (preserve constants / DC gain)
    - weight_norm="l2": sum(w^2) = 1 (preserve energy locally, not DC)
    - weight_norm="none": no normalization (usually not recommended)
    """

    def __init__(
        self,
        nside_in: int,
        mode: str = "smooth",
        radius_deg: float | None = None,
        sigma_deg: float | None = None,
        weight_norm: str = "l1",
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        self.nside_in = int(nside_in)
        assert (self.nside_in & (self.nside_in - 1)) == 0, "nside_in must be a power of 2."
        self.nside_out = self.nside_in // 2
        assert self.nside_out >= 1, "nside_out must be >= 1."

        self.N_in = 12 * self.nside_in * self.nside_in
        self.N_out = 12 * self.nside_out * self.nside_out

        self.cell_ids_out = np.arange(self.N_out, dtype=np.int64)

        mode = str(mode).lower().strip()
        if mode not in ("smooth", "maxpool"):
            raise ValueError("mode must be either 'smooth' or 'maxpool'.")
        self.mode = mode

        weight_norm = str(weight_norm).lower().strip()
        if weight_norm not in ("l1", "l2", "none"):
            raise ValueError("weight_norm must be 'l1', 'l2', or 'none'.")
        self.weight_norm = weight_norm

        if self.mode == "smooth":
            pix_area = 4.0 * np.pi / self.N_in
            pix_rad = np.sqrt(pix_area)
            pix_deg = pix_rad * 180.0 / np.pi

            if radius_deg is None:
                radius_deg = 3.0 * pix_deg
            if sigma_deg is None:
                sigma_deg = radius_deg / 2.0

            self.radius_deg = float(radius_deg)
            self.sigma_deg = float(sigma_deg)
            self.radius_rad = self.radius_deg * np.pi / 180.0
            self.sigma_rad = self.sigma_deg * np.pi / 180.0

            M = self._build_down_matrix()

            self.register_buffer("M_indices", M.indices())
            self.register_buffer("M_values", M.values())
            self.M_size = M.size()

        else:
            children = np.stack(
                [
                    4 * self.cell_ids_out + 0,
                    4 * self.cell_ids_out + 1,
                    4 * self.cell_ids_out + 2,
                    4 * self.cell_ids_out + 3,
                ],
                axis=1,
            ).astype(np.int64)

            if children.max() >= self.N_in or children.min() < 0:
                raise RuntimeError("Child indices out of bounds. Check NESTED/full-sphere assumptions.")

            self.register_buffer(
                "children_idx",
                torch.as_tensor(children, dtype=torch.long, device=self.device),
            )

    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2):
        dlat = 0.5 * (lat2 - lat1)
        dlon = 0.5 * (lon2 - lon1)

        sin_dlat = np.sin(dlat)
        sin_dlon = np.sin(dlon)

        a = sin_dlat**2 + np.cos(lat1) * np.cos(lat2) * sin_dlon**2
        a = np.clip(a, 0.0, 1.0)
        c = 2.0 * np.arcsin(np.sqrt(a))
        return c

    def _normalize_weights(self, w: np.ndarray) -> np.ndarray:
        """
        Apply the requested normalization to a 1D numpy array of weights.
        """
        if self.weight_norm == "none":
            return w

        if self.weight_norm == "l1":
            s = w.sum()
            if s <= 0.0:
                return np.ones_like(w) / max(w.size, 1)
            return w / s

        # self.weight_norm == "l2"
        s2 = (w * w).sum()
        if s2 <= 0.0:
            return np.ones_like(w) / max(np.sqrt(w.size), 1.0)
        return w / np.sqrt(s2)

    def _build_down_matrix(self) -> torch.Tensor:
        N_in = self.N_in
        N_out = self.N_out
        nside_in = self.nside_in
        nside_out = self.nside_out

        radius_rad = self.radius_rad
        sigma_rad = self.sigma_rad

        rows = []
        cols = []
        vals = []

        for p_out in range(N_out):
            theta0, phi0 = hp.pix2ang(nside_out, p_out, nest=True)
            lat0 = 0.5 * np.pi - theta0
            lon0 = phi0

            vec0 = hp.ang2vec(theta0, phi0)
            cand = hp.query_disc(nside_in, vec0, radius_rad, inclusive=True, nest=True)
            cand = np.asarray(cand, dtype=np.int64)

            if cand.size == 0:
                cand = np.array([4 * p_out + 0, 4 * p_out + 1, 4 * p_out + 2, 4 * p_out + 3], dtype=np.int64)

            theta_c, phi_c = hp.pix2ang(nside_in, cand, nest=True)
            lat_c = 0.5 * np.pi - theta_c
            lon_c = phi_c
            gamma = self._haversine(lat0, lon0, lat_c, lon_c)

            w = np.exp(-0.5 * (gamma / sigma_rad) ** 2)
            w[gamma > radius_rad] = 0.0
            if w.sum() <= 0.0:
                w[:] = 1.0

            # <<< THIS IS THE IMPORTANT PART >>>
            w = self._normalize_weights(w)

            for pix, w_val in zip(cand, w):
                if 0 <= pix < N_in and w_val != 0.0:
                    rows.append(p_out)
                    cols.append(int(pix))
                    vals.append(float(w_val))

        rows_t = torch.tensor(rows, dtype=torch.long, device=self.device)
        cols_t = torch.tensor(cols, dtype=torch.long, device=self.device)
        vals_t = torch.tensor(vals, dtype=self.dtype, device=self.device)

        indices = torch.stack([rows_t, cols_t], dim=0)
        M = torch.sparse_coo_tensor(indices, vals_t, size=(N_out, N_in), device=self.device, dtype=self.dtype).coalesce()
        return M

    def forward(self, x: torch.Tensor):
        if x.dim() != 3:
            raise ValueError(f"Expected x with shape [B,C,N], got {tuple(x.shape)}")

        B, C, N_in = x.shape
        if N_in != self.N_in:
            raise AssertionError(f"Expected N_in={self.N_in}, got {N_in}")

        if self.mode == "smooth":
            M = torch.sparse_coo_tensor(
                self.M_indices.to(device=x.device),
                self.M_values.to(device=x.device, dtype=x.dtype),
                size=self.M_size,
                device=x.device,
                dtype=x.dtype,
            )
            x_bc = x.reshape(B * C, N_in)
            y_bc_T = torch.sparse.mm(M, x_bc.T)
            y = y_bc_T.T.reshape(B, C, self.N_out)
            return y, self.cell_ids_out

        idx = self.children_idx.to(device=x.device)
        gathered = x[:, :, idx]               # [B, C, N_out, 4]
        y = gathered.max(dim=-1).values      # [B, C, N_out]
        return y, self.cell_ids_out
'''
import torch
import torch.nn as nn
import numpy as np
import healpy as hp


class SphereDownGeo(nn.Module):
    """
    Geometric HEALPix downsampling operator (full sphere, NESTED indexing).

    This module reduces resolution by a factor 2:
        nside_out = nside_in // 2
        N_in  = 12 * nside_in^2
        N_out = 12 * nside_out^2

    It supports TWO modes:

    1) mode="smooth"  (default)
       ------------------------
       A *linear* downsampling implemented as:
           y[b, c, :] = M @ x[b, c, :]
       where M is a sparse matrix of shape (N_out, N_in).
       Each row of M is a Gaussian kernel on the sphere centered on the coarse pixel,
       with weights based on haversine angular distance.

       Pros: smooth, stable, physically reasonable.
       Cons: builds a sparse matrix (CPU cost at init).

    2) mode="maxpool"
       ------------------------
       A *non-linear* pooling that mimics U-Net maxpool:
           y[b, c, p_out] = max_{p_in in children(p_out)} x[b, c, p_in]

       Here we implement the simplest and fastest interpretation on HEALPix/NESTED:
       each coarse pixel has exactly 4 children at the next finer level:
           children(p_out) = [4*p_out + 0, 4*p_out + 1, 4*p_out + 2, 4*p_out + 3]

       Pros: very fast, no sparse matrix, closer to "classical UNet maxpool".
       Cons: can introduce blocky artifacts / aliasing, less smooth than "smooth".

    Notes
    -----
    - This implementation assumes FULL SPHERE and NESTED indexing.
    - If later you want partial-sphere / custom cell_ids, you will need a different mapping.

    Parameters
    ----------
    nside_in : int
        Input HEALPix resolution (must be power of 2).
    mode : {"smooth", "maxpool"}
        Downsampling mode.
    radius_deg : float or None
        For mode="smooth": radius used by hp.query_disc to select candidates
        around each coarse pixel center. If None, uses ~3 * pixel_size at nside_in.
    sigma_deg : float or None
        For mode="smooth": Gaussian std-dev in degrees. If None, uses radius_deg/2.
    device : torch.device or str or None
        Where buffers are stored by default.
    dtype : torch.dtype
        Values dtype for the sparse matrix (mode="smooth") buffers.
    """

    def __init__(
        self,
        nside_in: int,
        mode: str = "smooth",
        radius_deg: float | None = None,
        sigma_deg: float | None = None,
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = dtype

        self.nside_in = int(nside_in)
        assert (self.nside_in & (self.nside_in - 1)) == 0, "nside_in must be a power of 2."
        self.nside_out = self.nside_in // 2
        assert self.nside_out >= 1, "nside_out must be >= 1."

        # Full-sphere sizes
        self.N_in = 12 * self.nside_in * self.nside_in
        self.N_out = 12 * self.nside_out * self.nside_out

        # Output cell ids at coarse resolution: [0..N_out-1]
        self.cell_ids_out = np.arange(self.N_out, dtype=np.int64)

        # Mode
        mode = str(mode).lower().strip()
        if mode not in ("smooth", "maxpool"):
            raise ValueError("mode must be either 'smooth' or 'maxpool'.")
        self.mode = mode

        # ------------------------------------------------------------
        # Build buffers for the selected mode
        # ------------------------------------------------------------
        if self.mode == "smooth":
            # Default angular scale: ~pixel size at nside_in
            pix_area = 4.0 * np.pi / self.N_in
            pix_rad = np.sqrt(pix_area)  # characteristic angular size in radians
            pix_deg = pix_rad * 180.0 / np.pi

            if radius_deg is None:
                # include neighbors within ~3 pixel radii
                radius_deg = 3.0 * pix_deg
            if sigma_deg is None:
                sigma_deg = radius_deg / 2.0

            self.radius_deg = float(radius_deg)
            self.sigma_deg = float(sigma_deg)
            self.radius_rad = self.radius_deg * np.pi / 180.0
            self.sigma_rad = self.sigma_deg * np.pi / 180.0

            # Build sparse downsampling matrix M: (N_out, N_in)
            M = self._build_down_matrix()

            # Store as buffers so they move with .to(device)
            self.register_buffer("M_indices", M.indices())
            self.register_buffer("M_values", M.values())
            self.M_size = M.size()

        else:
            # mode == "maxpool"
            # Precompute the child mapping for NESTED indexing.
            # children_idx: [N_out, 4]
            children = np.stack(
                [
                    4 * self.cell_ids_out + 0,
                    4 * self.cell_ids_out + 1,
                    4 * self.cell_ids_out + 2,
                    4 * self.cell_ids_out + 3,
                ],
                axis=1,
            ).astype(np.int64)

            # Safety (should always be within [0..N_in-1] for full sphere)
            if children.max() >= self.N_in or children.min() < 0:
                raise RuntimeError("Computed child indices are out of bounds. Check NESTED/full-sphere assumptions.")

            self.register_buffer(
                "children_idx",
                torch.as_tensor(children, dtype=torch.long, device=self.device),
            )

    # ------------------------------------------------------------------
    # Internal: haversine distance (robust on a sphere)
    # ------------------------------------------------------------------
    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2):
        """
        Haversine angular distance between two points on a sphere.

        All angles in radians. Returns gamma in radians.
        Works for scalars or numpy arrays.
        """
        dlat = 0.5 * (lat2 - lat1)
        dlon = 0.5 * (lon2 - lon1)

        sin_dlat = np.sin(dlat)
        sin_dlon = np.sin(dlon)

        a = sin_dlat**2 + np.cos(lat1) * np.cos(lat2) * sin_dlon**2
        a = np.clip(a, 0.0, 1.0)  # numerical safety
        c = 2.0 * np.arcsin(np.sqrt(a))
        return c

    # ------------------------------------------------------------------
    # Internal: build sparse matrix for "smooth" mode
    # ------------------------------------------------------------------
    def _build_down_matrix(self) -> torch.Tensor:
        """
        Construct sparse matrix M (N_out, N_in) implementing:
            y[p_out] = sum_{p_in} M[p_out, p_in] * x[p_in]
        with Gaussian weights based on haversine distance.
        """
        N_in = self.N_in
        N_out = self.N_out
        nside_in = self.nside_in
        nside_out = self.nside_out

        radius_rad = self.radius_rad
        sigma_rad = self.sigma_rad

        rows = []
        cols = []
        vals = []

        for p_out in range(N_out):
            # Coarse pixel center (theta=colatitude, phi=longitude)
            theta0, phi0 = hp.pix2ang(nside_out, p_out, nest=True)
            lat0 = 0.5 * np.pi - theta0
            lon0 = phi0

            # Query direction vector and candidate fine pixels within radius
            vec0 = hp.ang2vec(theta0, phi0)
            cand = hp.query_disc(
                nside_in,
                vec0,
                radius_rad,
                inclusive=True,
                nest=True,
            )
            cand = np.asarray(cand, dtype=np.int64)

            # Fallback: if nothing found (should not happen), use the 4 children
            if cand.size == 0:
                cand = np.array(
                    [4 * p_out + 0, 4 * p_out + 1, 4 * p_out + 2, 4 * p_out + 3],
                    dtype=np.int64,
                )

            # Angular distances (haversine) between fine centers and the coarse center
            theta_c, phi_c = hp.pix2ang(nside_in, cand, nest=True)
            lat_c = 0.5 * np.pi - theta_c
            lon_c = phi_c
            gamma = self._haversine(lat0, lon0, lat_c, lon_c)  # [Nc]

            # Gaussian weights
            w = np.exp(- 2*(gamma / sigma_rad) ** 2)

            # Extra safety cut (query_disc already restricts)
            w[gamma > radius_rad] = 0.0

            if w.sum() <= 0.0:
                # Uniform fallback if everything vanished numerically
                w[:] = 1.0

            # normalise L2
            #w /= np.sqrt((w*w).sum())
            w /= w.sum()

            # Fill sparse COO entries for this coarse pixel row p_out
            for pix, w_val in zip(cand, w):
                if 0 <= pix < N_in:
                    rows.append(p_out)
                    cols.append(int(pix))
                    vals.append(float(w_val))

        rows_t = torch.tensor(rows, dtype=torch.long, device=self.device)
        cols_t = torch.tensor(cols, dtype=torch.long, device=self.device)
        vals_t = torch.tensor(vals, dtype=self.dtype, device=self.device)

        indices = torch.stack([rows_t, cols_t], dim=0)
        M = torch.sparse_coo_tensor(
            indices,
            vals_t,
            size=(N_out, N_in),
            device=self.device,
            dtype=self.dtype,
        ).coalesce().to_sparse_csr().to(self.device)

        return M

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Apply downsampling.

        Inputs
        ------
        x : torch.Tensor
            Shape [B, C, N_in] at nside_in (full sphere, nested order).

        Returns
        -------
        y : torch.Tensor
            Shape [B, C, N_out] at nside_out.
        cell_ids_out : np.ndarray
            Coarse pixel ids (0..N_out-1). Returned for convenience.
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x with shape [B,C,N], got {tuple(x.shape)}")

        B, C, N_in = x.shape
        if N_in != self.N_in:
            raise AssertionError(f"Expected N_in={self.N_in}, got {N_in}")

        if self.mode == "smooth":
            # Rebuild sparse matrix M on the same device/dtype as x.
            # (Indices/values are stored as buffers, but dtype/device may differ at runtime.)
            M = torch.sparse_coo_tensor(
                self.M_indices.to(device=x.device),
                self.M_values.to(device=x.device, dtype=x.dtype),
                size=self.M_size,
                device=x.device,
                dtype=x.dtype,
            )
            # M: [N_out, N_in]

            # Apply M independently for each (B,C) by flattening to (B*C)
            x_bc = x.reshape(B * C, N_in)         # [B*C, N_in]
            y_bc_T = torch.sparse.mm(M, x_bc.T)   # [N_out, B*C]
            y_bc = y_bc_T.T                       # [B*C, N_out]
            y = y_bc.reshape(B, C, self.N_out)    # [B, C, N_out]
            return y, self.cell_ids_out

        # ----------------------- maxpool -----------------------
        # children_idx: [N_out, 4]
        idx = self.children_idx.to(device=x.device)  # ensure device match

        # Gather children values:
        # x:    [B, C, N_in]
        # idx:  [N_out, 4]
        # -> gathered: [B, C, N_out, 4]
        gathered = x[:, :, idx]  # advanced indexing

        # Max over the 4 children:
        y = gathered.max(dim=-1).values  # [B, C, N_out]
        return y, self.cell_ids_out

'''
