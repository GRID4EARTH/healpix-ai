import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import json
import time
import random
from typing import Optional, Dict, Any, Tuple
from SphereConv import SphereDoubleConvGeo
from SphereDownGeo import SphereDownGeo
from SphereUpGeo import SphereUpGeo
from SphericalStencil import SphericalStencil

class UNetSST_HealpixGeo(nn.Module):
    """
    Full spherical UNet architecture designed for forecasting
    SST anomalies on the sphere using HEALPix geometry.

    Now using SphereConvol-based DoubleConv blocks at each level.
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
        down_mode='smooth',
        residual_clip=4.0,
        tau=4.0,
        gate_scale=0.5,
        weight_norm='l1',   # Norm for the Up and Down
        kernel_sz=3,        # <--- NEW: spherical kernel size
        n_gauges=1,         # <--- NEW: number of gauges for SphereConvol
        device=None,
    ):
        super().__init__()

        assert len(feature_channels) >= 1, "feature_channels must have at least one level."

        # -------------------------------------------------------------
        # Basic attributes
        # -------------------------------------------------------------
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.feature_channels = list(feature_channels)
        self.vars_per_t = int(vars_per_t)
        self.time_steps = int(time_steps)
        self.residual_clip = float(residual_clip)
        self.tau = float(tau)
        self.gate_scale = float(gate_scale)
        self.kernel_sz = int(kernel_sz)
        self.n_gauges = int(n_gauges)
        self.down_mode = down_mode
        self.weight_norm = weight_norm

        expected_ci = self.time_steps * self.vars_per_t + 1
        if self.in_channels != expected_ci:
            print(
                f"[WARN] in_channels={self.in_channels} != time_steps*vars_per_t+1={expected_ci}. "
                f"Make sure your encoding matches the expected layout."
            )

        # SST is assumed to be the last variable among vars_per_t:
        # e.g. [u, u², v, v², p, p², sst] -> index = vars_per_t - 1
        self.sst_index = self.vars_per_t - 1

        # Device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # -------------------------------------------------------------
        # Base HEALPix grid: for now, full sphere only
        # -------------------------------------------------------------
        self.base_nside = int(nside)

        if torch.is_tensor(base_cell_ids):
            base_cell_ids = base_cell_ids.detach().cpu().numpy()
        base_cell_ids = np.asarray(base_cell_ids, dtype=np.int64).reshape(-1)

        N_base = 12 * self.base_nside * self.base_nside
        if base_cell_ids.size != N_base:
            raise ValueError(
                f"UNetSST_HealpixGeo currently supports full-sphere only.\n"
                f"Got len(base_cell_ids)={base_cell_ids.size}, expected {N_base}."
            )

        # For full-sphere geometry, we use the canonical ordering [0..N-1]
        self.base_cell_ids = np.arange(N_base, dtype=np.int64)

        # -------------------------------------------------------------
        # Build down / up operators for each U-Net level
        # -------------------------------------------------------------
        # nside_levels[i] is the resolution at encoder level i
        self.nside_levels = [self.base_nside]
        tmp_nside = self.base_nside
        for _ in range(len(self.feature_channels) - 1):
            tmp_nside //= 2
            if tmp_nside < 1:
                raise ValueError("Too many levels in feature_channels for given nside.")
            self.nside_levels.append(tmp_nside)

        # Down blocks: one SphereDownGeo per encoder transition
        self.down_ops = nn.ModuleList()
        for nl in self.nside_levels[:-1]:
            self.down_ops.append(
                SphereDownGeo(nside_in=nl, 
                    mode=down_mode,
                    device=self.device,
                    weight_norm = self.weight_norm )
            )

        # Up blocks: one SphereUpGeo per decoder transition (reverse order)
        self.up_ops = nn.ModuleList()
        for nl in reversed(self.nside_levels[1:]):
            self.up_ops.append(
                SphereUpGeo(nside_out=nl, 
                    device=self.device,
                    weight_norm = self.weight_norm)
            )

        # -------------------------------------------------------------
        # Build encoder / decoder spherical DoubleConv blocks
        # -------------------------------------------------------------
        # Encoder: SphereDoubleConvGeo at each level (using per-level nside)
        self.enc_convs = nn.ModuleList()

        # Level 0: from input channels to feature_channels[0]
        self.enc_convs.append(
            SphereDoubleConvGeo(
                nside=self.nside_levels[0],
                kernel_sz=self.kernel_sz,
                in_channels=self.in_channels,
                out_channels=self.feature_channels[0],
                n_gauges=self.n_gauges,
                device=self.device,
                dtype=torch.float32,
            )
        )

        # Subsequent levels: from f[i] -> f[i+1] at nside_levels[i+1]
        for i in range(len(self.feature_channels) - 1):
            self.enc_convs.append(
                SphereDoubleConvGeo(
                    nside=self.nside_levels[i + 1],
                    kernel_sz=self.kernel_sz,
                    in_channels=self.feature_channels[i]*self.n_gauges,
                    out_channels=self.feature_channels[i + 1],
                    n_gauges=self.n_gauges,
                    device=self.device,
                    dtype=torch.float32,
                )
            )

        # Decoder: SphereDoubleConvGeo on concatenated features (skip + upsampled)
        self.dec_convs = nn.ModuleList()
        # We build them in the same order as up_ops (coarsest -> finest),
        # i.e., reversed encoder levels.
        L = len(self.feature_channels) - 1  # bottleneck level index
        for i in range(L, 0, -1):
            # At this decoder step we are at resolution nside_levels[i-1]
            nside_dec = self.nside_levels[i - 1]
            in_ch = (self.feature_channels[i] + self.feature_channels[i - 1])*self.n_gauges
            out_ch = self.feature_channels[i - 1]

            self.dec_convs.append(
                SphereDoubleConvGeo(
                    nside=nside_dec,
                    kernel_sz=self.kernel_sz,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    n_gauges=self.n_gauges,
                    device=self.device,
                    dtype=torch.float32,
                )
            )

        # Whatever your decoder really outputs at the end
        final_c = self.feature_channels[0] * self.n_gauges  # if you keep gauge expansion to the end
        # OR final_c = self.feature_channels[0]             # if you mixed gauges back to C0

        self.out_conv = nn.Conv1d(
            final_c, 
            self.out_channels, 
            kernel_size=1
            )

        # Move everything to device
        self.to(self.device)


    def corrcoef_1d(self,a: torch.Tensor, b: torch.Tensor, dim: int = -1, eps: float = 1e-8):
        """
        Pearson correlation along `dim`.
        a, b: same shape
        returns: correlation with that dim reduced (keeps other dims)
        """
        a0 = a - a.mean(dim=dim, keepdim=True)
        b0 = b - b.mean(dim=dim, keepdim=True)

        num = (a0 * b0).sum(dim=dim)
        den = torch.sqrt((a0 * a0).sum(dim=dim) * (b0 * b0).sum(dim=dim) + eps)
        return num / den

    def temporal_weight(self,T_out: int, tau: float, device):
        k = torch.arange(T_out, device=device, dtype=torch.float32)
        w = torch.exp(-k / float(tau))  # [T_out]
        w = w / (w.sum() + 1e-12)
        return w

    def loss_corr_spatial(self,y_pred: torch.Tensor, y_true: torch.Tensor, tau: float = 4.0, eps: float = 1e-8):
        """
        Maximize spatial correlation per horizon:
          y_*: [B, T_out, K]
        returns: scalar loss = 1 - weighted_mean_corr
        """
        assert y_pred.shape == y_true.shape
        B, T_out, K = y_pred.shape

        # corr over space K => [B, T_out]
        corr_bt = self.corrcoef_1d(y_pred, y_true, dim=-1, eps=eps)

        w = self.temporal_weight(T_out, tau=tau, device=y_pred.device).view(1, T_out)  # [1, T_out]
        mean_corr = (corr_bt * w).sum(dim=1).mean()  # mean over batch
        return 1.0 - mean_corr

    def loss_corr_temporal(self,y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-8):
        """
        Maximize correlation along time axis (horizons) for each pixel:
          y_*: [B, T_out, K]
        Corr computed over T_out => [B, K]
        """
        assert y_pred.shape == y_true.shape
        # corr over time dimension 1 => [B, K]
        corr_bk = self.corrcoef_1d(y_pred, y_true, dim=1, eps=eps)
        mean_corr = corr_bk.mean()
        return 1.0 - mean_corr

    def loss_corr_plus_zmse(self,y_pred: torch.Tensor, y_true: torch.Tensor, tau: float = 4.0, lam: float = 0.05, eps: float = 1e-8):
        """
        (1 - spatial corr) + lam * MSE on standardized anomalies (per horizon, per sample).
        """
        # Corr part
        lc = self.loss_corr_spatial(y_pred, y_true, tau=tau, eps=eps)

        # Z-MSE part (standardize over K)
        mu_p = y_pred.mean(dim=-1, keepdim=True)
        mu_t = y_true.mean(dim=-1, keepdim=True)
        std_p = y_pred.std(dim=-1, keepdim=True) + eps
        std_t = y_true.std(dim=-1, keepdim=True) + eps

        zp = (y_pred - mu_p) / std_p
        zt = (y_true - mu_t) / std_t
        zmse = (zp - zt).pow(2).mean()

        return lc + lam * zmse

    # -----------------------------------------------------------------
    # Temporal loss (unchanged)
    # -----------------------------------------------------------------
    def temporal_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        
        '''
        return self.loss_corr_plus_zmse(y_pred, y_true, tau=self.tau, lam=0.05)
        '''
        B, T_out, K = y_pred.shape
        assert y_true.shape == (B, T_out, K), "y_pred and y_true must have the same shape."

        err = (y_pred - y_true).pow(2)  # [B, T_out, K]

        device = y_pred.device
        k = torch.arange(T_out, device=device, dtype=torch.float32)
        w = torch.exp(-k / self.tau).view(1, T_out, 1)  # [1, T_out, 1]

        loss = (w * err).mean()
        return loss

    # -----------------------------------------------------------------
    # Forward pass (seulement modifié aux endroits où on appelait DoubleConv1D)
    # -----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        B, C, K = x.shape

        N_base = 12 * self.base_nside * self.base_nside
        assert K == N_base, (
            f"UNetSST_HealpixGeo expects full-sphere K={N_base} pixels, got K={K}."
        )

        # -------- 1) Extract last SST for residual forecasting ----------
        dem = x[:, -1:, :]          # [B,1,K]
        phys = x[:, :-1, :]         # [B, T*V, K]

        T = self.time_steps
        V = self.vars_per_t
        expected_phys_channels = T * V
        if phys.shape[1] != expected_phys_channels:
            raise ValueError(
                f"Expected phys channels = time_steps*vars_per_t={expected_phys_channels}, "
                f"got {phys.shape[1]}. Check your input encoding."
            )

        phys_4d = phys.view(B, T, V, K)  # [B,T,V,K]
        last_sst = phys_4d[:, -1, self.sst_index, :]   # [B,K]
        last_sst = last_sst.unsqueeze(1)               # [B,1,K]

        feat = x  # [B, C_in, K]

        # -------- 2) Encoder path: SphereDownGeo + SphereDoubleConvGeo ----------
        enc_feats = []

        # Level 0: at base resolution
        feat = self.enc_convs[0](feat)     # [B, f0, K]
        enc_feats.append(feat)

        # Levels 1..L: downsample then double spherical conv
        for level in range(len(self.feature_channels) - 1):
            down_op = self.down_ops[level]
            feat, _ = down_op(feat)  # [B, f_l, K_down]
            feat = self.enc_convs[level + 1](feat)  # [B, f_{l+1}, K_down]
            enc_feats.append(feat)

        bottleneck = enc_feats[-1]

        # -------- 3) Decoder path: SphereUpGeo + skip concat + SphereDoubleConvGeo ----------
        x_dec = bottleneck
        up_level = 0  # index over up_ops / dec_convs

        L = len(self.feature_channels) - 1
        for enc_level in range(L - 1, -1, -1):
            # Up from current coarse nside to finer
            up_op = self.up_ops[up_level]
            x_up, _ = up_op(x_dec)           # [B, f_{enc_level+1}, K_fine]

            skip = enc_feats[enc_level]      # [B, f_{enc_level},   K_fine]

            # Concatenate skip and upsampled tensor in channel dimension
            x_cat = torch.cat([x_up, skip], dim=1)  # [B, f_{l+1}+f_l, K_fine]

            # Spherical double conv at this finer level
            x_dec = self.dec_convs[up_level](x_cat)  # [B, f_l, K_fine]

            up_level += 1

        # x_dec is now [B, feature_channels[0], K] at base_nside resolution

        # -------- 4) Projection to residual forecasts + cumulative scheme ----------
        residuals = self.out_conv(x_dec)  # [B, out_channels, K]

        residuals = torch.clamp(
            residuals,
            min=-self.residual_clip,
            max=self.residual_clip,
        )
        residuals = self.gate_scale * residuals

        B2, T_out, K2 = residuals.shape
        assert B2 == B and K2 == K, "Residuals shape mismatch with input grid."

        current = last_sst
        outputs = []
        for k in range(T_out):
            delta_k = residuals[:, k:k+1, :]
            current = current + delta_k
            outputs.append(current)

        y_pred = torch.cat(outputs, dim=1)  # [B, T_out, K]
        return y_pred

    # -----------------------------------------------------------------
    # fit() et predict() identiques à ta version précédente
    # -----------------------------------------------------------------
    # (Tu peux garder exactement tes méthodes fit() et predict()
    #  sans les modifier, elles n'ont pas besoin de connaître
    #  le détail de SphereConvol.)
    # -----------------------------------------------------------------
    # Training helper
    # -----------------------------------------------------------------
    def fit(
        self,
        x_train,
        y_train,
        x_val=None,
        y_val=None,
        n_epoch: int = 100,
        batch_size: int = 16,
        lr: float = 1e-3,
        weight_decay: float=1e-6,
        optimizer: str = "ADAM",
        view_epoch: int = 10,
    ):
        """
        Simple training loop (like your previous models).

        x_train, y_train, x_val, y_val can be numpy arrays or torch.Tensors
        with shapes:
            x_* : [N, C_in, K]
            y_* : [N, T_out, K]
        """
        # Convert to tensors and send to device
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

        # Optimizer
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

                    epoch_loss += loss.item()
                    n_batch += 1

                train_loss = epoch_loss / max(n_batch, 1)

            else:  # LBFGS full-batch training
                def closure():
                    opt.zero_grad()
                    y_pred = self(x_train)
                    loss = self.temporal_loss(y_pred, y_train)
                    loss.backward()
                    return loss

                loss = opt.step(closure)
                train_loss = loss.item()

            # Validation
            val_loss = None
            if x_val is not None and y_val is not None:
                self.eval()
                with torch.no_grad():
                    Nv = x_val.shape[0]
                    if Nv <= batch_size or opt_name == "LBFGS":
                        y_pred_val = self(x_val)
                        val_loss = self.temporal_loss(y_pred_val, y_val).item()
                    else:
                        val_loss_acc = 0.0
                        n_batch_v = 0
                        for i in range(0, Nv, batch_size):
                            xb = x_val[i: i + batch_size]
                            yb = y_val[i: i + batch_size]
                            y_pred_val = self(xb)
                            val_loss_acc += self.temporal_loss(y_pred_val, yb).item()
                            n_batch_v += 1
                        val_loss = val_loss_acc / max(n_batch_v, 1)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch == 1 or epoch % view_epoch == 0 or epoch == n_epoch:
                if val_loss is not None:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")
                else:
                    print(f"[Epoch {epoch:4d}] train_loss={train_loss:.6f}")

        return history

    # -----------------------------------------------------------------
    # Inference helper
    # -----------------------------------------------------------------
    def predict(self, x_valid, batch_size: int = 16) -> torch.Tensor:
        """
        Batched prediction on validation / test data.

        x_valid : numpy array or torch.Tensor [N, C_in, K]
        returns : torch.Tensor [N, out_channels, K] on CPU
        """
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

    # ================================================================
    # Repro / logging helpers
    # ================================================================
    def get_hparams(self) -> Dict[str, Any]:
        """
        Return a minimal set of hyperparameters needed to reconstruct the model.
        NOTE: base_cell_ids is NOT stored because this class enforces full-sphere
        canonical ordering anyway. We can rebuild it from nside.
        """
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "feature_channels": list(self.feature_channels),
            "nside": int(self.base_nside),
            "vars_per_t": self.vars_per_t,
            "time_steps": self.time_steps,
            "down_mode": getattr(self, "down_mode", "smooth"),
            "residual_clip": self.residual_clip,
            "tau": self.tau,
            "gate_scale": self.gate_scale,
            "kernel_sz": getattr(self, "kernel_sz", 3),
            "n_gauges": getattr(self, "n_gauges", 1),
            # "device" is intentionally not frozen here; choose at load time.
        }

    def count_parameters(self, trainable_only: bool = True) -> int:
        """
        Count model parameters.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_table(self) -> Dict[str, Any]:
        """
        Lightweight parameter report useful for run tracking.
        """
        rows = []
        total = 0
        trainable = 0
        for name, p in self.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
            rows.append({
                "name": name,
                "shape": list(p.shape),
                "numel": int(n),
                "trainable": bool(p.requires_grad),
            })
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "tensors": rows,
        }

    @staticmethod
    def _json_safe(obj: Any) -> Any:
        """
        Convert common non-JSON types into JSON-friendly types.
        """
        import numpy as _np
        import torch as _torch

        if obj is None:
            return None
        if isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, (_np.integer, _np.floating)):
            return obj.item()
        if isinstance(obj, _np.ndarray):
            return obj.tolist()
        if isinstance(obj, _torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, (list, tuple)):
            return [UNetSST_HealpixGeo._json_safe(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): UNetSST_HealpixGeo._json_safe(v) for k, v in obj.items()}
        # Fallback: string representation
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
        """
        Save a training checkpoint to disk.

        What is saved:
          - model_state (CPU tensors)
          - hparams (to rebuild the model)
          - history (train_loss / val_loss arrays)
          - optimizer_state (optional, to resume exactly)
          - epoch (optional)
          - rng_state (optional, for stronger reproducibility)
          - parameter counts / table

        Parameters
        ----------
        path : str
            Destination path, e.g. "runs/run01.pt"
        history : dict or None
            The history returned by fit(), e.g. {"train_loss":[...], "val_loss":[...]}
        optimizer : torch.optim.Optimizer or None
            If provided, optimizer.state_dict() is saved.
        epoch : int or None
            Last completed epoch index (1-based, if you follow your fit()).
        extra : dict or None
            Any extra metadata you want to store (git hash, notes, dataset id, etc.)
        save_json_sidecar : bool
            If True, also writes a small JSON file next to the .pt for quick inspection.

        Returns
        -------
        path : str
            The checkpoint path written to disk.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        # Move model weights to CPU for portability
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
            "versions": {
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "rng_state": {
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "extra": extra or {},
        }

        torch.save(ckpt, path)

        # Optional JSON sidecar (human-readable)
        if save_json_sidecar:
            meta = {
                "timestamp": ckpt["timestamp"],
                "model_class": ckpt["model_class"],
                "epoch": ckpt["epoch"],
                "hparams": ckpt["hparams"],
                "param_report": {
                    "total_params": ckpt["param_report"]["total_params"],
                    "trainable_params": ckpt["param_report"]["trainable_params"],
                },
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
    ) -> Tuple["UNetSST_HealpixGeo", Dict[str, Any]]:
        """
        Rebuild a model from a checkpoint created by save_checkpoint().

        Returns:
          model, checkpoint_dict

        Notes:
          - This class assumes full-sphere, so base_cell_ids is rebuilt as arange().
          - You can pass device="cuda" to put the model on GPU after loading.
        """
        ckpt = torch.load(path, map_location=map_location,weights_only=False)
        h = ckpt["hparams"].copy()

        nside = int(h["nside"])
        base_cell_ids = np.arange(12 * nside * nside, dtype=np.int64)

        # Choose device at load time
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
            kernel_sz=h.get("kernel_sz", 3),
            n_gauges=h.get("n_gauges", 1),
            device=device,
        )

        model.load_state_dict(ckpt["model_state"], strict=strict)
        model.to(device)
        return model, ckpt

