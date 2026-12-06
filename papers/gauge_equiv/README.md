# Gauge_Equiv: what does a convolution need to know about the sphere?

Code and results of the paper *What does a convolution need to know about the sphere?
Gauge-equivariant HEALPix, graph and planar U-Nets reconstructing global sea-surface
temperature from the wind* (Delouis, Odaka, Tétaud; in preparation for GMD).

The task: reconstruct the monthly ERA5 SST anomaly on HEALPix (`nside` 32) from the
10 m wind of the same month. Families compared: gauge-equivariant HEALPix U-Nets
(1, 2 or 4 gauges), planar U-Nets, isotropic GCN and GAT on the HEALPix mesh, a
per-pixel linear regression, and the reference networks of the EGU 2026 study
(EGU26-14352).

## Layout

| Path | Content |
|---|---|
| `scripts/egu_indep.py` | Main runner. `--protocol egu` reproduces the EGU 2026 protocol; `--protocol indep` is the independent protocol of the paper (train-only fits, best epoch on 2006–2015, test 2016–2025). |
| `scripts/egu_align.py` | Earlier runner for the EGU protocol only (used for the reproduction table). |
| `scripts/egu_recon.py`, `scripts/unet_ha.py` | Model factory: our U-Nets on the `healpix-analyse` layers (`UNetHA`) or on the original `Healpix_UNET` classes. |
| `scripts/egu_maps.py` | Skill maps and latitude-band R² (Fig. 5, Table of bands). |
| `scripts/pareto_indep.py` | Pareto figure (Fig. 4) from `pareto_indep_agg.txt`. |
| `scripts/*_chain.sh` | The run chains, in the order they were run (see below). |
| `scripts/runs_indep/`, `scripts/runs_align/` | One JSON per run: spec, seed, parameters, learning curves, validation and test MSE (K²). |
| `scripts/egu_indep.csv`, `scripts/pareto_indep_agg.txt` | Per-seed and per-configuration summaries of `runs_indep/`. |
| `scripts/e1_pareto.py` | Forecasting sweep of the appendix (12 months → next 12 months). |
| `egu2026/healpix_analyse/` | Frozen copy of healpix-analyse at b77edf8, needed by the baselines (pure Python). |
| `src/` | Modules of `Healpix_UNET` used by `egu_recon.py` (from github.com/jmdelouis/Healpix_UNET at e7ff9e6, as run). |
| `egu2026/healpix_ai/` | Frozen copy of the EGU 2026 models (`HealPixAutoEncoder`, `HealPixGNNAutoEncoder`, `FlatAutoEncoder`) from IAOCEA/healpix-ai at fdff5a5. It is put first on `sys.path` only for the `hai:`, `hflat:` and `hgnn:` specs; override with `EGU_HEALPIX_AI=<dir>`. |

## Environments

Two installs of `healpix-analyse` (GRID4EARTH/healpix-analyse), each used through
`PYTHONPATH`:

* `HA_MAIN` — commit `1d2040553e58756d9a5a991df903af6295082a18` (fused gauge, GCN and GAT
  layers): our U-Nets.
* `HA_EGU` — commit `b77edf8` (parent of `364cfb5`, still has `share_weights`), which
  is in no release: a frozen copy is in `egu2026/healpix_analyse/` (with an empty
  `__init__.py`), and `HA_EGU` defaults to `egu2026/`. Used by the auto-encoder
  baselines only.

```bash
pip install --no-deps --target $HOME/ha_1d20405 "git+https://github.com/GRID4EARTH/healpix-analyse@1d2040553e58756d9a5a991df903af6295082a18"
export HA_MAIN=$HOME/ha_1d20405   # HA_EGU defaults to papers/gauge_equiv/egu2026
```

Other dependencies: torch (runs used 2.13, CUDA), healpy, numpy, scipy, einops,
matplotlib.

## Data

The runners read `train_heal_32.npy`, `valid_heal_32.npy`, `test_heal_32.npy` (ERA5
monthly means 1940–2025 on HEALPix `nside` 32, nine channels, last = SST) from
`scripts/`. They are produced by the data cells of `Notebooks/CNN_ecmwf-HEAL.ipynb` in
`Healpix_UNET` (e7ff9e6). They are not stored here: they are rebuilt from ERA5.

## Reproducing the paper

Run from `scripts/` (each chain skips the runs whose JSON already exists):

1. `align_chain.sh` — EGU protocol, seeds 42 and 0 (Table *EGU check*).
2. `flat_chain.sh`, `gnn_chain.sh` — the EGU planar and oriented GNN networks.
3. `indep_chain.sh` — independent test, three seeds (Table *independent test*).
4. `pareto_chain.sh` — six families, N = 4 to 128, three seeds (Fig. 4).
5. `ablation_chain.sh` — gauge G1 N16: 5×5 kernel, max-pool, ℓ1, `projected_ref` and
   `cosmo` gauges; EGU GNN without edge orientation (`noori`).
6. `python egu_maps.py` (with `PYTHONPATH=$HA_MAIN`) and
   `python pareto_indep.py pareto_indep_agg.txt fig4_pareto_indep.pdf`.

The runs of the paper were made on the Pangeo EOSC JupyterHub (NVIDIA RTX PRO 6000
Blackwell, some on an A10). A Rust/CUDA port of the EGU GNN is in `healpix-analyse`
(`rust/hpx-unet`, PR #142).
