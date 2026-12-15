# Gauge_Equiv: what does a convolution need to know about the sphere?

Code and run records of the paper *What does a convolution need to know about the
sphere? Gauge-equivariant HEALPix, graph and planar U-Nets reconstructing global
sea-surface temperature from the wind* (Delouis, Odaka, Tétaud; in preparation for GMD).

The test: reconstruct the monthly ERA5 SST anomaly on HEALPix (`nside` 32) from the
10 m wind of the same month. U-Nets with one skeleton differ only by their spatial
operator: gauge-equivariant HEALPix convolution (1, 2 or 4 gauges), planar convolution
on a latitude–longitude grid, isotropic GCN and GAT on the HEALPix mesh; a per-pixel
linear regression gives the skill reachable without spatial context.

## Layout

| Path | Content |
|---|---|
| `scripts/reconstruct.py` | Runner: preprocessing (train-only fits), training (epoch chosen on 2006–2015), scores on 2016–2025. Options for the controls: `--rotate`, `--rotate-roundtrip`, `--iso-squares`, `--wind-frame`, `--target curl\|lap`, `--train-years`, `--nside`. Saves the test predictions as `runs/<run>_pred_test.npy` (not stored here). |
| `scripts/bootstrap.py` | Paired block bootstrap over the nine test years from the saved test predictions; output `bootstrap_a100.json` and `bootstrap_a100.txt`. |
| `scripts/check_frames.py` | Checks the gauge angles used by `--wind-frame` against the rotation matrices of `healpix-analyse`, and the turned frames `rot<deg>` / `lat<deg>`. |
| `scripts/review_scores.py` | Revision (Dec. 2026): scores of every run with saved predictions on the unclipped anomaly (R², split into time-mean error and fluctuations, R² of the fluctuations) and the paired block bootstrap of the revised tables; output `review_scores.json`. `rescore.py` does the scores alone for one tag. |
| `scripts/ge_review.sbatch` | Slurm array of the revision runs: trend removal (`--trend lin|none|global`), GCN with a cell weight (`gcns`), graph networks at 300 epochs, turned frames, per-pixel MLPs (`mlp`, `mlpc`), planar network at equal depth at `nside` 64 (`flat:N16:L5`). |
| `scripts/recon_models.py`, `scripts/unet_ha.py` | Model factory; gauge, GCN and GAT U-Nets on the `healpix-analyse` layers. |
| `scripts/skill_maps.py` | Skill maps and latitude-band R² (Fig. 5, latitude-band table). |
| `scripts/pareto_figure.py` | Pareto figure (Fig. 4) from `pareto_agg.txt`. |
| `scripts/main_chain.sh`, `pareto_chain.sh`, `ablation_chain.sh`, `controls_chain.sh` | The runs of the paper: test-score table, Pareto fronts, ablations, controls. |
| `scripts/runs/` | One JSON per run (273): spec, seed, tag, parameters, learning curves, validation and test MSE (K²). |
| `scripts/test_scores.csv`, `scripts/pareto_agg.txt` | Per-seed and per-configuration summaries of `runs/`. |
| `scripts/e1_pareto.py` | Forecasting U-Nets of the appendix (12 months → next 12 months). |
| `forecast/unet_runs/` | Run records of the forecasting U-Nets of the appendix (`scripts/e1_pareto.py`, N = 32 and 64, three seeds). |
| `forecast/latent_sweep/` | Configurations and test scores of the latent forecaster with swapped operators (the `healpix_ai` package of this repository, `scripts/make_sweep.py`, widths 4 to 16 with three seeds, larger widths with one). |
| `src/` | Modules of `Healpix_UNET` imported by the factory (from github.com/jmdelouis/Healpix_UNET at e7ff9e6). |

Run tags: none = main text; `iso`, `rot`, `rt` = rotated physics and its remap control;
`curl`, `lap` = synthetic targets; `y10`, `y20`, `y40` = shorter training records;
`n64` = `nside` 64; `a100` = reruns of the main comparisons with saved test predictions
(input of `bootstrap.py`); `isowf` = wind expressed in the frame of the kernel.

## Environment

`healpix-analyse` (GRID4EARTH/healpix-analyse) at commit
`1d2040553e58756d9a5a991df903af6295082a18`, used through `PYTHONPATH`:

```bash
pip install --no-deps --target $HOME/ha_1d20405 "git+https://github.com/GRID4EARTH/healpix-analyse@1d2040553e58756d9a5a991df903af6295082a18"
export HA_MAIN=$HOME/ha_1d20405
```

Other dependencies: torch (runs used 2.13, CUDA), healpy, numpy, scipy, einops,
matplotlib.

## Data

The runner reads `train_heal_<nside>.npy`, `valid_heal_<nside>.npy`,
`test_heal_<nside>.npy` (ERA5 monthly means 1940–2025 on HEALPix, channels u10, u10²,
v10, v10², …, SST last) from `scripts/`. They are produced by the data cells of
`Notebooks/CNN_ecmwf-HEAL.ipynb` in `Healpix_UNET` (e7ff9e6) from the ERA5 monthly means
of the Copernicus Climate Data Store, and are not stored here.

## Reproducing the paper

From `scripts/` (each chain skips the runs whose JSON already exists):
`main_chain.sh`, `pareto_chain.sh`, `ablation_chain.sh`, `controls_chain.sh`, then
`python skill_maps.py` (with `PYTHONPATH=$HA_MAIN`) and
`python pareto_figure.py pareto_agg.txt fig4_pareto.pdf`.

The main runs were made on an NVIDIA RTX PRO 6000 (Pangeo EOSC), the controls on
NVIDIA A100 GPUs (Ifremer cluster).
