# healpix-ai

Deep learning on HEALPix grids, built on
[healpix-analyse](https://github.com/GRID4EARTH/healpix-analyse). Every spatial
layer (gauge convolution, strided and transposed convolution, masked group
norm, positional encoding) is a healpix-analyse layer; this package adds the
data pipeline, the models and the experiments.

## First experiment: ERA5 sea-surface temperature, months ahead

Can a convolutional network on the sphere forecast the SST anomaly several
months ahead, up to the scale of ENSO, and beat persistence and a linear
inverse model?

| | |
|---|---|
| Data | ERA5 (ARCO-ERA5 Zarr, public), daily means → HEALPix NESTED, level 7 (nside 128, 0.46°) and level 5 (nside 32, debug) |
| Time step | one pentad (5-day mean, 73 per year) |
| State | SST anomaly (NaN over land) |
| Forcings | t2m, u10, v10, msl, sensible, latent, net solar and thermal fluxes, sea ice; prescribed from ERA5 for now, to be predicted later |
| Anomalies | minus a per-pixel annual cycle (73 pentads, 3 harmonics) of the train years |
| Split | train 1979–2010, validation 2011–2017, test 2018–2025 |
| References | persistence, damped persistence, LIM on 30 EOFs |
| Scores | RMSE, anomaly correlation, Niño 3.4 index correlation, per lead up to 73 pentads; CRPS and spread for ensembles |

### Model

```
state t-1, t  ─┐
forcing t      ├─ encoder ──► z_t ──► propagator ──► z_t+1 ──► decoder ──► x̂_t+1
land, position ┘  (level 7 → 3)          ▲   (latent level, learned decay)      │
                                         │                                     ▼
forcing t+1 ──────────── forcing encoder ┘                residual diffusion: x_t+1 = x̂_t+1 + r,
                                                          r ~ p(r | x̂_t+1, x_t, forcing)
```

* The encoder's first convolution is `HealPixConv(missing="local_mean")`:
  land cells (NaN) are filled from their valid neighbours inside the stencil.
* Stage 1 (`--stage forecaster`) trains encoder, propagator and decoder on a
  K-pentad rollout in latent space, K growing over the epochs.
* Stage 2 (`--stage diffusion`) freezes them and trains an EDM diffusion
  model on the one-step residual; rolled out with re-encoding, it gives an
  ensemble whose spread grows with lead time.

## Train your own embedder

[`docs/embedding.md`](docs/embedding.md) explains how to train an embedder on your own HEALPix data,
without labels, and to write the embeddings as a HEALPix map (`healpix_ai.embedding`; example on
Sentinel-2).

## Usage

```bash
pip install -e ".[era5,test]"          # with healpix-analyse >= main 6d592e0

# 1. ERA5 daily means on HEALPix (one year per job; ~3.5 s per day from a WSL laptop,
#    i.e. ~20 min per year; ~3 GB per year at levels 7+5)
python -m healpix_ai.era5.fetch --out data/era5hp --year 1990 --levels 7 5

# 2. pentads, climatology, anomalies
python -m healpix_ai.data.prepare --raw data/era5hp --level 5 --years 1979 2025 --train 1979 2010

# 3. train, then score against the references
python -m healpix_ai.train configs/debug_L5.yaml --stage forecaster
python -m healpix_ai.train configs/debug_L5.yaml --stage diffusion
python -m healpix_ai.evaluate configs/debug_L5.yaml --members 8
```

`scripts/hpc_era5.sbatch` and `scripts/hpc_train.sbatch` run the same steps
on the Ifremer `hpc` cluster (Slurm). `pytest` runs the whole chain on
synthetic data at level 3 in about 30 s on a CPU.


## hpx-unet: standalone GPU trainer (Rust/CUDA)

[`rust/hpx-unet`](rust/hpx-unet/README.md) trains the U-Nets of the
parameter-efficiency study (HEALPix gauge convolution, GCN, GAT, flat and the
EGU26 oriented GNN) on one GPU without Python, 1.3x to 16x faster than the
PyTorch loop, with a float64 equivalence check against the PyTorch layers of
healpix-analyse.
## Machines

* **garoupe** (3× T4, driver 470, CUDA ≤ 11.4): debug at level 5, PyTorch
  built for CUDA 11.8, `amp: false` (no bf16); the Triton kernels of
  healpix-analyse need CUDA 12, so the PyTorch fallback runs.
* **hpc** (A100 80 GB / H200, 2 GPUs per user): level 7 runs.

## License

Apache 2.0.
