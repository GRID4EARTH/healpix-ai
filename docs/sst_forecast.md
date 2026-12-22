# Forecasting the sea-surface temperature, months ahead

Can a convolutional network on the sphere forecast the anomaly of the sea-surface temperature (SST)
several months ahead, up to the time scale of ENSO, and beat persistence and a linear inverse model?
This is the method of the [latent forecast tutorial](tutorials/latent_forecast.md), on a finer grid and for
months instead of days: ERA5, 1979 to 2025.

## The setting

| | |
|---|---|
| Data | ERA5 (ARCO-ERA5 Zarr, public), daily means put on HEALPix NESTED, level 7 (nside 128, 0.46°) and level 5 (nside 32) |
| Time step | one pentad (5-day mean, 73 per year) |
| State | SST anomaly (NaN over land) |
| Forcings | t2m, u10, v10, msl, sensible, latent, net solar and thermal fluxes, sea ice |
| Anomalies | minus an annual cycle per cell (73 pentads, 3 harmonics) and a linear trend per cell, both fitted on the training years |
| Split | train 1979–2010, validation 2011–2017, test 2018–2025 |
| References | persistence, damped persistence, linear inverse model (LIM) on 30 EOFs |
| Scores | RMSE, anomaly correlation, correlation of the Niño 3.4 index, per lead up to 73 pentads; CRPS and spread for ensembles |

## The model

```
state t-1, t  ─┐
forcing t      ├─ encoder ──► z_t ──► propagator ──► z_t+1 ──► decoder ──► x̂_t+1
land, position ┘  (to level 3)           ▲   (latent level, learned decay)      │
                                         │                                     ▼
forcing t+1 ──────────── forcing encoder ┘                residual diffusion: x_t+1 = x̂_t+1 + r,
                                                          r ~ p(r | x̂_t+1, x_t, forcing)
```

* The first convolution of the encoder is `HealPixConv(missing="local_mean")`: land cells (NaN) are
  filled from their valid neighbours inside the stencil.
* Stage 1 (`--stage forecaster`) trains the encoder, the propagator and the decoder on several steps
  in the latent space; the number of steps grows over the epochs.
* Stage 2 (`--stage diffusion`) freezes them and trains an EDM diffusion model on the error of one
  step. Repeated, it gives an ensemble.

`config.operator` replaces the gauge convolution by a graph convolution, a graph attention or a flat
convolution, everything else being equal.

## Results so far

Level 5, test years 2018–2025, 195 start dates. The network has gauge convolutions and 1.5 million
parameters. One training, one random seed. RMSE of the SST anomaly in K:

| Lead (pentads) | 1 | 6 | 18 | 36 | 73 |
|---|---|---|---|---|---|
| Lead, about | 5 days | 1 month | 3 months | 6 months | 1 year |
| Persistence | 0.255 | 0.585 | 0.785 | 0.877 | 0.862 |
| Damped persistence | 0.261 | 0.575 | 0.706 | 0.728 | 0.731 |
| LIM | 0.569 | 0.625 | 0.683 | 0.710 | 0.726 |
| **Network, stage 1** | **0.233** | **0.516** | **0.636** | **0.684** | **0.716** |
| Mean of 8 diffusion members | 0.259 | 0.565 | 0.714 | 0.802 | 1.012 |

Correlation of the Niño 3.4 index:

| Lead (pentads) | 1 | 6 | 18 | 36 | 73 |
|---|---|---|---|---|---|
| Persistence | 0.99 | 0.93 | 0.77 | 0.41 | −0.10 |
| LIM | 0.99 | **0.95** | **0.87** | **0.62** | **0.22** |
| Network, stage 1 | 0.99 | **0.95** | 0.83 | 0.53 | −0.06 |

What this says:

* The deterministic network has the lowest RMSE at the five leads shown. At one year the gain is small
  (0.716 against 0.726 K for the LIM).
* **It does not beat the LIM on El Niño.** From three months on, the LIM follows the Niño 3.4 index
  better, and at one year the network has no skill on it.
* **The first diffusion model is a step back.** The mean of its ensemble is worse than the
  deterministic network at every lead shown, and at one year it is worse than persistence. The cause has not
  been established. Two suspects: errors that build up when each forecast is encoded again, and a
  short training (20 epochs).

## A trap: forcings that contain the answer

In a first run, the network received the true ERA5 fluxes and air temperature of the *future* steps.
The Niño 3.4 correlation at one year was 1.00. This is not a forecast: over the ocean, the air
temperature gives the SST away. The runs above use `forcing_mode: climatology`, where the forcing
anomalies are zero after the start date. Before trusting a forecast, check that nothing in its inputs
was unknown on the day it is made.

## Run it

```bash
pip install -e ".[era5,test]"          # with healpix-analyse >= main 6d592e0

# 1. ERA5 daily means on HEALPix: one year per job, about 20 min and 3 GB per year at levels 7 + 5
python -m healpix_ai.era5.fetch --out data/era5hp --year 1990 --levels 7 5

# 2. pentads, climatology, anomalies
python -m healpix_ai.data.prepare --raw data/era5hp --level 5 --years 1979 2025 --train 1979 2010

# 3. train, then score against the references
python -m healpix_ai.train configs/debug_L5.yaml --stage forecaster
python -m healpix_ai.train configs/debug_L5.yaml --stage diffusion
python -m healpix_ai.evaluate configs/debug_L5.yaml --members 8
```

Check `forcing_mode` in the configuration before a run. `configs/L7.yaml` is the level-7 version; no
score is given for it here.

`scripts/hpc_era5.sbatch` and `scripts/hpc_train.sbatch` run the same steps on the Ifremer `hpc`
cluster (Slurm).

| Machine | Use |
|---|---|
| garoupe (3 × T4, driver 470, CUDA ≤ 11.4) | debug at level 5, with PyTorch built for CUDA 11.8 and `amp: false` (no bf16); the Triton kernels of healpix-analyse need CUDA 12, so its PyTorch paths run |
| hpc (A100 80 GB or H200, 2 GPUs per user) | level 7 |
