# Gauge_Equiv: what does a convolution need to know about the sphere?

Code and run records of the paper *What Does a Convolution Need to Know about the
Sphere? Local-Frame HEALPix, Graph, and Planar U-Nets Reconstructing Global Sea Surface
Temperature from the Wind* (Delouis, Odaka, Tétaud; in preparation for *Artificial
Intelligence for the Earth Systems*, AMS).

The test: reconstruct the monthly ERA5 SST anomaly on HEALPix (`nside` 32) from the
10 m wind of the same month. U-Nets with a common backbone differ by their spatial
operator and its resampling: local-frame HEALPix convolution (1, 2 or 4 gauges), planar convolution
on a latitude–longitude grid, isotropic GCN and GAT on the HEALPix mesh; a per-pixel
linear regression gives the skill reachable without spatial context.

## Layout

| Path | Content |
|---|---|
| `scripts/reconstruct.py` | Runner: preprocessing (train-only fits), training (epoch chosen on 2006–2015), scores on 2016–2025. Options for the controls: `--rotate`, `--rotate-roundtrip`, `--iso-squares`, `--wind-frame`, `--target curl\|lap`, `--train-years`, `--nside`. Saves the test predictions as `runs/<run>_pred_test.npy` (not stored here). |
| `scripts/bootstrap.py` | Paired block bootstrap over the nine test years from the saved test predictions; output `bootstrap_a100.json` and `bootstrap_a100.txt`. |
| `scripts/check_wind_mirror.py` | The input grids are a mirror image of the Earth (`phi` = -longitude, from `data_prep`), so the geographic east is -e_phi. Checks on a known wind that `wind_in_frame` and `rotate_fields` of `reconstruct.py` (with `MIRROR = True`) return the wind in the kernel frame and the wind of the rotated physics; before the fix of December 2026 they turned it by the opposite angle. |
| `scripts/ge_wind_fix.sh` | The 18 reruns after that fix (garoupe, three T4): rotated physics (tag `rot2`, supplement S4) and wind in the kernel frame (tag `isowf2`, supplement S6). The runs tagged `rot` and `isowf` predate the fix. |
| `scripts/ge_wind_fix_cpu.sbatch` | The same 18 runs on the hpc cpu partition, one per array task; scored in `review_scores.json` (groups `rot2`, `isowf2`). The garoupe replicate is kept in `scripts/runs_t4/` (groups `rot2_t4`, `isowf2_t4`), and S4 and S6 report the mean of the two (six trainings). |
| `scripts/ge_scores_windfix.sbatch` | `review_scores.py` after them (groups `rot2`, `isowf2`). |
| `scripts/ge_review4.sbatch` | 27 cpu runs: the true wind curl (`--target curl`, tag `curl2`, Table 6 of the paper; the relative vorticity, from the B mode of the spin-1 wind on the mirrored grid) for eight networks and three seeds, and the rotated physics with the aligned frame and the wind left in the frame of the physics (`--rotate --rotate-physwind`, tag `rot3`, supplement S4). The runs tagged `curl` used a target that differs from the vorticity by the sign of one term; it is kept as `--target shear`. |
| `scripts/ge_review5.sbatch` | 21 cpu runs: the frames turned by A cos(colatitude) with the mean of the RMS channels, with the east-north wind (tag `iso`) and with the wind in the kernel frame (`--wind-frame lat<A>`, tag `isowf2`; paper section 5c, supplement S6), and the rotated physics with the `phi` kernel and the wind left in the frame of the physics (tag `rot3`, supplement S4). |
| `scripts/ge_review6.sbatch` | 100 cpu runs, eight seeds (0 to 7): the `phi` frame, the frames turned by A cos(colatitude) (`lat45`, `lat90`, `lat180`), the smooth turn that depends on longitude, 90° sin(colatitude) cos(grid longitude) (`lon90`), and the planar network, with the east-north wind (tag `isoc`) and with the wind in the kernel frame (`--wind-frame`, tag `isowfc`; Table 5 of the paper, supplement S6); and seeds 3 to 7 of the four rotated-physics runs of the local-frame network (tags `rot2`, `rot3`; supplement S4). `review_scores.py` pools them in the groups `c8` and `rotc` (models of a second tag are named `<model>@<tag>`) and prints the standard error over seeds. |
| `scripts/ge_review7.sbatch`, `scripts/ge_scores_review7.sbatch` | 77 cpu runs, eight seeds, that test the review of the eight-seed controls: the `phi` frame, the frame turned by 90° cos(colatitude) and the planar network with separate wind amplitudes as in the main protocol (tag `main8`); the turn 45° sin(colatitude) cos(grid longitude) (`lon45`), the turn by +90° in the Northern Hemisphere and -90° in the Southern one (`stp90`, latitude only, discontinuous) and the constant turn `rot90`, with the east-north wind (tag `isoc`) and with the wind in the kernel frame (tag `isowfc`); and seeds 3 to 7 of the planar network on the rotated physics (tag `rot2`). The scoring job runs `review_scores.py --only c8 rotc m8`, which rescores these groups and merges them into `review_scores.json`. For these eight-seed groups the bootstrap also gives `d_mse_ci_hier`, an interval in which the seeds of each model are resampled together with the test years (Table 5 and appendix B of the paper, supplement S4 and S6). |
| `scripts/ge_scores_review9.sbatch` | No training. Intervals of the differences of R² of the fluctuations with the seeds and the test years resampled, for the eight-seed groups (`c8`, `rotc`, `m8`; key `d_r2_fluct_ci_hier` of `review_scores.json`), quoted in sections 5b and 5c of the paper and in sections S4 and S6 of the supplement. The numbers already stored are unchanged. |
| `scripts/ge_scores_review8.sbatch`, `scripts/check_wind_mirror.py`, `scripts/rms_mean_check.py` (`ge_rms_check.sbatch`) | No training. Direct contrasts between the matched turns with longitude and with latitude (seeds and test years resampled, merged into `review_scores.json`); analytic check of the wind rotations and of the curl on the mirrored grid, on a solid-body rotation about a tilted axis; distance of the arithmetic mean of the RMS wind channels from the rotation invariant (Table 5 caption). |
| `scripts/check_frames.py` | Checks the gauge angles used by `--wind-frame` against the rotation matrices of `healpix-analyse`, and the turned frames `rot<deg>` / `lat<deg>`. The frames `lon<deg>` and `stp<deg>` are built the same way in `unet_ha.py` and `reconstruct.py`. |
| `scripts/review_scores.py` | Revision (Dec. 2026): scores of every run with saved predictions on the unclipped anomaly (R², split into time-mean error and fluctuations, R² of the fluctuations) and the paired block bootstrap of the revised tables; output `review_scores.json`. `rescore.py` does the scores alone for one tag. |
| `scripts/ge_review3.sbatch` | Third review (Dec. 2026): `clip_check.py` and Fig. 4 rebuilt by `skill_maps.py`. |
| `scripts/ge_review2.sbatch` | Second review (Dec. 2026): GCN with a cell weight, GAT, frame turned by 90° cos(colatitude) and per-pixel MLP with position under the global trend (`--trend global`), then `review_scores.py`. |
| `scripts/ge_review.sbatch` | Slurm array of the revision runs: trend removal (`--trend lin|none|global`), GCN with a cell weight (`gcns`), graph networks at 300 epochs, turned frames, per-pixel MLPs (`mlp`, `mlpc`), planar network at equal depth at `nside` 64 (`flat:N16:L5`). |
| `scripts/recon_models.py`, `scripts/unet_ha.py` | Model factory; gauge, GCN and GAT U-Nets on the `healpix-analyse` layers. |
| `scripts/skill_maps.py` | Skill maps and latitude-band skill S0 from the A100 reruns, against the unclipped anomaly (Fig. 4, Table S2). |
| `scripts/clip_check.py` | Where and when the test anomaly leaves the range of the training anomalies (the clipping of section 4b), and the share of the MSE it carries; output `clip_check.json`. |
| `scripts/pareto_figure.py` | Pareto figure (Fig. 3) from `pareto_agg.txt`. |
| `scripts/frames_figure.py` | Frame figure (Fig. 5) from `review_scores.json`: skill on the fluctuations versus the turn of the frame, and skill by latitude band. |
| `scripts/main_chain.sh`, `pareto_chain.sh`, `ablation_chain.sh`, `controls_chain.sh` | The runs of the paper: test-score table, Pareto fronts, ablations, controls. |
| `scripts/runs/` | One JSON per run (273): spec, seed, tag, parameters, learning curves, validation and test MSE (K²). |
| `scripts/runs_global/`, `runs_lin/`, `runs_none/` | Run records with the other removals of the trend (global quadratic per channel, linear per month and cell, none): Table 3 of the paper, and Table 7 for `runs_global/`. |
| `scripts/test_scores.csv`, `scripts/pareto_agg.txt` | Per-seed and per-configuration summaries of `runs/`. |
| `scripts/e1_pareto.py` | Forecasting U-Nets of the appendix (12 months → next 12 months). |
| `forecast/unet_runs/` | Run records of the forecasting U-Nets of the appendix (`scripts/e1_pareto.py`, N = 32 and 64, three seeds). |
| `forecast/latent_sweep/` | Configurations and test scores of the latent forecaster with swapped operators (the `healpix_ai` package of this repository, `scripts/make_sweep.py`, widths 4 to 16 with three seeds, larger widths with one). |
| `src/` | PyTorch modules of our first implementation imported by the factory (planar U-Net, GCN and GAT layers, HEALPix–grid projection). |
| `data_prep/` | Notebooks that build the inputs (outputs cleared): `gen_dataset.ipynb` (monthly means of ARCO-ERA5) and `CNN_ecmwf-HEAL.ipynb` (projection onto HEALPix; its data cells, up to the `np.save` of the `*_heal_<nside>.npy` arrays). |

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
`test_heal_<nside>.npy` (ERA5 monthly means 1940–2025 on HEALPix, channels u10,
sqrt<u10²>, v10, sqrt<v10²>, …, SST last) from `scripts/`. The monthly means of the hourly
ERA5 fields (ARCO-ERA5, `gs://gcp-public-data-arco-era5`, 0.25°) are computed by
`data_prep/gen_dataset.ipynb` (anonymous access to the public bucket), including the root
mean squares of the wind components, and projected onto HEALPix by the data cells of
`data_prep/CNN_ecmwf-HEAL.ipynb` (bicubic spline at the cell centres for the wind, mean
over the cell for the SST, land from GEBCO): set `nside = 32` (or 64) in its third cell,
point `data_path` to the folder holding `era5_monthly_means.zarr` and `gebco_2048.fits`
(elevation of the GEBCO_2025 grid, doi:10.5285/37c52e96-24ea-67ce-e063-7086abc05f29,
resampled to HEALPix `nside` 2048; not stored here), and run the cells up to the `np.save` of
`train/valid/test_heal_<nside>.npy` and `dem_<nside>.npy`. The arrays are not stored here.

## Reproducing the paper

From `scripts/` (each chain skips the runs whose JSON already exists):
`main_chain.sh`, `pareto_chain.sh`, `ablation_chain.sh`, `controls_chain.sh`, then
`python skill_maps.py` (with `PYTHONPATH=$HA_MAIN`) and
`python pareto_figure.py pareto_agg.txt fig4_pareto_indep.pdf` and
`python frames_figure.py review_scores.json fig6_frames.pdf`.

The run records (JSON) are stored here, the test predictions (`*_pred_test.npy`) are not, and the
skill maps, `rescore.py`, `bootstrap.py` and `review_scores.py` read them. In a fresh checkout they
are made by training the runs again: `--need-predictions`, or `NEED_PREDICTIONS=1` in the
environment of the chains and of the sbatch files, trains the runs whose predictions are not on
disk and replaces their record. For the skill maps:

```bash
python reconstruct.py --need-predictions --tag a100 --seeds 0 1 2 --runs pix heal:G1:N16 flat:N16
python skill_maps.py
```

The other runs of the main comparison take the same command with `heal:G1:N32 flat:N32 gcn:N32
gat:N32`, and those of the later comparisons are listed in the `ge_review*.sbatch` files.

The forecasting U-Nets (`e1_pareto.py`) build their arrays by executing the data cells of
`data_prep/CNN_ecmwf-HEAL.ipynb`, in which `data_path` must be set as above (`--notebook` gives
another copy; `--nside` replaces the value of the notebook).

The main runs were made on an NVIDIA RTX PRO 6000 (Pangeo EOSC), the controls on
NVIDIA A100 GPUs (Ifremer cluster).
