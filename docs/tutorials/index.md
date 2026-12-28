# Tutorials

Each tutorial solves a problem from start to finish and compares the network with simple methods.

| You want | Network | Page |
|---|---|---|
| the objects in a map, and where they are; or one answer per map | ResNet | [Find and follow the storms](resnet.md) |
| one answer per cell: a mask, a filled gap, a corrected field | U-Net | [See the ocean under the clouds](unet.md) |
| the next maps of a sequence, one best forecast | autoencoder + LSTM | [Forecast the next ten days](latent_forecast.md) |
| the next maps, with their uncertainty | autoencoder + diffusion | [Forecast the next ten days](latent_forecast.md) |
| a description of each place, without labels | vision transformer (ViT) | [Train your own embedder](../embedding.md) |

The first three are one command each: the command downloads the data once, trains, scores and draws
the figures of the page.

```bash
python -m healpix_ai.tutorials.resnet
python -m healpix_ai.tutorials.unet
python -m healpix_ai.tutorials.latent
```

Three options are common to all:

* `--quick` checks in a minute that everything is installed. It runs on random maps, without a download, and the
  scores mean nothing.
* `--out my_dir` chooses where the results go.
* `--weights my_dir` keeps the trained networks. The next run reads them instead of training again.

The last one, the embedder, needs your own maps. A larger example uses the same data: [a masked model of the weather](../foundation.md),
pretrained without labels, then tested on the rain and on the storms.

## The data: ERA5

ERA5 is the reanalysis of the European Centre (ECMWF): the weather of the whole planet, hour by hour,
rebuilt from the observations. The tutorials use the low-resolution copy published by
[WeatherBench 2](https://weatherbench2.readthedocs.io/), which is read without an account.
`healpix_ai/tutorials/era5.py` puts it on HEALPix cells and keeps it in `data/tutorials`, or in the
directory given by `HEALPIX_AI_DATA`.

| Used by | Fields | Maps | To download | On disk |
|---|---|---|---|---|
| LSTM, diffusion | ten fields: pressure at sea level, temperature at 2 m, wind at 10 m, water vapour, height of five pressure levels | every 12 hours, 1979–2022, level 4 (3072 cells of 410 km) | 7 GB, 3 minutes | 2 GB |
| U-Net | temperature of the sea surface | every 4 days, 1979–2021, level 5 (12 288 cells of 200 km) | 0.7 GB, 1 minute | 0.1 GB |
| ResNet | divergence and curl of the wind at 10 m | every 6 or 12 hours, 18 years, level 6 (49 152 cells of 100 km) | 24 GB, 15 minutes | 3.4 GB |
| ResNet | observed tracks of the tropical storms (IBTrACS, NOAA) | 1997 to today | 0.15 GB | 1 MB |

The times are those of a good connection. The maps are regridded on the fly: only the last column stays on your disk.

```python
from healpix_ai.tutorials import era5

times, pressure = era5.load("msl")                      # [32142], [32142, 3072]: 1979 to 2022
anomaly, usual = era5.anomalies(times, pressure)        # minus the usual value of the season and hour
```

Three rules hold in all the tutorials:

* **The years are cut in three.** The networks learn on some years, up to 2009. The settings are chosen on
  others, from 2010 to 2014. The scores are those of a third group, after 2015, used once, at the end.
* **The season is removed first.** Knowing that January is cold is no skill. The usual annual cycle is
  computed on the training years only, and subtracted.
* **The opponent is a good one.** Each network is compared with the simple methods a specialist would
  use. They receive the same inputs, and their settings are chosen on the same years.

:::{admonition} This is the second version of the tutorials
:class: note

A first version used fewer inputs, and its networks hardly did better than simple methods. We changed the inputs
and the networks after seeing its scores on the test years. The choices of this version were made on the
validation years only, but the test years of the forecast and of the U-Net are not entirely new to us. Those
of the storms are.
:::

*IBTrACS: Knapp et al. (2010), Gahtan et al. (2024). ERA5: Hersbach et al. (2020), Copernicus Climate Change Service. The tutorials contain modified
Copernicus Climate Change Service information. WeatherBench 2: Rasp et al. (2024).*

## From ERA5 to your data

1. Put your data on HEALPix cells, NESTED order, as `[samples, channels, cells]`.
2. Subtract the mean and divide by the standard deviation of each channel, computed on the training
   period only.
3. Replace the `era5.load` calls of the tutorial by your own maps.
4. Keep the comparison with a simple method. If the network does not beat it, look for the reason
   before making the network larger.
5. Split by time or by region, never by random samples: two neighbouring days or cells are almost the
   same sample.

```{toctree}
---
maxdepth: 1
hidden: true
---
ResNet: find and follow the storms <resnet>
U-Net: the ocean under the clouds <unet>
LSTM and diffusion: the next ten days <latent_forecast>
ViT: train your own embedder </embedding>
```
