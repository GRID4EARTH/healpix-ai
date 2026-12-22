# Tutorials

Each tutorial solves a problem from start to finish and compares the network with simple methods.

| You want | Network | Page |
|---|---|---|
| one answer per map: a class, a count, an index | ResNet | [Find El Niño in the weather](resnet.md) |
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

Add `--quick` to check in a minute that everything is installed (it runs on random maps, without a
download, and the scores mean nothing), and `--out my_dir` to choose where the results go. The last one,
the embedder, needs your own maps.

## The data: ERA5

ERA5 is the reanalysis of the European Centre (ECMWF): the weather of the whole planet, hour by hour,
rebuilt from the observations. The tutorials use the low-resolution copy published by
[WeatherBench 2](https://weatherbench2.readthedocs.io/), which is read without an account.
`healpix_ai/tutorials/era5.py` puts it on HEALPix cells and keeps it in `data/tutorials`, or in the
directory given by `HEALPIX_AI_DATA`.

| Name | Field | Maps | Size on disk |
|---|---|---|---|
| `msl`, `t2m`, `u10` | pressure at sea level, air temperature at 2 m, eastward wind at 10 m | daily, level 4 (3072 cells of 410 km) | 99 MB each |
| `sst_coarse` | temperature of the sea surface | daily, level 4 | 99 MB |
| `sst` | temperature of the sea surface, up to 2021 | every 10 days, level 5 (12 288 cells of 200 km) | 40 MB |

```python
from healpix_ai.tutorials import era5

days, pressure = era5.load("msl")                      # [16071], [16071, 3072]: 1979 to 2022
anomaly, usual = era5.anomalies(days, pressure)        # minus the usual value of the season
```

Three rules hold in all the tutorials:

* **The years are cut in three.** The networks learn on 1979–2009. The settings are chosen on
  2010–2014. The scores are those of 2015–2022, used once, at the end.
* **The season is removed first.** Knowing that January is cold is no skill. The usual annual cycle is
  computed on the training years only, and subtracted.
* **The opponent is a good one.** Each network is compared with the simple methods a specialist would
  use, with their settings chosen on the same years.

*ERA5: Hersbach et al. (2020), Copernicus Climate Change Service. The tutorials contain modified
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
ResNet: find El Niño <resnet>
U-Net: the ocean under the clouds <unet>
LSTM and diffusion: the next ten days <latent_forecast>
ViT: train your own embedder </embedding>
```
