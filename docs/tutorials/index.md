# Tutorials

Each tutorial solves a problem from start to finish and compares the network with simple methods.

| You want | Network | Page |
|---|---|---|
| one answer per map: a class, a count, an index | ResNet | [Count the storms](resnet.md) |
| one answer per cell: a mask, a filled gap, a corrected field | U-Net | [Map the storms](unet.md) |
| the next maps of a sequence, one best forecast | autoencoder + LSTM | [Forecast in a latent space](latent_forecast.md) |
| the next maps, with their uncertainty | autoencoder + diffusion | [Forecast in a latent space](latent_forecast.md) |
| a description of each place, without labels | vision transformer (ViT) | [Train your own embedder](../embedding.md) |

The first three are one command each, with no download: the command makes the data, trains, scores and
draws the figures of the page.

```bash
python -m healpix_ai.tutorials.resnet
python -m healpix_ai.tutorials.unet
python -m healpix_ai.tutorials.latent
```

Add `--quick` to check in a minute that everything is installed (the scores then mean nothing), and
`--out my_dir` to choose where the results go. The last one, the embedder, needs your own maps.

## The toy planet

The data come from `healpix_ai/tutorials/toy.py`, at level 4: 3072 cells of about 410 km. The truth is
known everywhere, and for the weather the best possible forecast is known too. A score can then be
read as a distance to perfection, not only as better or worse than another method.

## From the toy planet to your data

1. Put your data on HEALPix cells, NESTED order, as `[samples, channels, cells]`.
2. Subtract the mean and divide by the standard deviation of each channel, computed on the training
   period only.
3. Replace the `sample` or `simulate` call of the tutorial by your own batches.
4. Keep the comparison with a simple method. If the network does not beat it, look for the reason
   before making the network larger.
5. Split by time or by region, never by random samples: two neighbouring days or cells are almost the
   same sample.

```{toctree}
---
maxdepth: 1
hidden: true
---
ResNet: count the storms <resnet>
U-Net: map the storms <unet>
LSTM and diffusion: forecast <latent_forecast>
ViT: train your own embedder </embedding>
```
