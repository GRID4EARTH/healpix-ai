# healpix-ai

Deep learning for data on the sphere: weather, ocean, climate, satellite images.

`healpix-ai` answers the question *how do I train a network on HEALPix data*: which network to take,
how to build it, how to train it, and how to know what it is worth. The layers (convolution,
resampling, normalisation, attention) come from its companion
[healpix-analyse](https://grid4earth.eu/healpix-analyse/).

```bash
git clone https://github.com/GRID4EARTH/healpix-ai.git
cd healpix-ai
pip install -e ".[tutorials]"
```

New to HEALPix? Read [the essentials](start/basics.md) first: the grid, the tensors, the layers,
missing data.

## Find the network for your problem

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} The objects in a map
:link: tutorials/resnet
:link-type: doc

What is there, and where. **ResNet**: find the tropical storms in the wind, then follow them.
:::

:::{grid-item-card} One answer per cell
:link: tutorials/unet
:link-type: doc

A mask, a filled gap, a corrected field. **U-Net**: the temperature of the ocean under the clouds.
:::

:::{grid-item-card} The next maps of a sequence
:link: tutorials/latent_forecast
:link-type: doc

The weather of the next ten days: one best forecast with an **LSTM**, or many plausible ones with a
**diffusion** model, in a latent space.
:::

:::{grid-item-card} A description of each place
:link: embedding
:link-type: doc

Without labels, to search or classify later. **Vision transformer** (ViT), self-trained: build your
own embedder.
:::
::::

Start with the U-Net: it is the shortest.

## The results

One line per question, on years or regions that the training has not seen. Each page gives all the scores, and says where
a simple method does as well.

| Question | Method | Score | Its result | Compared with |
|---|---|---|---:|---|
| [Find the tropical storms, each map alone](tutorials/resnet.md) | ResNet | F1 score, higher is better | **0.89** | 0.76, maxima of the curl |
| [Sea temperature under the clouds](tutorials/unet.md) | U-Net | error in °C | **0.391** | 0.404, optimal interpolation |
| [Pressure five days ahead](tutorials/latent_forecast.md) | LSTM | error in hPa | **4.82** | 6.34, linear regression |
| [Sea-surface temperature three months ahead](sst_forecast.md) | latent forecast | error in °C | **0.636** | 0.683, linear inverse model |
| [ERA5: fill a hole of 1600 km](foundation.md) | foundation model | error, 1 = usual weather | **0.069** | 0.118, best linear method |
| [ERA5: the rain, from 100 labelled maps](foundation.md) | foundation model | error, 1 = usual rain | **0.227** | 0.272, ResNet |
| [ERA5: the tropical storms, from 100 labelled maps](foundation.md) | foundation model, only the head trained | F1 score, higher is better | **0.843** | 0.737, maxima of the curl |
| [Sentinel-2: find the same place in another season](embedding.md) | embedder | found, higher is better | **44 %** | 3 %, band statistics |
| [Sentinel-2: read the crop from two dates](embedding.md) | embedder | right, higher is better | 89.0 % | **89.6 %**, band statistics |

## Real cases

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Sea-surface temperature, months ahead
:link: sst_forecast
:link-type: doc

The latent forecast on ERA5, against persistence and a linear inverse model: what works, and what
does not yet.
:::

:::{grid-item-card} A foundation model for ERA5
:link: foundation
:link-type: doc

A small masked model of the weather, trained without labels, then used for the rain and the storms with few
examples: where it helps, and where a simple method does as well.
:::

:::{grid-item-card} An embedder for Sentinel-2
:link: embedding
:link-type: doc

Trained without labels on four seasons, tested on the land cover and on the crops: it finds a place again, and does
not read the classes better than the band statistics.
:::

:::{grid-item-card} hpx-unet, the fast trainer
:link: hpx_unet
:link-type: doc

U-Nets trained on one GPU by a Rust and CUDA program, without Python, for when training time matters.
:::
::::

The code of a study of the gauge convolution against other
operators is in [`papers/gauge_equiv`](../papers/gauge_equiv/README.md).

For the signature of any function, see the [API reference](api/index.md).

```{toctree}
---
maxdepth: 1
caption: Getting started
hidden: true
---
Installation <start/installation>
Essentials <start/basics>
```

```{toctree}
---
maxdepth: 2
caption: Tutorials
hidden: true
---
tutorials/index
```

```{toctree}
---
maxdepth: 1
caption: Real cases
hidden: true
---
Sea-surface temperature <sst_forecast>
Foundation model for ERA5 <foundation>
hpx-unet <hpx_unet>
```

```{toctree}
---
maxdepth: 2
caption: Reference
hidden: true
---
API <api/index>
```
