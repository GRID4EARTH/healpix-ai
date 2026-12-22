# U-Net: see the ocean under the clouds

One map in, one map out, on the same cells. This is the network for a filled gap, a mask, a corrected
field or a change of variable. Here: what is the temperature of the ocean where clouds hide it?

```bash
python -m healpix_ai.tutorials.unet
```

Code: [`healpix_ai/tutorials/unet.py`](../../healpix_ai/tutorials/unet.py).

:::{admonition} At a glance
:class: tip

- **In**: the sea-surface temperature with holes, and the land mask, `[batch, 2, 12288]`
- **Out**: the complete map, `[batch, 1, 12288]`
- **Compared with**: filling from the neighbours, and optimal interpolation
- **You learn**: skip connections, missing data, how to score a filled gap
:::

![A map with holes and three ways to fill it](../figures/unet.png)

*3 December 2015, during a strong El Niño. The clouds hide the warm tongue of the equatorial Pacific, except
its western tip. Filling from the neighbours spreads this tip into a blob. The U-Net draws the tongue
up to the coast of Peru, a little too cool in the north-east.*

## The problem

An infrared satellite sees the temperature of the sea only where the sky is clear. Here the maps are
complete, from ERA5, and we hide part of them: random cloud fields, and one band without any orbit.
About 55 % of the ocean is hidden. So the truth is known under the clouds, and the filled cells can be
scored.

The maps are anomalies: the usual temperature of the season is subtracted
([how the data are prepared](index.md)). There is one map every ten days, on cells of 200 km: 1132 for the training
(1979–2009) and 255 for the test (2015–2021). The clouds are drawn again at each step, so
the network never sees the same picture twice.

## The network

```
level 5  map ─► block ───────────── skip ─────────────► merge ─► block ─► map
                  └► Down                             Up ┘
level 4                └► block ─── skip ───► merge ─► block
                            └► Down         Up ┘
levels 3 and 2                   └► ... ────┘
```

* **Going down**, each cell sees farther: this is the context.
* **Going up**, the detail comes back.
* **The skip connections** bring the fine maps of the way down straight to the way up. Without them,
  the fronts and the eddies would be blurred.

### The holes

The hidden cells are NaN, and so is the land. Two lines handle them:

```python
self.stem = ConvNormAct(level, c_in + 1 + 3, widths[0], missing="local_mean")

seen = torch.isfinite(x).all(1, keepdim=True).to(x.dtype)
```

The first convolution replaces a missing neighbour by the mean of the valid ones. The channel `seen`
tells the network where the data are real. Three more channels give the position of each cell: the warm
tongue is always at the same place.

### The loss

A squared error on the ocean, seen and hidden cells together. The land is left out of the loss.

## The result

RMS error on the hidden cells, in °C, on the 255 test maps:

| | All hidden cells | Edge of the holes | Heart of the holes |
|---|---|---|---|
| Climatology: the usual temperature | 0.82 | 0.80 | 0.83 |
| Filled from the neighbours | 0.60 | 0.46 | 0.69 |
| Optimal interpolation | 0.61 | 0.51 | 0.67 |
| **U-Net** (1.2 million parameters) | **0.55** | **0.43** | **0.62** |

The *edge* is within two cells of the data; the *heart* is the rest.

* *Filled from the neighbours*: each hole is filled step by step by the mean of the cells around it.
* *Optimal interpolation* is the classic method of oceanography. It knows the main patterns of the
  past (EOFs) and finds the most likely mixture given the cells that are seen.

Their settings are chosen on 2010–2014. Going beyond the range tried in the script changes their
error by less than 0.01 °C.

The training takes 30 minutes on a small GPU (Tesla T4).

**The U-Net is the best everywhere**, by 7 to 9 %. It does the work of both references: it continues what
it sees at the edge, like the first, and knows the large patterns, like the second.

**The heart of a hole stays uncertain.** The error there is still three quarters of that of the climatology. A
network fills a gap with what the surroundings and the past tell, not with what is missing: an eddy
that is entirely hidden leaves no trace. Always score the filled cells apart from the others, and the
heart apart from the edge. One number for the whole map would hide this.

The clouds of this example are drawn at random. Real clouds depend on the weather and often on the
temperature below them, so train on real cloud masks before using this on satellite data.

## Try

* Several days: give the map of ten days before as one more channel, with its own holes. The ocean
  changes slowly.
* An uncertainty: predict a mean and a variance, with a Gaussian likelihood as the loss.
* If your target has missing cells too, leave them out of the loss: `loss[torch.isfinite(target)].mean()`.
* A larger U-Net: the
  [U-Net recipe](https://github.com/GRID4EARTH/healpix-analyse/blob/main/docs/ai/recipes/unet.md) of
  healpix-analyse, or [hpx-unet](../../rust/hpx-unet/README.md) when training time matters.

Next: [forecast the maps that follow](latent_forecast.md).
