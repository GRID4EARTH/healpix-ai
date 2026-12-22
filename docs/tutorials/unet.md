# U-Net: map the storms, with a gap in the data

One map in, one map out, on the same cells. This is the network for a mask, a corrected field, a
filled gap or a change of variable. Here: which cells belong to a storm, when part of the map is
missing?

```bash
python -m healpix_ai.tutorials.unet
```

Code: [`healpix_ai/tutorials/unet.py`](../../healpix_ai/tutorials/unet.py).

:::{admonition} At a glance
:class: tip

- **In**: one map with missing cells, `[batch, 1, 3072]`
- **Out**: one score per cell, `[batch, 1, 3072]`
- **Compared with**: a threshold on the map without its background
- **You learn**: skip connections, missing data, a loss for rare targets
:::

## The problem

The maps are those of the [ResNet tutorial](resnet.md), with a missing band, like the ground between
two satellite passes. The missing cells are NaN. The target is the mask of the storms, everywhere,
**including under the gap**.

```python
from healpix_ai.tutorials.toy import StormMaps

x, count, mask = StormMaps(level=4).sample(32, gap=True)      # x has NaN
```

## The network

```
level 4  map ─► block ───────────── skip ─────────────► merge ─► block ─► mask
                  └► Down                             Up ┘
level 3                └► block ─── skip ───► merge ─► block
                            └► Down         Up ┘
level 2                          └► block ──┘
```

* **Going down**, each cell sees farther: this is the context.
* **Going up**, the detail comes back.
* **The skip connections** bring the fine maps of the way down straight to the way up. Without them,
  the edges of the storms would be blurred.

### The gap

Two lines handle the missing data:

```python
self.stem = ConvNormAct(level, c_in + 1, 16, missing="local_mean")

seen = torch.isfinite(x).all(1, keepdim=True).to(x.dtype)
h = torch.nan_to_num(self.stem(torch.cat([x, seen], 1)))
```

The first convolution replaces a missing neighbour by the mean of the valid ones. The extra channel
`seen` tells the network where the data are real.

### The loss

Storms cover 1.5 % of the cells. With the cross-entropy alone, answering "no storm" everywhere is
already a good score. The Dice loss, which measures the overlap of the two masks, is added to it.

## The result

The score is the intersection over union (IoU): the number of cells in both masks, divided by the number in at
least one. 1 is perfect, 0 is no overlap.

On 2000 new maps:

| IoU | Seen cells | Edge of the gap | Heart of the gap |
|---|---|---|---|
| Threshold on the map without its background | 0.28 | 0.13 | 0.00 |
| **U-Net** (170 000 parameters) | **0.55** | **0.25** | 0.02 |

The *edge* is the part of the gap within two cells of the data; the *heart* is the rest. The smoothing
and the threshold of the simple method, and the threshold of the U-Net, were tuned on other maps.

The training takes 4 minutes on a small GPU (Tesla T4), and about 30 on a laptop CPU.

![Two test maps: input, true storms, U-Net, threshold](../figures/unet.png)

*The first two test maps with storms both in the seen part and under the edge of the gap.*

The U-Net draws storms as round, complete shapes, because it has learned what a storm looks like.
When the edge of the gap cuts a storm, it completes the hidden part.

In the heart of the gap the score is close to zero, and this is right: a storm that is entirely
hidden leaves no trace in the data, and nobody can place it. **A network fills a gap with what the
surroundings tell, not with what is missing.** Always score the filled cells apart from the others:
one number for the whole map would hide this.

An IoU of 0.55 on the seen cells is far from perfect. Storms are only about 20 cells large, so a border shifted by
one cell already costs a lot, and the weakest ones are lost in the background.

## Try

* Fill the gap instead: give the complete map as the target and use a squared error.
* If your target has missing cells too, leave them out of the loss: `loss[torch.isfinite(target)].mean()`.
* A larger U-Net: the
  [U-Net recipe](https://github.com/GRID4EARTH/healpix-analyse/blob/main/docs/ai/recipes/unet.md) of
  healpix-analyse, or [hpx-unet](../../rust/hpx-unet/README.md) when training time matters.

Next: [forecast the maps that follow](latent_forecast.md).
