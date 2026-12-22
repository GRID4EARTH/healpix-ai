# HEALPix for deep learning, the essentials

You know PyTorch, and your data cover the Earth. This page gives what changes when the image becomes
a sphere.

## Why not a latitude-longitude image?

On a latitude-longitude grid, a pixel near a pole covers far less ground than one at the equator, and
the left and right edges are neighbours that a planar convolution does not see. HEALPix cuts the
sphere into cells of **equal area**, with no edge.

## The grid

The sphere starts as 12 base cells. Each level cuts every cell into four.

| Level | Cells, `12 * 4**level` | Size of a cell |
|---|---|---|
| 0 | 12 | 6 500 km |
| 4 | 3 072 | 410 km |
| 7 | 196 608 | 51 km |
| 10 | 12.6 million | 6.4 km |
| 20 | 13 million million | 6.2 m |

In **NESTED** order, the children of cell `i` are `4 * i` to `4 * i + 3`, one level finer. So the
order of the cells is already a pyramid:

```python
parent = cell_ids // 4
coarse = x.unflatten(-1, (-1, 4)).mean(-1)      # full sphere: one level coarser, exactly
```

Everything here uses NESTED order. Maps written in RING order must be reordered first.

## The tensors

An image is `[batch, channels, height, width]`. A HEALPix field has one spatial axis:

```
[batch, channels, cells]        cells = 12 * 4**level on the full sphere
```

A regional field works too: give the layers its `cell_ids`, and `cells = len(cell_ids)`.

## The layers

The spatial layers come from [healpix-analyse](https://github.com/GRID4EARTH/healpix-analyse).

| On an image | On HEALPix | Notes |
|---|---|---|
| `Conv2d(3)` | `HealPixConv(level, c_in, c_out, kernel_sz=3)` | the kernel is turned to the local north at every cell |
| `Conv2d(3, stride=2)` | `HealPixConv(level, ..., stride=2)` | from `level` to `level - 1` |
| `ConvTranspose2d` | `HealPixConvTranspose(level, ...)` | from `level - 1` to `level` |
| `GroupNorm` | `HealPixGroupNorm(groups, c)` | takes a mask of the valid cells |
| 1 × 1 convolution | `torch.nn.Conv1d(c_in, c_out, 1)` | nothing spherical in it |
| window attention | `HealPixWindowAttention(level, c, heads, window_level)` | |
| global mean | `x.mean(-1)` | the areas are equal: no weights |

`healpix_ai.models.blocks` assembles them into the usual bricks, used by all the tutorials:

```python
from healpix_ai.models.blocks import ConvNormAct, ResBlock, Down, Up

ConvNormAct(level, c_in, c_out)     # convolution, norm, activation
ResBlock(level, c)                  # x + two of them
Down(level, c_in, c_out)            # level -> level - 1
Up(level, c_in, c_out)              # level - 1 -> level
```

A small classifier, from level 4 to level 2:

```python
import torch
from torch import nn
from healpix_ai.models.blocks import ConvNormAct, Down, ResBlock

net = nn.Sequential(
    ConvNormAct(4, 1, 16), ResBlock(4, 16),
    Down(4, 16, 32), ResBlock(3, 32),
    Down(3, 32, 64), ResBlock(2, 64),
    nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 10))
net(torch.randn(8, 1, 3072)).shape      # [8, 10]
```

## Missing data

Land in an ocean field, clouds, the outside of a swath: real maps have holes. Mark them with NaN, then:

1. give the network a channel that says which cells were seen;
2. make the first convolution `HealPixConv(..., missing="local_mean")`: it completes its stencil with
   the mean of the valid neighbours. Follow it with `torch.nan_to_num` for the cells far from any
   data;
3. compute the loss on the valid cells of the target only.

The [U-Net tutorial](../tutorials/unet.md) does all three.

## Pitfalls

* **RING order.** The network runs without an error on a RING map and learns badly, because the
  neighbours are wrong.
* **The level is part of the layer.** `HealPixConv(4, ...)` works on level-4 maps only. After `Down`,
  the next layer has `level - 1`.
* **Device.** healpix-analyse layers built with `device=None` go to the GPU when there is one. The
  blocks of healpix-ai pass the argument on: give it explicitly, then call `net.to(device)` for the
  ordinary PyTorch layers.
* **Where on Earth?** A convolution is the same everywhere: it does not know the Pacific from the
  Atlantic. When the place matters, add it as channels, as in the
  [U-Net tutorial](../tutorials/unet.md), or let the last mean have weights, as in the
  [ResNet tutorial](../tutorials/resnet.md).
* **North.** The kernels know where north is. This is what you want for wind, waves and shadows. The
  orientation is undefined at the two poles.
* **Group normalisation removes the amplitude of a map.** When the amplitude is the answer, as in an
  autoencoder, leave a path without normalisation, as in the
  [forecast tutorial](../tutorials/latent_forecast.md).

## Going further

The healpix-analyse documentation describes every layer, and its
[recipes](https://github.com/GRID4EARTH/healpix-analyse/tree/main/docs/ai/recipes) show more
architectures: Swin transformer, masked autoencoder, neighbourhood attention, multi-GPU training.
They run on random numbers, to show how the layers fit together. The tutorials here solve a problem
and measure the result.
