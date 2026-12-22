# ResNet: count the storms

One map in, one answer out. The answer can be a class, a number or an index. Here: how many storms are
there on this planet, 0, 1, 2, 3 or 4?

```bash
python -m healpix_ai.tutorials.resnet
```

Code: [`healpix_ai/tutorials/resnet.py`](../../healpix_ai/tutorials/resnet.py).

:::{admonition} At a glance
:class: tip

- **In**: one map, `[batch, 1, 3072]`
- **Out**: 5 scores per map, for 0 to 4 storms
- **Compared with**: counting the local lows
- **You learn**: residual blocks, going down in level, the mean over the sphere
:::

## The problem

Each map has 3072 cells (level 4). A storm is a compact low, 15 to 24 degrees across, on top of a random
background that has lows of its own, of every size. Some storms are easily seen, others are hidden by
the background. Noise is added.

```python
from healpix_ai.tutorials.toy import StormMaps

x, count, mask = StormMaps(level=4).sample(32)      # [32, 1, 3072], [32], [32, 3072]
```

The maps are made on the fly: the network never sees the same one twice, so it cannot learn them by
heart. With real data you have a fixed set of maps, and must watch a validation score.

## The network

```
map ─► convolution ─► block ─► Down ─► block ─► Down ─► block ─► mean over the sphere ─► 5 scores
level 4               4        4→3     3        3→2     2
channels 16           16       32      32       64      64
```

* **A residual block** adds a correction to its input, `x + f(x)`. The gradient has a direct way back,
  so deep networks train.
* **`Down`** divides the number of cells by four. At level 2 a cell is 15 degrees wide, the size of a
  storm.
* **The mean over the sphere** turns the map into one vector. All the cells have the same area, so
  the mean has no weights. A latitude-longitude image would need the cosine of the latitude here.

The whole network is this:

```python
def forward(self, x):                          # [B, C, N]
    h = self.stages(self.stem(x))              # [B, 64, N / 16]
    return self.head(h.mean(-1))               # [B, 5]
```

It is trained with the usual cross-entropy, 1000 batches of 32 maps.

## The result

On 4000 new maps:

| | Exact count | Mean error (storms) |
|---|---|---|
| Always the same answer | 20 % | 1.20 |
| Counting the local lows | 45 % | 0.73 |
| **ResNet** (121 000 parameters) | **78 %** | **0.22** |

*Counting the local lows* is what one would do without a network: remove the large-scale background,
then count the local minima below a threshold. The smoothing and the threshold were tuned on 4000
other maps, so that the comparison is fair.

The training takes 4 minutes on a small GPU (Tesla T4), and about 20 on a laptop CPU.

![Three maps with their storms outlined, and the confusion matrix](../figures/resnet.png)

*The first test maps with one, three and four storms. The black lines are the true storms. Right: for each true
number, the share of the maps given each answer.*

The ResNet is almost never wrong by more than one storm. It does best with no storm at all (96 %) and
worst with three (62 %): each storm is one more chance to miss a weak one or to be fooled by the
background. In the first map it misses a storm that the simple method finds.

## Try

* Another question on the same maps: replace the 5 scores by one number and the cross-entropy by a
  squared error, for instance to predict the depth of the deepest storm.
* A regional map: give the `cell_ids` of the region to every layer (see
  [the essentials](../start/basics.md)). The mean over the sphere becomes the mean over the region.
* A deeper network: the
  [ResNet recipe](https://github.com/GRID4EARTH/healpix-analyse/blob/main/docs/ai/recipes/resnet.md)
  of healpix-analyse.

Next: [say where the storms are](unet.md).
