# ResNet: find El Niño in the weather

One map in, one answer out. The answer can be a class, a number or an index. Here: how strong is
El Niño today, judging by the weather of a single day?

```bash
python -m healpix_ai.tutorials.resnet
```

Code: [`healpix_ai/tutorials/resnet.py`](../../healpix_ai/tutorials/resnet.py).

:::{admonition} At a glance
:class: tip

- **In**: pressure and eastward wind of one day, `[batch, 2, 3072]`
- **Out**: one number, the Niño 3.4 index in °C
- **Compared with**: a linear regression, which wins
- **You learn**: residual blocks, going down in level, the mean over the sphere, how a validation
  score can mislead
:::

![Pressure and wind during El Niño, and the index from 2015 to 2022](../figures/resnet.png)

*Top: the pressure of 18 November 2015, at the height of an El Niño, then the mean pressure and wind of
the days of strong El Niño (red: more than usual, blue: less). The box is the Niño 3.4 region. Bottom: the
index and its two estimates, smoothed over 15 days for the drawing. Grey: neutral.*

## The problem

During El Niño the equatorial Pacific is warmer than usual. The strength is measured by the **Niño 3.4
index**: the temperature anomaly of the sea surface in the box of the figure. Above 0.5 °C it is El Niño,
below −0.5 °C it is La Niña.

The atmosphere responds to this heat: the trade winds weaken and the pressure swings between the two
sides of the Pacific. The network gets the pressure at sea level and the eastward wind, **never the
temperature**. On the map of one day the signal is buried in the weather: compare the first map of
the figure with the second.

```python
from healpix_ai.tutorials import era5

days, pressure = era5.load("msl")                    # one map per day, 1979 to 2022
anomaly, _ = era5.anomalies(days, pressure)          # minus the usual value of the season
```

## The network

```
maps ─► convolution ─► block ─► Down ─► block ─► Down ─► block ─► weighted mean ─► index
level 4                4        4→3     3        3→2     2        over the sphere
channels 2             32       64      64       128     128
```

* **A residual block** adds a correction to its input, `x + f(x)`. The gradient has a direct way back,
  so deep networks train.
* **`Down`** divides the number of cells by four. At level 2 a cell is 15 degrees wide: the network
  sees the large scales.
* **The mean over the sphere** turns the map into one vector. All the cells have the same area, so a
  latitude-longitude image would need the cosine of the latitude here, and HEALPix does not.

The last step deserves care. A convolution is the same everywhere, and a plain mean forgets where things
are: the network would hardly tell a wind anomaly over the Pacific from the same one over the Atlantic. So each
channel learns its own map of weights for the mean:

```python
def forward(self, x):                                # [B, 2, 3072]
    h = self.stages(self.stem(x))                    # [B, 128, 192]
    h = (h * self.weights).sum(-1)                   # [B, 128]
    return self.head(self.drop(h))                   # [B, 1]
```

Use the plain mean when the place does not matter, for instance to count objects.

It is trained with a squared error, 1500 batches of 64 days. The weights kept are those with the
best score on the validation years.

## The result

On the 2922 days of 2015–2022:

| | RMS error (°C) | Correlation | Right phase |
|---|---|---|---|
| Always the mean | 0.83 | | 44 % |
| **Linear regression** | **0.42** | 0.89 | **71 %** |
| ResNet, plain mean | 0.53 | 0.81 | 64 % |
| ResNet, weighted mean (506 000 parameters) | 0.49 | 0.89 | 66 % |

*Right phase* is the share of the days put in the right class among El Niño, neutral and La Niña. The
regression uses the same maps; its penalty is chosen on the validation years.

Each ResNet trains in 11 minutes on a small GPU (Tesla T4).

**One day of weather is enough to follow El Niño.** Both methods see the event of 2015–2016 and the long
La Niña of 2020–2022, from maps where nothing is visible to the eye. Both underestimate the peak of 2015.

**The linear regression wins.** Two reasons are likely:

* The response of the atmosphere to the heat of the Pacific is close to linear, and the place is what
  matters. A regression has one weight per cell: it is made for this.
* The 11 323 training days are not 11 323 examples. El Niño lasts for months and comes every few
  years, so the network has seen only a handful of events, and learns part of them by heart.

**The validation score was misleading.** On 2010–2014 the weighted ResNet was better than the
regression, 0.35 against 0.38 °C. On 2015–2022 the order is reversed. Five years hold two or three
events: too few to choose between two methods. It would be tempting to go on
changing the network until it wins on the test years too. They would then be validation years, and
the score would mean nothing.

A ResNet is worth its price when the answer depends on shapes that can be anywhere, or on a
combination that is not a sum. Try the regression first: it takes seconds.

## Try

* The mean of ten days instead of one: less weather, fewer examples.
* Three classes instead of a number: `ResNet(4, 2, 3)` and a cross-entropy.
* A regional map: give the `cell_ids` of the region to every layer (see
  [the essentials](../start/basics.md)).
* A deeper network: the
  [ResNet recipe](https://github.com/GRID4EARTH/healpix-analyse/blob/main/docs/ai/recipes/resnet.md)
  of healpix-analyse.

Next: [one answer per cell](unet.md).
