# ResNet: find and follow the storms

One map in, the objects it holds out: what is there, and where. Here: find the tropical storms of the
whole planet in the wind of one instant, then join them from map to map into tracks.

```bash
python -m healpix_ai.tutorials.resnet
```

Code: [`healpix_ai/tutorials/resnet.py`](../../healpix_ai/tutorials/resnet.py) for the network,
[`healpix_ai/tutorials/storms.py`](../../healpix_ai/tutorials/storms.py) for the wind, the tracks and the scores.

:::{admonition} At a glance
:class: tip

- **In**: divergence and curl of the wind at 10 m, `[batch, 2, 49152]`
- **Out**: for each of 3072 coarse cells, the probability of a storm and its place in the cell
- **Compared with**: the maxima of the curl
- **You learn**: vector fields on the sphere, residual blocks, going down in level, detecting objects,
  linking detections into tracks
:::

![The curl of the wind with the storms observed and found, the track of a hurricane, and the share of the storms found](../figures/resnet.png)

*Top: the curl of the wind on 8 September 2017, with the storms observed and those the network finds.
Bottom left: the strongest storm of that day, Hurricane Irma, followed by both methods. Bottom right: share of the positions
that the tracks follow, by strength of the storm.*

## The problem

A tropical storm turns. The **curl** of the wind measures this rotation, and the **divergence** says
where the air of the surface comes together. These two numbers describe the wind without any reference
to north or east, which is what a detector needs: a storm looks the same everywhere on the sphere.

The wind is a vector, so its derivatives are computed with **spin-1 spherical harmonics**, made for
vectors on the sphere:

```
wind u, v ─► spin-1 coefficients ─► divergence and curl coefficients ─► two maps
```

```python
from healpix_ai.tutorials.storms import DivergenceCurl

divergence, curl = DivergenceCurl(level=6)(u, v)       # [maps, 49152] each, in s-1
```

This is `HEALPixSHT.uv_to_curl_div` of healpix-analyse, written for thousands of maps at once. The tests
compare the two, and check the signs on flows whose answer is known. The curl is then multiplied by the sign
of the latitude, because cyclones turn the other way in the southern hemisphere: positive now means
*cyclonic* everywhere.

### The labels are observations

The positions of the storms come from **IBTrACS**, the archive of the tropical cyclones maintained by
NOAA. They were made by forecasters from satellites, aircraft and stations, not from the maps the
network sees. We keep the points with a wind of 34 knots at least (a *tropical storm*). The weaker
points, and the storms turned into mid-latitude lows, count neither for nor against: they are left out
of the training and of the scores.

| | Years | Maps | Positions of storms |
|---|---|---|---|
| Training | 1998–2009 | one every 12 hours, 8766 | 9 100 |
| Choice of the settings | 2012–2013 | one every 6 hours, 2924 | 3 116 |
| Test | 2017–2020 | one every 6 hours, 5844 | 6 918 |

## The network

```
2 maps ─► convolution ─► block ─► Down ─► 2 blocks ─► Down ─► 4 blocks ─► 3 numbers per coarse cell
level 6                  6        6→5     5           5→4     4
channels                 24       48      48          96      96
```

* **A residual block** adds a correction to its input, `x + f(x)`. The gradient has a direct way back,
  so deep networks train.
* **`Down`** divides the number of cells by four. The network ends on cells of 410 km: each has seen
  a region of thousands of kilometres around it.
* **The answer stays a map.** Averaging over the sphere, as in a classifier, would lose the places. Each
  coarse cell gives its own probability of holding a storm, and the distance from its centre to the
  storm, towards the east and the north.

The position of each cell is given as three more channels: there is no tropical storm in Siberia.

### The loss

```python
found = binary_cross_entropy(is_there_a_storm)        # all the cells
place = |offset - true offset|                        # only the cells that hold a storm
```

About one cell in 3000 holds a storm. The network starts by answering "no" everywhere (the bias of
the last layer is −6), otherwise the first steps are spent learning that storms are rare.

### From maps to tracks

1. Keep the cells above a probability, and move each detection to its place in the cell.
2. When two detections are less than 500 km apart, keep the most likely.
3. Go through the maps in order. Each track foresees its next place by going on at the same speed, and
   takes the nearest detection. It survives one map without any.
4. Drop the short tracks: a storm lasts for days, a false alarm does not.

The thresholds of these steps are chosen on 2012–2013.

## The result

On the four test years, 2017–2020, with 6918 positions of 390 storms. A storm is *found* when a detection
is within 300 km of its observed position.

| Each map alone | Storms found | False alarms | F1 score | Position error |
|---|---|---|---|---|
| Maxima of the curl | 70 % | 17 % | 0.76 | **34 km** |
| **ResNet** (816 000 parameters) | **87 %** | **9 %** | **0.89** | 39 km |

| After linking into tracks | Storms found | False alarms | F1 score | Life of a storm followed by one track |
|---|---|---|---|---|
| Maxima of the curl | 71 % | 7 % | 0.80 | 56 % |
| **ResNet** | **86 %** | **5 %** | **0.90** | **72 %** |

*False alarms* is the share of the detections with no storm nearby. The *F1 score* combines both columns: 1 is
perfect. The *position error* is the median, on cells 100 km wide.

*The maxima of the curl* is the classic way to look for a vortex: every local maximum above a
threshold, at low latitudes only, placed at the centre of mass of the peak. It gets the same linking. Its
threshold, its limit in latitude and its linking are chosen on the validation years, like those of the network.

Found by the tracks, by strength of the storm:

| | Tropical storm (34–63 kt) | Hurricane 1–2 (64–95 kt) | Major hurricane (96 kt and more) |
|---|---|---|---|
| Maxima of the curl | 61 % | 82 % | 96 % |
| **ResNet** | **78 %** | **98 %** | **99 %** |

**The network wins where the curl alone is not enough.** A major hurricane is the strongest vortex of the map, and
any threshold finds it. A weak storm turns no more than a mountain wind or a front. The network has to
use the shape around it, the inflow and the place. For the hurricanes of category 1 and 2, it misses one position out of
fifty; the threshold misses almost one out of five.

**The simple method is a little more precise.** Once a vortex is found, its centre of mass is a good
centre: 34 km against 39. The network reads the place from a cell of 410 km, so 39 km is a tenth of its cell.

**A quarter of the life of the storms is still not followed.** Almost all the missed positions are those of
weak storms, below 64 knots. ERA5 smooths the small ones, and some probably hardly exist in its wind at this scale. A track can also
be cut in two: this happens to the network about once every 20 storms.

The labels are not perfect either. The agencies disagree on weak storms, and some of the false alarms may be real vortices
that never got a name.

The training takes 50 minutes on a small GPU (Tesla T4), the choice of the settings and the scores 9.

## Try

* Another field: the pressure at sea level as a third channel, or the wind at 850 hPa.
* A finer grid: cells of 100 km blur the eye of a hurricane. ERA5 exists at 28 km.
* Mid-latitude storms: IBTrACS does not hold them. Labels made from the minima of the pressure would
  teach the network to copy a rule, not to see what was observed.
* One answer for the whole map, a class or an index: replace the last layer by a mean over the cells
  and a linear layer. The cells have equal areas, so the mean needs no weights.
* A deeper network: the
  [ResNet recipe](https://github.com/GRID4EARTH/healpix-analyse/blob/main/docs/ai/recipes/resnet.md)
  of healpix-analyse.

Next: [one answer per cell](unet.md).

*IBTrACS: Knapp et al. (2010), Bulletin of the American Meteorological Society 91, 363–376; Gahtan et al.
(2024), International Best Track Archive for Climate Stewardship, version 4r01, NOAA National Centers for
Environmental Information, [doi:10.25921/82ty-9e16](https://doi.org/10.25921/82ty-9e16).*
