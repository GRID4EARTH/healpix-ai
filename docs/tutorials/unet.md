# U-Net: see the ocean under the clouds

One map in, one map out, on the same cells. This is the network for a filled gap, a mask, a corrected
field or a change of variable. Here: what is the temperature of the ocean where clouds hide it?

```bash
python -m healpix_ai.tutorials.unet               # some clouds are missed
python -m healpix_ai.tutorials.unet --perfect     # every cloud is detected
```

Code: [`healpix_ai/tutorials/unet.py`](../../healpix_ai/tutorials/unet.py).

:::{admonition} At a glance
:class: tip

- **In**: three sea-surface temperature maps with holes (now, 4 and 8 days before), a first estimate, and the land
  mask, `[batch, 5, 12288]`
- **Out**: what to add to the first estimate, `[batch, 1, 12288]`
- **Compared with**: filling from the neighbours, and optimal interpolation
- **You learn**: skip connections, missing data, correcting a classic method, how to score a filled gap
:::

![A map with holes and three ways to fill it](../figures/unet.png)

*1 December 2015, during a strong El Niño: anomalies of the sea-surface temperature, with some missed clouds (the
small blue dots of the second map). The interpolation and the U-Net both rebuild the warm tongue of the equatorial
Pacific where it is hidden. What is left is small and scattered (last map).*

## The problem

An infrared satellite sees the temperature of the sea only where the sky is clear. Here the maps are
complete, from ERA5, and we hide part of them: random cloud fields, and one band without any orbit.
About half of the ocean is hidden. So the truth is known under the clouds, and the filled cells can be
scored.

The ocean changes slowly, so older maps help. The network gets the map to fill and the two before, 4 and 8 days
earlier, each with its own clouds.

**Some clouds are missed.** The cloud detection of a real satellite is not perfect. A cloud that nobody saw
makes the sea look too cold, most often at the edge of a detected cloud. We imitate this: one cell in five along
the clouds reads too cold, by 1.5 °C on average. This error is an assumption of ours, not a measurement. With the option
`--perfect` there is none, and the result is quite different.

The maps are anomalies: the usual temperature of the season is subtracted
([how the data are prepared](index.md)). There is one map every four days, on cells of 200 km: 2828 for the
training (1979–2009) and 637 for the test (2015–2021).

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

### Start from the classic method

The network does not fill the map from nothing. It receives the result of the optimal interpolation, the classic
method, and gives a **correction**:

```python
guess = interpolation(maps)                        # the best linear estimate
filled = guess + net(maps, guess, land)
```

The last layer starts from zero, so the first output is the interpolation itself, and the training can only improve it. This is
a good habit whenever a decent method exists: the network spends its effort on what the method misses.

### The holes

The hidden cells are NaN, and so is the land. Two lines handle them:

```python
self.stem = ConvNormAct(level, 2 * c_in + 3, widths[0], missing="local_mean")

seen = torch.isfinite(x)                           # one channel per input: where the data are real
```

The first convolution replaces a missing neighbour by the mean of the valid ones. Three more channels give the
position of each cell.

### The loss

A squared error on the hidden cells of the ocean.

## The result

RMS error on the hidden cells, in °C, on the 637 test maps:

| Some clouds are missed | All hidden cells | Edge of the holes | Heart of the holes |
|---|---|---|---|
| Climatology: the usual temperature | 0.82 | 0.81 | 0.83 |
| Last seen value, or the neighbours | 0.43 | 0.39 | 0.46 |
| Optimal interpolation | 0.404 | 0.339 | 0.445 |
| **U-Net** (1.2 million parameters) | **0.391** | **0.330** | **0.429** |

| Every cloud is detected (`--perfect`) | All hidden cells | Edge of the holes | Heart of the holes |
|---|---|---|---|
| Last seen value, or the neighbours | 0.41 | 0.37 | 0.44 |
| Optimal interpolation | 0.377 | 0.300 | 0.423 |
| **U-Net** | **0.369** | **0.299** | **0.412** |

The *edge* is within two cells of the data; the *heart* is the rest.

* *Last seen value, or the neighbours*: a hidden cell takes the value it had in the last map where it was seen, a little
  reduced. If it was never seen, it takes the mean of the cells around it.
* *Optimal interpolation* is the classic method of oceanography. Each cell is the best linear combination of the
  values seen among its 61 nearest cells, in the three maps. The weights come from the covariances measured on the training years.

Both start with the usual quality control: a cell much colder than its neighbours is left out. All their settings are chosen on
2010–2014.

**The U-Net is the best, but by little**: 3 % when some clouds are missed, 2 % when none is. The gain is small and
steady: it beats the interpolation on 96 % and 91 % of the test maps.

**Why so little?** The temperature of the ocean changes slowly and smoothly at this scale. For such a field a linear method
with the right covariances is probably close to the best possible, and these covariances are easy to
measure when the past is complete. Even on its own training maps the network does only a few percent better. The more the data depart
from this ideal, the more there is to learn. The missed clouds are one step in that direction.

**A weak opponent would have told another story.** Our first interpolation described the past by a few hundred global patterns
(EOFs). On the validation years its error was 0.50 °C, and a U-Net 24 % better looked like a success. The gain came from the opponent.

**The past maps matter more than the method.** In the first version of this page, with a single map to work from, the best error was 0.55 °C.
The two older maps bring it down by a third.

The heart of a hole stays uncertain: score it apart from the edge, and score the filled cells apart from the others. One number for the whole
map would hide this.

The clouds of this example are drawn at random. Real clouds depend on the weather and often on the
temperature below them, so train on real cloud masks before using this on satellite data.

On a small GPU (Tesla T4) the command takes about 45 minutes: 16 to interpolate the training maps, 22 for the network, 6 for
the settings and the scores.

## Try

* More maps of the past: change `MAPS`. The interpolation gets them too, and becomes slower.
* An uncertainty: predict a mean and a variance, with a Gaussian likelihood as the loss.
* If your target has missing cells too, leave them out of the loss: `loss[torch.isfinite(target)].mean()`.
* A larger U-Net: the
  [U-Net recipe](https://github.com/GRID4EARTH/healpix-analyse/blob/main/docs/ai/recipes/unet.md) of
  healpix-analyse, or [hpx-unet](../../rust/hpx-unet/README.md) when training time matters.

Next: [forecast the maps that follow](latent_forecast.md).
