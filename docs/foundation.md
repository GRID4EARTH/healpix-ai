# A foundation model for ERA5

A network that has learned to fill in hidden parts of weather maps knows something about the weather. Is this
knowledge useful for another task, with few examples? This page trains such a model on ERA5, without labels,
and measures it on two tasks: the rain, and the tropical storms.

It is a small demonstration: the large foundation models use the same method with far more data. This one is a *masked model*, it has
7.9 million parameters, cells of 100 and 410 km, and one training of two hours. It does not forecast.

:::{admonition} At a glance
:class: tip

- **In**: wind, pressure, temperature and water vapour at the surface, five variables on five pressure levels, at two times 6 hours
  apart, in a window of 3700 km; the id of the cell and the date
- **Out**: the values that were hidden; or, with a small head, the answer to another question
- **Compared with**: optimal interpolation and regression; then a ResNet, a small network cell by cell, the maxima of the curl
- **You learn**: tokens that are HEALPix cells, training by hiding, choosing the references before the training
:::

![Scores of four methods against the number of labelled maps, for the rain, the heavy rain and the tropical storms](figures/foundation_few_labels.png)

*What the pretraining brings, on 2016 and 2021, two years that no method has seen. Lines: mean of the draws of the labelled maps.
Pale dots: each draw. The largest number of maps has one draw only.*

## The data

ERA5 every 6 hours, from the public copies of WeatherBench 2, put on HEALPix cells in NESTED order.

| | Years | Maps |
|---|---|---|
| Training | 1998–2009, one two-day file in two | 8760 |
| Choices | 2012–2013, one file in two | 1456 |
| Test | 2016 | 1456 |
| Test | 2021 | 1456 |
| Test | 1 to 7 September 2024, from another production | 28 |

The last line is a **trial**: one week of hourly ERA5 converted directly from its native grid to HEALPix, with its own
processing. It is not an official product. It checks that the model accepts maps made in another way.

The usual value of the season and of the hour is removed in each cell, and the rest is divided by its usual size at that latitude. Both
come from the training years.

## The model

```
window of 64 cells of 410 km, 2 times, 9 fields ─► 1152 tokens
                                                      │  12, 25 or 50 % are read
cell id, date ─► 2 tokens ─► encoder, 8 layers ◄──────┘
                                  │
      questions (field, time, place) ─► decoder, 3 layers ─► the hidden values
```

* **A token is a cell.** The 4 × 4 cells of level 6 inside a cell of level 4 are 16 numbers that follow each other in NESTED order.
  The upper air gives one token per pressure level. The tokens tile the sphere without overlap, so a hidden value cannot be
  read next door.
* **Four ways to hide**: tokens at random, a disc of 400 to 1400 km, one to four fields everywhere, or one of the two times.
* **The place and the date** are two more tokens: the NESTED id read digit by digit, and the years since 1970 with the
  day of the year. Each is replaced by "unknown" 15 % of the time, so the model also works without them.

The loss is the squared error of the hidden values. The [Sentinel-2 embedder](embedding.md) learns otherwise: two altered views of a place must
get the same description. For the weather, the values themselves are the information, and altering them would teach the network to ignore them.

The training takes 60 000 steps of 128 windows: 2 h 10 on one A100 GPU.

## First test: the hidden values

Eight questions, fixed before the training. The score is the squared error in units of the usual anomalies: 1 is the usual value of the
season, 0 is perfect.

The opponent is **the best linear method**. The covariance of all the numbers of a window is computed for each latitude on the training years;
it gives the optimal interpolation of a hole, and the regression of a missing field from all the others. Its one setting is chosen on
2012–2013.

| What is hidden | Linear, 2016 | **Model**, 2016 | Linear, 2021 | **Model**, 2021 | Linear, week of 2024 | **Model**, week of 2024 |
|---|---:|---:|---:|---:|---:|---:|
| A hole of 1600 km, all fields, both times | 0.118 | **0.069** | 0.115 | **0.069** | 0.137 | **0.078** |
| The map 6 hours later | 0.098 | **0.056** | 0.096 | **0.056** | 0.110 | **0.064** |
| The wind, everywhere | 0.137 | **0.094** | 0.134 | **0.092** | 0.153 | **0.095** |
| The pressure | 0.013 | 0.013 | 0.013 | 0.013 | 0.020 | **0.016** |
| The temperature | 0.271 | **0.184** | 0.276 | **0.191** | 0.374 | **0.239** |
| The water vapour | 0.143 | **0.094** | 0.139 | **0.091** | 0.194 | **0.126** |
| All the upper air, from the surface | **0.392** | 0.413 | **0.373** | 0.387 | 0.488 | **0.447** |
| Three tokens in four, at random | 0.057 | **0.041** | 0.056 | **0.041** | 0.067 | **0.047** |

**The model wins on six questions out of eight.** The error of the hole falls by 40 %, that of the next map by 42 %.

**Two questions are not won.** The pressure follows from the height of the pressure levels, a linear rule: both methods find it. And **the surface alone does not tell the
upper air better to the network than to the regression**; the linear method is even slightly better on the two test years.

![Wind and water vapour around typhoon Yagi: ERA5, the masked model and the linear method](figures/foundation_scene.png)

*Typhoon Yagi on 5 September 2024, 12 UTC, in the week of 2024. Top: the wind at 10 m, when it is hidden everywhere at both times and has to be found from the
other fields. Bottom: the water vapour, when all the fields are hidden in the orange cell at both times. Within 500 km of the eye, the
error of the wind is 3.7 m/s for the model and 4.3 for the linear method. But the model makes the typhoon too weak: 18 m/s at most, where ERA5 has 24 and the linear method 26.
For the water vapour in the hole, the two methods are equal: 2.8 kg/m².*

### Does it use the place and the date?

A little. The same questions, when the model is not told the cell, or the date:

| Mean of 2016 and 2021 | All known | Cell unknown | Date unknown | Both unknown |
|---|---:|---:|---:|---:|
| A hole of 1600 km | 0.069 | 0.070 | 0.069 | 0.070 |
| The map 6 hours later | 0.056 | 0.057 | 0.063 | 0.064 |
| The wind | 0.093 | 0.095 | 0.096 | 0.097 |
| The temperature | 0.188 | 0.191 | 0.218 | 0.220 |
| All the upper air, from the surface | 0.400 | 0.406 | 0.409 | 0.414 |

**Without the cell, the error grows by 1 to 3 %. Without the date, it grows by 16 % for the temperature and 13 % for the next map**, and by less than 4 % for the others. This does not mean that
the place is useless. The usual value of each cell, season and hour is already removed from the maps, with the place and the date.
The two tokens only add what is left.

## Second test: is it useful?

A method receives a few labelled maps and nothing else. All the methods read the same fields at the same two times. A quarter of the labelled maps
serves to choose when to stop. The test years are used once.

### The rain

How much rain fell in each cell of 100 km during the 6 hours? The masked model has never read the rain. The error is that of log(1 + mm), relative to
the usual rain: 1 is the usual rain of the season, 0 is perfect. Mean of 2016 and 2021:

| Labelled maps | 4 | 20 | 100 | 1750 |
|---|---:|---:|---:|---:|
| Regression, cell by cell | 0.478 | 0.468 | 0.465 | 0.464 |
| Small network, cell by cell | 0.394 | 0.321 | 0.287 | 0.282 |
| ResNet | 0.440 | 0.321 | 0.272 | 0.262 |
| Same network, not pretrained | 0.677 | 0.502 | 0.404 | 0.386 |
| Pretrained, only the head is trained | **0.369** | 0.299 | 0.272 | 0.269 |
| **Pretrained**, everything is trained | 0.376 | **0.294** | **0.227** | **0.207** |

Rain of 10 mm or more, hits / (hits + misses + false alarms):

| Labelled maps | 4 | 20 | 100 | 1750 |
|---|---:|---:|---:|---:|
| Small network, cell by cell | **0.294** | 0.320 | 0.350 | 0.354 |
| ResNet | 0.260 | **0.324** | 0.353 | 0.365 |
| **Pretrained**, everything is trained | 0.258 | 0.323 | **0.377** | **0.397** |

*Cell by cell* means the relative humidity and the convergence of the wind and of the moisture, computed from the fields as a meteorologist would.

**With 100 maps, the pretrained model does better than the ResNet with 1750.** Its lead grows with the number of maps: 5 % less error than the best other method with 4
maps, 21 % with 1750. **For the heavy rain, it needs about a hundred maps to win.** With 4 maps the small network is better.

### The tropical storms

The question of the [ResNet tutorial](tutorials/resnet.md), on single maps. F1 score, mean of 2016 and 2021 (1651 and 1506 positions):

| Labelled maps | 20 | 100 | 2000 |
|---|---:|---:|---:|
| Maxima of the curl | 0.705 | 0.737 | 0.749 |
| ResNet | 0.380 | 0.618 | 0.812 |
| Same network, not pretrained | 0.468 | 0.615 | 0.809 |
| **Pretrained**, only the head is trained | 0.729 | **0.843** | **0.876** |
| Pretrained, everything is trained | **0.743** | 0.795 | 0.861 |

**From 100 maps on, the pretraining helps.** With 20 maps, about 20 storms, the draws differ as much as the methods: the maxima of the curl, which have two thresholds to choose, do almost
as well. They also place the storm better, 33 km against 45 with 2000 maps.

The ResNet has here a short training, 1500 steps. In [its tutorial](tutorials/resnet.md) it receives 8766 maps and a longer training, and reaches 0.89 on other
years. These two numbers cannot be compared, but with many labels a network made for the task remains the simple choice.

## Is one week enough to learn?

No. A smaller model, 1.1 million parameters, learns from 1 to 4 September 2024 only: 16 maps. Its weights are chosen on the 5th, the 6th is skipped, and the 7th is the test: three maps, the same for all the methods.
It takes 3 minutes. The usual values still come from the twelve training years, since a week cannot give them.

| 7 September 2024 | Linear, 4 days | Small model, 4 days | Linear, 12 years | **Model**, 12 years |
|---|---:|---:|---:|---:|
| A hole of 1600 km | 0.444 | 0.272 | 0.136 | **0.078** |
| The map 6 hours later | 0.251 | 0.176 | 0.108 | **0.064** |
| The wind | 0.529 | 0.315 | 0.163 | **0.096** |
| The pressure | 0.199 | 0.070 | 0.020 | **0.015** |
| The temperature | 0.671 | 0.469 | 0.367 | **0.237** |
| The water vapour | 0.759 | 0.312 | 0.193 | **0.125** |
| All the upper air, from the surface | 0.652 | 0.852 | 0.531 | **0.462** |
| Three tokens in four, at random | 0.231 | 0.154 | 0.066 | **0.047** |

**With the same four days, the small network beats the linear method on seven questions out of eight. With twelve years, the linear method beats the small network on all of
them.** For the next map, the small network does no better than the map of 6 hours before: 0.176 against 0.180. Here the years count more than the network.

The test is one day, very close to the days of the training, and there is one training: these numbers give an order of size, not a ranking to the second decimal.

## The limits

* **One training.** Another random seed would change the scores a little; by how much is not known. The largest numbers of maps have one draw.
* **The rain of ERA5 is not observed.** A forecast model computes it from the same analyses. The test says what the methods get out of the maps, not how well they
  know the real rain.
* **The upper air is coarse.** Its training maps come from a copy at 5.6 degrees.
* **A window is not the planet.** The model reads 3700 km at a time and has no view of the rest.
* **Large models exist.** They have learned from decades of ERA5 at 28 km. This one is not compared with them.

## Run it

```bash
python -m healpix_ai.foundation.train --quick                       # a minute, on random maps: does it run?

python -m healpix_ai.foundation.data                                # 36 GB to transfer, 9 GB kept
python -m healpix_ai.foundation.data --fields rain                  # 2.8 GB more to transfer
python -m healpix_ai.foundation.hk27                                # the week of 2024, needs icechunk
python -m healpix_ai.foundation.train                               # 2 h on an A100

W=runs/foundation/masked_0.pt
python -m healpix_ai.foundation.evaluate references                 # the linear method, 10 minutes
python -m healpix_ai.foundation.evaluate model --weights $W
python -m healpix_ai.foundation.rain --weights $W                   # 4 hours
python -m healpix_ai.foundation.few_labels --weights $W             # 4 hours
for w in week blind scene; do python -m healpix_ai.foundation.week $w --weights $W; done
python -m healpix_ai.foundation.figures                             # the figures and the numbers of this page
```

The data go to `data/tutorials`, or to the directory given by `HEALPIX_AI_DATA`.

To use the model on your own question, keep its encoder and add a head:

```python
from healpix_ai.foundation.few_labels import StormHead
from healpix_ai.foundation.model import MaskedModel

body = MaskedModel.load("runs/foundation/masked_0.pt", device="cuda")
net = StormHead(body, frozen=True)          # three numbers for each of the 16 cells in the middle of a window
```

Start with the frozen model: it is the cheapest, and with few labels it is as good. Always keep a simple method next to it.

All the numbers are in [`docs/figures/foundation.json`](figures/foundation.json).

*Contains modified Copernicus Climate Change Service information. ERA5: Hersbach et al. (2020). WeatherBench 2: Rasp et al. (2024). Storms: IBTrACS, Knapp et al. (2010), Gahtan et
al. (2024). Masked autoencoders: He et al. (2022).*
