# Forecast the weather in a latent space: LSTM and diffusion

Six maps in, the next twelve out. The forecast is not made on the maps but on a small summary of them,
the **latent**. Two forecasters work on the same latents: an LSTM, which gives one forecast, and a
diffusion model, which gives as many as you want.

```bash
python -m healpix_ai.tutorials.latent
```

Code: [`healpix_ai/tutorials/latent.py`](../../healpix_ai/tutorials/latent.py).

:::{admonition} At a glance
:class: tip

- **In**: six maps, `[batch, 6, 3072]`
- **Out**: the next twelve maps; for the diffusion, as many times as you want
- **Compared with**: persistence, and the best possible forecast, known exactly
- **You learn**: autoencoders, ConvLSTM, diffusion, how to score an ensemble
:::

## The problem: a weather with a known limit

The toy planet has waves carried around by a wind. They slowly fade, and random noise creates new ones
([`toy.py`](../../healpix_ai/tutorials/toy.py), `ToyWeather`; it is the linear barotropic vorticity
equation with a random forcing).

Two features make it a real forecasting problem:

* **The wind is hidden.** It changes from one sequence to the next and is never given. One map does
  not tell it; several maps do. A network without memory cannot do well.
* **The future is partly random.** No forecast can guess the noise to come. For this planet the best
  possible forecast can be computed exactly, so we know where the limit is.

```python
from healpix_ai.tutorials.toy import ToyWeather

planet = ToyWeather(level=4)
waves, wind = planet.simulate(32, steps=18)      # 32 sequences of 18 steps
maps = planet.to_map(waves)                      # [32, 18, 3072]
```

## Step 1: the latent space

```
map, level 4 ─► encoder ─► latent, level 2 ─► decoder ─► map, level 4
1 × 3072 values            8 × 192 values                1 × 3072 values
```

The autoencoder learns to copy its input through a narrow passage. The latent is still a map on
HEALPix cells, with a north and neighbours, so the same convolutions apply to it.

Why bother? One convolution on the latent covers four times more distance and sixteen times fewer
cells. Here the latent has half as many values as the map. On real data, with several
variables and finer levels, the gain is larger, and the latent also mixes the variables.

Two details matter:

* The group normalisation removes the amplitude of a map. The autoencoder keeps a path without
  it: the residual blocks add their correction to a signal that is never normalised.
* The latents are then scaled to zero mean and unit variance. The diffusion adds noise of a known
  strength, so it needs data of a known size.

After this step the autoencoder is frozen, and the two forecasters never see a map again.

On new maps, whose standard deviation is 1, the copy is wrong by 0.07. This is small beside the
forecast errors below.

## Step 2: an LSTM, one forecast

An LSTM carries a memory from step to step. Gates decide what to forget, what to add and what to show.
In a **ConvLSTM** the matrix products become convolutions, so the memory is a map too:

```python
i, f, o, new = self.gates(torch.cat([x, h], 1)).chunk(4, 1)      # one HEALPix convolution
m = torch.sigmoid(f + 1) * m + torch.sigmoid(i) * torch.tanh(new)
h = torch.sigmoid(o) * torch.tanh(m)
```

It reads the six known latents, then feeds its own forecasts back, twelve times. It is trained on
these twelve steps at once with a squared error, so it learns to live with its own mistakes.

With a squared error, the best answer to an uncertain future is the *mean* of the possible futures.
The mean is smooth: waves that may be here or there cancel out. The LSTM is meant to be right on
average, not to look like weather.

## Step 3: a diffusion model, many forecasts

A diffusion model learns to remove noise. To make a forecast, it starts from pure noise and cleans it
step by step, looking at the last six latents. Another starting noise gives another forecast, just as
plausible: this is an **ensemble**.

```python
members = diffusion(history, steps=12, members=16)      # [batch, 16, 12, 8, 192]
```

It forecasts the change over one step, and each member feeds its own result back. The noise schedule,
the loss and the sampler are those of the SST experiment
([`healpix_ai/models/diffusion.py`](../../healpix_ai/models/diffusion.py), EDM).

## The result

On 64 new sequences, maps of standard deviation 1. RMS error:

| Lead (steps) | 1 | 4 | 8 | 12 |
|---|---|---|---|---|
| Persistence: tomorrow is like today | 0.44 | 0.94 | 1.17 | 1.31 |
| Best possible from one map only | 0.34 | 0.71 | 0.86 | 0.94 |
| **LSTM** | **0.28** | **0.52** | **0.66** | **0.78** |
| Mean of 16 diffusion members | 0.32 | 0.67 | 0.87 | 0.98 |
| Best possible from the six maps | 0.27 | 0.50 | 0.63 | 0.74 |

CRPS, which judges the whole ensemble (lower is better):

| Lead (steps) | 1 | 4 | 8 | 12 |
|---|---|---|---|---|
| LSTM | 0.23 | 0.41 | 0.53 | 0.62 |
| **Diffusion, 16 members** | **0.17** | **0.37** | **0.47** | **0.54** |
| Best possible | 0.14 | 0.27 | 0.36 | 0.42 |

The whole tutorial takes 25 minutes on a small GPU (Tesla T4) with the plain PyTorch layers: 3 for the
autoencoder, 14 for the LSTM, 5 for the diffusion, the rest for the forecasts.

![RMS error, CRPS and variability of the forecasts, per lead](../figures/latent_scores.png)

**The LSTM is close to perfect.** Its error is 4 to 7 % above the best possible forecast at every lead. It is
well below the best forecast from one map, so it has found the hidden wind in the history. The price
is contrast: at lead 12 its maps have lost a fifth of their amplitude.

**The diffusion is honest, but not sharp.** Each member looks like real weather, with the right
contrast at every lead. The spread of the members matches the error of their mean to about 3 %, so the
ensemble knows how far it can be trusted, and its CRPS beats that of the LSTM. But the mean of the
members is clearly worse than the LSTM, and no better than the best forecast from one map after lead 6.

One difference between the two may explain this: the LSTM is trained on twelve steps at once, the
diffusion on one step at a time, and small errors in the wind add up from step to step. Good
calibration is not enough: look at the error too.

![Truth and forecasts at leads 1, 4 and 12](../figures/latent_maps.png)

*The first test sequence.*

### How to read the scores

* **RMS error** rewards the mean of the possible futures. One member of an ensemble is always worse
  than the mean of the members: this is expected, not a fault.
* **CRPS** compares a whole ensemble with what happened. For a single forecast it is the mean absolute
error, so an LSTM and an ensemble can be compared.
* **Spread over error**: in an honest ensemble the distance between the members equals the error of
  their mean. A ratio below 1 means that the ensemble is too sure of itself.
* **Standard deviation of the maps**: a forecast that hedges loses its contrast.

## Which one to choose?

| | LSTM | Diffusion |
|---|---|---|
| You get | one smooth forecast | as many plausible forecasts as you want |
| Use it for | the best single guess | risks, extremes, uncertainty |
| Cost of a forecast | 1 network call per step | 19 calls per step and per member |

Start with the LSTM. It is simpler, and its error tells you how much of the future can be forecast.

## Try

* Hide the history: set `HISTORY = 1`. The forecaster can no longer know the wind.
* Real data: [the sea-surface temperature experiment](../sst_forecast.md) uses the same two stages on
  ERA5. There, the first diffusion model did worse than the deterministic network. Always compare
  the two.

Next: [describe places without labels](../embedding.md).
