# Forecast the next ten days in a latent space: LSTM and diffusion

Four days of weather in, the next ten out. The forecast is not made on the maps but on a small summary
of them, the **latent**. Two forecasters work on the same latents: an LSTM, which gives one forecast,
and a diffusion model, which gives as many as you want.

```bash
python -m healpix_ai.tutorials.latent
```

Code: [`healpix_ai/tutorials/latent.py`](../../healpix_ai/tutorials/latent.py).

:::{admonition} At a glance
:class: tip

- **In**: pressure and temperature of four days, `[batch, 4, 2, 3072]`
- **Out**: the next ten days; for the diffusion, as many times as you want
- **Compared with**: persistence, climatology, a linear regression
- **You learn**: autoencoders, ConvLSTM, diffusion, how to score an ensemble
:::

![Pressure maps: truth and forecasts at 1, 3 and 10 days](../figures/latent_maps.png)

*Pressure at sea level (red: high, blue: low), forecast from 1 to 4 January 2015. From top to bottom:
1, 3 and 10 days ahead. After ten days the linear regression and the LSTM show little more than the
usual weather of the season. The two diffusion members still look like weather, but not like the same one.*

## The problem

The data are daily means of ERA5 on 3072 cells: the pressure at sea level and the air temperature at
2 m ([how they are prepared](index.md)). The usual value of the season is subtracted, then each
variable is divided by its standard deviation. The networks learn on 1979–2009; the scores are those of
2015–2022.

This is a small problem, not a weather service. A real forecast model uses the state of the whole
atmosphere, at many heights and far finer. Two variables at the surface, on cells of 410 km, do not
hold enough information to compete with it.

## Step 1: the latent space

```
maps, level 4 ─► encoder ─► latent, level 2 ─► decoder ─► maps, level 4
2 × 3072 values             16 × 192 values               2 × 3072 values
```

The autoencoder learns to copy its input through a narrow passage. The latent is still a map on
HEALPix cells, with a north and neighbours, so the same convolutions apply to it.

Why bother? One convolution on the latent covers four times more distance on sixteen times fewer
cells. The latent also mixes the variables: pressure and temperature become one state.

Two details matter:

* The group normalisation removes the amplitude of a map. The autoencoder keeps a path without
  it: the residual blocks add their correction to a signal that is never normalised.
* The latents are then scaled to zero mean and unit variance. The diffusion adds noise of a known
  strength, so it needs data of a known size.

After this step the autoencoder is frozen, and the two forecasters never see a map again.

The copy is not perfect: it is wrong by 0.13 standard deviation, about 0.9 hPa. No forecast made in
this latent space can do better than that.

## Step 2: an LSTM, one forecast

An LSTM carries a memory from step to step. Gates decide what to forget, what to add and what to show.
In a **ConvLSTM** the matrix products become convolutions, so the memory is a map too:

```python
i, f, o, new = self.gates(torch.cat([x, h], 1)).chunk(4, 1)      # one HEALPix convolution
m = torch.sigmoid(f + 1) * m + torch.sigmoid(i) * torch.tanh(new)
h = torch.sigmoid(o) * torch.tanh(m)
```

It reads the four known latents, then feeds its own forecasts back, ten times. Five more channels tell
it where each cell is and what day of the year it is. It is trained on the ten days at once with a
squared error, so it learns to live with its own mistakes.

With a squared error, the best answer to an uncertain future is the *mean* of the possible futures.
The mean is smooth: a low that may be here or there cancels out. The LSTM is meant to be right on
average, not to look like weather.

## Step 3: a diffusion model, many forecasts

A diffusion model learns to remove noise. To make a forecast, it starts from pure noise and cleans it
step by step, looking at the last four latents. Another starting noise gives another forecast, just as
plausible: this is an **ensemble**.

```python
members = diffusion(history, season, steps=10, members=16)      # [batch, 16, 10, 16, 192]
```

It forecasts the change over one day, and each member feeds its own result back. The noise schedule,
the loss and the sampler are those of the SST experiment
([`healpix_ai/models/diffusion.py`](../../healpix_ai/models/diffusion.py), EDM).

## The result

64 forecasts, started from days spread over 2015–2022. RMS error of the pressure, in hPa:

| Days ahead | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Persistence: tomorrow is like today | 4.57 | 6.73 | 7.57 | 8.37 | 8.83 |
| Climatology: the usual weather of the season | 6.49 | 6.44 | 6.39 | 6.44 | 6.44 |
| Linear regression from the last two days | **2.74** | **4.50** | 5.32 | 6.03 | 6.35 |
| LSTM | 3.05 | 4.61 | **5.27** | **5.90** | **6.32** |
| Mean of 16 diffusion members | 2.85 | 4.66 | 5.51 | 6.27 | 6.61 |

The same for the temperature, in °C:

| Days ahead | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Persistence | 1.31 | 1.97 | 2.26 | 2.50 | 2.69 |
| Climatology | 2.18 | 2.17 | 2.16 | 2.15 | 2.16 |
| Linear regression | **0.90** | **1.35** | **1.62** | 1.87 | 2.02 |
| LSTM | 1.02 | 1.44 | 1.65 | **1.86** | **2.02** |
| Mean of 16 diffusion members | 0.92 | 1.40 | 1.68 | 1.93 | 2.09 |

CRPS of the pressure, in hPa, which judges the whole ensemble (lower is better):

| Days ahead | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| LSTM | 1.94 | 2.95 | 3.40 | 3.79 | 4.06 |
| Climatology: 16 days drawn from the past | 2.96 | 2.93 | 2.89 | 2.93 | 2.90 |
| **Diffusion, 16 members** | **1.23** | **2.02** | **2.40** | **2.73** | **2.90** |

The whole tutorial takes 45 minutes on a small GPU (Tesla T4) with the plain PyTorch layers: 13 for
the autoencoder, 10 for the LSTM, 14 for the diffusion, the rest for the forecasts and the references.

![RMS error, CRPS and contrast of the forecasts, for each day ahead](../figures/latent_scores.png)

**For the single best guess, the linear regression is as good as the networks.** It wins for the first
two days, when the copy error of the autoencoder counts most. The LSTM then takes a small lead, 3 %
at most for the pressure, too little to conclude from 64 forecasts. With two variables at the surface, most
of what can be forecast is linear. Always try the linear method first: without it, the LSTM would look
like a success, with an error 30 % below that of persistence at five days.

**For the uncertainty, the diffusion brings something the others do not have.** Each member keeps the
contrast of real weather, to within 10 %, while the pressure maps of the LSTM lose three quarters of
theirs in ten days. The spread of the members matches the error of their mean to within 8 %, so the
ensemble knows how far it can be trusted. Its CRPS is far better than that of climatology in the first
days. For the pressure the two meet after a week or so; for the temperature the diffusion is still 10 %
better at ten days.

**Nobody beats climatology by much for long.** At ten days the best error is 2 % below that of the usual
weather for the pressure, and 7 % for the temperature, which changes more slowly.

:::{admonition} How close is this to the best possible forecast?
:class: note

ERA5 cannot tell: nobody knows the best forecast that these two variables allow. A toy planet can.
Its waves are carried by a hidden wind and renewed by random noise, so the best possible forecast can be
computed exactly ([`toy.py`](../../healpix_ai/tutorials/toy.py)). The same networks, trained on it:

| RMS error, steps ahead | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| Persistence | 0.44 | 0.83 | 1.01 | 1.22 |
| Best possible from the last map only | 0.33 | 0.61 | 0.74 | 0.87 |
| LSTM | 0.27 | 0.44 | 0.55 | 0.70 |
| Mean of 16 diffusion members | 0.27 | 0.48 | 0.63 | 0.86 |
| Best possible from the four maps | 0.26 | 0.43 | 0.54 | 0.68 |

The LSTM is about 5 % or less above the best possible error, and well below the best forecast from one map: it has found the
hidden wind in the history. So the method can come close to the limit
when the data hold the answer. The mean of the diffusion
drifts away from the best forecast as the steps add up: it is trained on one step at a time, the LSTM
on ten.

Run it with `python -m healpix_ai.tutorials.latent --toy`.
:::

### How to read the scores

* **RMS error** rewards the mean of the possible futures. One member of an ensemble is always worse
  than the mean of the members: this is expected, not a fault.
* **CRPS** compares a whole ensemble with what happened. For a single forecast it is the mean absolute
  error, so an LSTM and an ensemble can be compared.
* **Spread over error**: in an honest ensemble the distance between the members equals the error of
  their mean. A ratio below 1 means that the ensemble is too sure of itself.
* **Contrast of the maps** (their standard deviation): a forecast that hedges loses it.

## Which one to choose?

| | LSTM | Diffusion |
|---|---|---|
| You get | one smooth forecast | as many plausible forecasts as you want |
| Use it for | the best single guess | risks, extremes, uncertainty |
| Cost of a forecast | 1 network call per day | 19 calls per day and per member |

Start with the linear regression, then the LSTM. Their errors tell how much of the future can be
forecast. Take the diffusion when you need to know what else could happen.

## Try

* More variables: add `u10`, or the pressure at another height, in the class `Era5`. This is the most
  promising way to beat the linear regression.
* A wider latent (`c` in `AutoEncoder`), to copy the maps better and win back the first two days.
* Slower fields: [the sea-surface temperature experiment](../sst_forecast.md) uses the same two stages
  to forecast the ocean months ahead.

Next: [describe places without labels](../embedding.md).
