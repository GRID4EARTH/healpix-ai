# Forecast the next ten days in a latent space: LSTM and diffusion

Two weather maps in, the next ten days out. The forecast is not made on the maps but on a small summary
of them, the **latent**. Two forecasters work on the same latents: an LSTM, which gives one forecast,
and a diffusion model, which gives as many as you want.

```bash
python -m healpix_ai.tutorials.latent
```

Code: [`healpix_ai/tutorials/latent.py`](../../healpix_ai/tutorials/latent.py).

:::{admonition} At a glance
:class: tip

- **In**: ten fields of the atmosphere, now and 12 hours before, `[batch, 2, 10, 3072]`
- **Out**: the next ten days, every 12 hours; for the diffusion, as many times as you want
- **Compared with**: persistence, climatology, a linear regression on the same ten fields
- **You learn**: autoencoders, ConvLSTM, diffusion, how to score an ensemble
:::

![Pressure maps: truth and forecasts at 1, 3 and 10 days](../figures/latent_maps.png)

*Pressure at sea level in the first days of 2015: high in red, low in blue. At one day all the forecasts look like the truth. At ten days
the linear regression and the LSTM only keep the broad pattern of the season, while each member of the diffusion still looks like real weather.*

## The problem

The weather at the surface is decided above it. So the networks get the state of the whole lower atmosphere,
from ERA5, every 12 hours on cells of 410 km ([how the data are prepared](index.md)):

| | Fields |
|---|---|
| Surface | pressure at sea level, temperature at 2 m, wind at 10 m (east and north), water vapour of the column |
| Altitude | height of the 850, 700, 500, 300 and 200 hPa levels, from 1.5 to 12 km |
| Constant | land, height of the ground, position of the cell |
| Clock | day of the year, hour of the day |

Low and high pressures at 500 hPa (5.5 km) steer the weather below. The height of the levels also gives
the wind, and the temperature between them.

The usual value of the season and of the hour is subtracted, then each field is divided by its standard
deviation. The networks learn on 1979–2009; the scores are those of 2015–2022.

## Step 1: the latent space

```
maps, level 4 ─► encoder ─► latent, level 3 ─► decoder ─► maps, level 4
10 × 3072 values           32 × 768 values               10 × 3072 values
```

The autoencoder learns to copy its input through a narrower passage. The latent is still a map on
HEALPix cells, with a north and neighbours, so the same convolutions apply to it.

Why bother? The latent mixes the fields: ten maps become one state. One convolution on it covers twice
the distance on four times fewer cells.

Two details matter:

* The group normalisation removes the amplitude of a map. The autoencoder keeps a path without
  it: the residual blocks add their correction to a signal that is never normalised.
* The latents are then scaled to zero mean and unit variance. The diffusion adds noise of a known
  strength, so it needs data of a known size.

After this step the autoencoder is frozen, and the two forecasters never see a map again.

The copy is not perfect. Its error is 0.45 hPa for the pressure, 0.23 °C for the temperature and
0.47 dam for the height of 500 hPa: well below the error of a forecast at one day.

## Step 2: an LSTM, one forecast

An LSTM carries a memory from step to step. Gates decide what to forget, what to add and what to show.
In a **ConvLSTM** the matrix products become convolutions, so the memory is a map too:

```python
i, f, o, new = self.gates(torch.cat([x, h], 1)).chunk(4, 1)      # one HEALPix convolution
m = torch.sigmoid(f + 1) * m + torch.sigmoid(i) * torch.tanh(new)
h = torch.sigmoid(o) * torch.tanh(m)
```

The memory then goes through residual blocks at two levels, 3 and 2, which give the change over 12 hours.
The LSTM reads the two known states, then feeds its own forecasts back, twenty times.

**Train on several steps.** The training starts with one step ahead, then asks for four, then for eight.
With one step only, the network is excellent at 12 hours and its errors explode after a few days: it has never
seen its own mistakes.

With a squared error, the best answer to an uncertain future is the *mean* of the possible futures.
The mean is smooth: a low that may be here or there cancels out. The LSTM is meant to be right on
average, not to look like weather.

## Step 3: a diffusion model, many forecasts

A diffusion model learns to remove noise. It starts from pure noise and cleans it step by step, looking at
what is known. Another starting noise gives another result, just as plausible.

It does not redo the work of the LSTM. The LSTM gives its forecast for each of the twenty leads, and the diffusion draws
**what the LSTM misses** at that lead:

```python
f = lstm(history, clock, 20)                                             # the most likely states
state = f[lead] + scale[lead] * diffusion.sample(f[lead], history, lead)  # one of the possible states
```

It sees the forecast of the LSTM at this lead and at the one before, the last known state, the date and the lead. So it can learn that
the errors are larger in winter, along the tracks of the storms, or around a deep low.

Two details matter:

* **The size of the errors.** The network learns errors of size 1. Their real size, `scale`, is measured on the
  validation years, because the errors on the years the LSTM has learnt are too small.
* **One noise per member.** A member starts from the same noise at all the leads, so its maps follow each other
  smoothly.

We first tried the other classic way: draw the error of one step of 12 hours, add it, and start again from the result. The members
drift: on the validation years, the mean of the members was 15 % worse than the LSTM at five days, and the whole ensemble worse than the simple
one below. Drawing the error at each lead does not have this problem. Its price: a member is a series of
plausible maps rather than one true simulation.

The noise schedule, the loss and the sampler are those of the SST experiment
([`healpix_ai/models/diffusion.py`](../../healpix_ai/models/diffusion.py), EDM).

## The result

RMS error over 120 forecasts spread over 2015–2022, for the **pressure**, in hPa:

| Days ahead | 1 | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| Persistence | 5.32 | 7.34 | 8.03 | 8.74 | 9.05 | 9.29 |
| Climatology | 6.85 | 6.92 | 6.82 | 6.77 | 6.67 | 6.70 |
| Linear regression, ten fields | 3.05 | 4.81 | 5.68 | 6.34 | 6.45 | **6.60** |
| LSTM | **1.50** | **2.40** | **3.27** | **4.82** | **5.79** | 6.68 |
| Mean of 16 diffusion members | 1.56 | 2.50 | 3.41 | 4.96 | 5.86 | 6.62 |

The **temperature** at 2 m, in °C:

| Days ahead | 1 | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| Persistence | 1.52 | 2.11 | 2.39 | 2.65 | 2.74 | 2.83 |
| Climatology | 2.30 | 2.30 | 2.31 | 2.30 | 2.28 | 2.27 |
| Linear regression, ten fields | 1.11 | 1.52 | 1.80 | 2.00 | 2.10 | **2.15** |
| LSTM | **0.78** | **1.02** | **1.23** | **1.60** | **1.90** | 2.22 |
| Mean of 16 diffusion members | 0.80 | 1.06 | 1.28 | 1.65 | 1.91 | **2.15** |

The **height of 500 hPa**, in dam (tens of metres):

| Days ahead | 1 | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| Persistence | 5.50 | 7.85 | 8.92 | 9.85 | 10.25 | 10.63 |
| Climatology | 7.98 | 8.05 | 8.02 | 7.95 | 7.81 | 7.84 |
| Linear regression, ten fields | 3.06 | 5.03 | 6.28 | 7.17 | 7.41 | 7.65 |
| LSTM | **1.47** | **2.44** | **3.42** | **5.26** | **6.43** | 7.51 |
| Mean of 16 diffusion members | 1.54 | 2.54 | 3.55 | 5.42 | 6.52 | **7.49** |

CRPS of the pressure, in hPa, which judges the whole ensemble (lower is better):

| Days ahead | 1 | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| Climatology: 16 days drawn from the past | 3.07 | 3.11 | 3.07 | 3.03 | 2.99 | 3.01 |
| Linear regression, with past errors | 1.39 | 2.16 | 2.56 | 2.83 | 2.92 | 2.99 |
| LSTM, with past errors | 0.74 | 1.14 | 1.51 | 2.17 | 2.61 | 2.96 |
| Diffusion, 16 members | **0.73** | **1.13** | **1.50** | **2.15** | **2.54** | **2.87** |

![RMS error, CRPS and contrast of the forecasts, for each lead](../figures/latent_scores.png)

**The LSTM clearly beats the linear regression for a week.** Its pressure error is half as large for two days, 24 % smaller at five days and
10 % smaller at seven. Its forecast at three days is nearly as good as that of the regression at one day. Both see the same ten
fields: the difference comes from what the regression cannot do, such as moving a low along a wind that changes every day.

**After ten days nobody does much better than the usual weather.** For the temperature the regression is even slightly better than the LSTM.

**The altitude fields bring much of the skill.** The same command with `--surface` keeps only the pressure and the temperature of the surface.
RMS error of the pressure, in hPa:

| Days ahead | 1 | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| LSTM, two surface fields | 1.94 | 3.34 | 4.35 | 5.59 | 6.19 | 6.75 |
| LSTM, ten fields | 1.50 | 2.40 | 3.27 | 4.82 | 5.79 | 6.68 |

For the temperature the gain is smaller: 1.60 °C against 1.75 at five days, and none at one day (0.78 against 0.76).

**The diffusion gives an honest ensemble.** The members keep the contrast of real weather, to within 15 %, while the pressure maps
of the LSTM lose 43 % of theirs in ten days. After the first day, the spread of the members matches the error of their mean
to within 10 %; before, it is up to 21 % too wide.

**But its score is hardly better than that of a simple ensemble.** Take the forecast of the LSTM and add errors it made at other
dates: over the first week the CRPS is the same to within 4 %. At ten days the diffusion is 3 % better for the pressure and the height, too little
to conclude from 120 forecasts. What the diffusion adds is elsewhere: its errors are drawn for the weather of the day, not taken
from another day, so each map is a possible future of today.

On a small GPU (Tesla T4) the command takes about three hours: 9 minutes for the autoencoder, 51 for the LSTM, 96 for the diffusion and 24 for the
forecasts and the references.

:::{admonition} How close is this to the best possible forecast?
:class: note

ERA5 cannot tell: nobody knows the best forecast that these ten fields allow. A toy planet can.
Its waves are carried by a hidden wind and renewed by random noise, so the best possible forecast can be
computed exactly ([`toy.py`](../../healpix_ai/tutorials/toy.py)). The same networks, trained on it, see four maps:

| RMS error, steps ahead | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| Persistence | 0.44 | 0.83 | 1.01 | 1.22 |
| Best possible from the last map only | 0.33 | 0.61 | 0.74 | 0.86 |
| LSTM | 0.26 | 0.43 | 0.54 | 0.70 |
| Mean of 16 diffusion members | 0.27 | 0.45 | 0.57 | 0.72 |
| Best possible from the four maps | 0.26 | 0.43 | 0.54 | 0.68 |

The LSTM is at most 4 % above the best possible error, and well below the best forecast from one map: it has found the
hidden wind in the history. The mean of the diffusion is about 7 % above; about 3 % are expected, because it is a mean over 16 members
only. The CRPS of the diffusion is within 5 % of that of a perfect ensemble. So the method can come close to
the limit when the data hold the answer.

Run it with `python -m healpix_ai.tutorials.latent --toy`.
:::

### How to read the scores

* **RMS error** rewards the mean of the possible futures. One member of an ensemble is always worse
  than the mean of the members: this is expected, not a fault.
* **CRPS** compares a whole ensemble with what happened. For a single forecast it is the mean absolute
  error.
* **Spread over error**: in an honest ensemble the distance between the members equals the error of
  their mean. A ratio below 1 means that the ensemble is too sure of itself.
* **Contrast of the maps** (their standard deviation): a forecast that hedges loses it.
* **With past errors**: the simple way to make an ensemble. Take a forecast, and add to it the errors that the same
  method made at other dates. Any ensemble should be compared with this one.

## Which one to choose?

| | LSTM | Diffusion |
|---|---|---|
| You get | one smooth forecast | as many plausible forecasts as you want |
| Use it for | the best single guess | risks, extremes, uncertainty |
| Cost of a forecast | 1 network call per step | 15 calls per step and per member |

Start with the linear regression, then the LSTM. Their errors tell how much of the future can be
forecast. Take the diffusion when you need to know what else could happen.

## Try

* A finer grid: WeatherBench 2 also has ERA5 at 1.5 degree.
* More levels, or the temperature and the humidity in altitude: add them to `FIELDS` in `era5.py`.
* Slower fields: [the sea-surface temperature experiment](../sst_forecast.md) uses the same two stages
  to forecast the ocean months ahead.

Next: [describe places without labels](../embedding.md).
