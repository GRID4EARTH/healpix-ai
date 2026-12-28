# API reference

Read from the source code. The layers themselves (`HealPixConv`, `HealPixGroupNorm`, ...) are
documented by [healpix-analyse](https://grid4earth.eu/healpix-analyse/).

## Building blocks

```{eval-rst}
.. autoapisummary::

   healpix_ai.models.blocks.ConvNormAct
   healpix_ai.models.blocks.ResBlock
   healpix_ai.models.blocks.AttnBlock
   healpix_ai.models.blocks.Down
   healpix_ai.models.blocks.Up
   healpix_ai.models.blocks.FiLM
   healpix_ai.models.blocks.PositionalEncoding
   healpix_ai.models.blocks.noise_embedding
```

## Networks

```{eval-rst}
.. autoapisummary::

   healpix_ai.tutorials.resnet.ResNet
   healpix_ai.tutorials.unet.UNet
   healpix_ai.tutorials.latent.AutoEncoder
   healpix_ai.tutorials.latent.LatentLSTM
   healpix_ai.tutorials.latent.LatentDiffusion
   healpix_ai.models.forecaster.LatentForecaster
   healpix_ai.models.operator_forecaster.OperatorForecaster
   healpix_ai.models.diffusion.ResidualDiffusion
```

## Embedder

```{eval-rst}
.. autoapisummary::

   healpix_ai.embedding.config.EmbedConfig
   healpix_ai.embedding.data.write_shard
   healpix_ai.embedding.data.TokenDataset
   healpix_ai.embedding.tokens.extract_tokens
   healpix_ai.embedding.model.HealpixEmbedder
   healpix_ai.embedding.export.embed_shards
   healpix_ai.embedding.export.write_zarr
```

## Masked model of the weather

```{eval-rst}
.. autoapisummary::

   healpix_ai.foundation.data.load
   healpix_ai.foundation.windows.Normaliser
   healpix_ai.foundation.windows.Windows
   healpix_ai.foundation.model.MaskedModel
   healpix_ai.foundation.references.Linear
   healpix_ai.foundation.references.Covariance
   healpix_ai.foundation.few_labels.StormHead
```

## ERA5 for the tutorials

```{eval-rst}
.. autoapisummary::

   healpix_ai.tutorials.era5.load
   healpix_ai.tutorials.era5.anomalies
   healpix_ai.tutorials.era5.period
   healpix_ai.tutorials.era5.regrid
   healpix_ai.tutorials.era5.constant
   healpix_ai.tutorials.common.fit
   healpix_ai.tutorials.common.draw_map
   healpix_ai.tutorials.fast.speed_up
```

## Storms: wind, observed tracks, linking

```{eval-rst}
.. autoapisummary::

   healpix_ai.tutorials.storms.DivergenceCurl
   healpix_ai.tutorials.storms.load_wind
   healpix_ai.tutorials.storms.load_tracks
   healpix_ai.tutorials.storms.link
   healpix_ai.tutorials.storms.score
   healpix_ai.tutorials.resnet.detect
   healpix_ai.tutorials.resnet.detect_maxima
```

## Toy planet

```{eval-rst}
.. autoapisummary::

   healpix_ai.tutorials.toy.ToyWeather
   healpix_ai.tutorials.toy.RandomField
   healpix_ai.tutorials.toy.Neighbours
```

## Grid, references and scores

```{eval-rst}
.. autoapisummary::

   healpix_ai.grid.cell_ids
   healpix_ai.grid.lonlat
   healpix_ai.grid.lonlat_to_cell
   healpix_ai.baselines.persistence
   healpix_ai.baselines.damped_persistence
   healpix_ai.baselines.LIM
   healpix_ai.metrics.rmse
   healpix_ai.metrics.acc
   healpix_ai.metrics.index_correlation
   healpix_ai.tutorials.latent.crps
   healpix_ai.tutorials.latent.with_past_errors
   healpix_ai.tutorials.unet.OptimalInterpolation
```

## Every module

```{toctree}
---
maxdepth: 3
---
/autoapi/healpix_ai/index
```
