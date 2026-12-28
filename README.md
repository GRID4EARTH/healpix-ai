# healpix-ai

Deep learning for data on the sphere: weather, ocean, climate, satellite images.

The data live on [HEALPix](docs/start/basics.md) cells, which all have the same area and leave no edge and
no distorted pole. The layers (convolution, resampling, normalisation, attention) come from
[healpix-analyse](https://github.com/GRID4EARTH/healpix-analyse). This package builds the networks
with them, trains them and measures what they are worth.

## Learn with short examples

| Tutorial | Network | Question |
|---|---|---|
| [Find and follow the storms](docs/tutorials/resnet.md) | ResNet | which objects are in a map, and where |
| [See the ocean under the clouds](docs/tutorials/unet.md) | U-Net | one answer per cell, with missing data |
| [Forecast the next ten days](docs/tutorials/latent_forecast.md) | autoencoder, then LSTM or diffusion | the next maps, and how sure we are |
| [Train your own embedder](docs/embedding.md) | vision transformer (ViT) | describe places without labels; example on Sentinel-2 |

The first three run with one command on ERA5, the reanalysis of the weather since 1979. The command
downloads an extract once, and compares the network with the simple methods of the field:

```bash
python -m healpix_ai.tutorials.resnet
```

New to HEALPix? Start with [the essentials](docs/start/basics.md). Not sure which network you need? See
[which network for which problem](docs/tutorials/index.md).

## Install

```bash
git clone https://github.com/GRID4EARTH/healpix-ai.git
cd healpix-ai
pip install -e ".[tutorials]"      # or ".[era5,test]" for the SST experiment and the tests
```

It needs Python and PyTorch; a GPU is used when there is one.

## A network in five lines

```python
import torch
from healpix_ai.tutorials.unet import UNet

net = UNet(level=4, c_in=1, c_out=1, device="cpu")
maps = torch.randn(8, 1, 12 * 4**4)       # [batch, channels, cells], NaN where data are missing
out = net(maps)                           # one value per cell, same shape
```

## Real cases

* [Sea-surface temperature, months ahead](docs/sst_forecast.md): ERA5, against persistence and a
  linear inverse model.
* [A masked model of the weather](docs/foundation.md): a small foundation model trained on ERA5 without
  labels, then used for the rain and the storms with few examples.
* [`rust/hpx-unet`](rust/hpx-unet/README.md): trains the U-Nets of the parameter-efficiency study
  (HEALPix gauge convolution, GCN, GAT, flat and the EGU26 oriented GNN) on one GPU without Python,
  1.3× to 16× faster than the PyTorch loop, with a float64 equivalence check against the PyTorch
  layers of healpix-analyse.
* [`papers/gauge_equiv`](papers/gauge_equiv/README.md): the code of that study.

## Documentation

The pages of `docs/` can be read on GitHub. To build them as a site, with the API reference:

```bash
pip install -e ".[docs]"
python -m sphinx -W -b html docs docs/_build/html      # then open docs/_build/html/index.html
```

## Tests

`pytest` runs the SST chain on synthetic data at level 3, the embedder and the tutorials, on a CPU.

## License

Apache 2.0.
