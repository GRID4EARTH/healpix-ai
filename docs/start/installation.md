# Installation

## Requirements

- Python ≥ 3.10
- [PyTorch](https://pytorch.org/) (CPU or GPU)
- [healpix-analyse](https://grid4earth.eu/healpix-analyse/), for the layers
- [healpix-geo](https://healpix-geo.readthedocs.io/) ≥ 0.5, for the geometry of the cells

## Install

```bash
pip install git+https://github.com/GRID4EARTH/healpix-analyse.git
git clone https://github.com/GRID4EARTH/healpix-ai.git
cd healpix-ai
pip install -e ".[tutorials]"
```

| Extra | What it is for |
|---|---|
| `tutorials` | SciPy, Matplotlib and the ERA5 download, for the [tutorials](../tutorials/index.md) |
| `era5` | reading ERA5, for the [sea-surface temperature experiment](../sst_forecast.md) |
| `test` | pytest, and what the tutorials need |
| `docs` | Sphinx, to build this site |

## Check that it worked

```python
import torch
from healpix_ai.tutorials.unet import UNet

net = UNet(level=4, c_in=1, c_out=1, device="cpu")
print(net(torch.randn(8, 1, 12 * 4**4)).shape)      # torch.Size([8, 1, 3072])
```

Or run a whole tutorial with a few training steps, on random maps and without any download:

```bash
python -m healpix_ai.tutorials.resnet --quick
```

## GPU

A GPU is used when PyTorch finds one. The fast kernels of healpix-analyse are written with Triton and
need CUDA 12. Without them the same layers run in plain PyTorch, more slowly. The tutorials then replace the
convolutions by sparse products, which give the same result 5 to 10 times faster:

```python
from healpix_ai.tutorials.fast import speed_up

net = speed_up(net)      # does nothing where the fast kernels run
```
