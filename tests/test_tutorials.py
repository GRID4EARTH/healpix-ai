"""The toy planet has the properties the tutorials rely on, and every tutorial runs."""

import math

import numpy as np
import pytest
import torch

from healpix_ai.tutorials import latent, resnet, unet
from healpix_ai.tutorials.toy import Neighbours, RandomField, StormMaps, ToyWeather, unit_vectors

LEVEL = 3


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_random_field_has_unit_variance():
    f = RandomField(LEVEL)
    x = f.to_map(f.noise(4000, generator=gen()))
    assert abs(float(x.var()) - 1) < 0.03 and float(x.var(0).std()) < 0.05       # the same everywhere


def test_wind_carries_the_maps_eastward():
    w = ToyWeather(LEVEL, rossby=0.0, memory=1e9)
    a = w.noise(1, generator=gen())
    turned = w.to_map(w.forecast_known_wind(a, torch.tensor([math.pi / 4]), 2))[0, 1]
    # a quarter turn moves every cell onto another cell
    v = unit_vectors(LEVEL)
    east = torch.stack([-v[:, 1], v[:, 0], v[:, 2]], 1)
    to = (east @ v.T).argmax(1)
    assert torch.allclose(turned[to], w.to_map(a)[0], atol=2e-3)


def test_weather_is_stationary_and_its_bounds_are_exact():
    w = ToyWeather(LEVEL)
    a, u = w.simulate(1500, 12, generator=gen())
    x = w.to_map(a)
    assert abs(float(x[:, -1].var()) - 1) < 0.05
    known = w.to_map(w.forecast_known_wind(a[:, 5], u, 6))
    err = latent.rmse(known, x[:, 6:])
    assert torch.allclose(err, w.spread(torch.arange(1, 7)), rtol=0.03)
    hist = latent.rmse(w.to_map(w.forecast_from_history(a[:, :6], 6)), x[:, 6:])
    one = latent.rmse(w.to_map(w.forecast_from_history(a[:, 5:6], 6)), x[:, 6:])
    assert (hist >= err * 0.999).all() and (hist[-1] < 1.1 * err[-1]) and (one[-1] > 1.2 * hist[-1])


def test_storm_maps():
    s = StormMaps(LEVEL)
    x, count, mask = s.sample(300, gap=True, generator=gen())
    assert set(count.tolist()) == {0, 1, 2, 3, 4} and x.shape == (300, 1, 768)
    assert not mask[count == 0].any() and mask[count > 0].any(1).all()
    gap = torch.isnan(x).float().mean()
    assert 0.12 < gap < 0.28
    assert torch.nanmean(x[:, 0][mask]) < torch.nanmean(x[:, 0][~mask]) - 1
    nb = Neighbours(LEVEL)
    v = -(unit_vectors(LEVEL) @ unit_vectors(LEVEL)[100])
    assert torch.nonzero(nb.minima(v)).ravel().tolist() == [100]


def test_crps():
    t = torch.zeros(2000, 3, 4)
    e = torch.randn(2000, 20, 3, 4, generator=gen())
    y = torch.randn(2000, 3, 4, generator=gen(1))
    assert torch.allclose(latent.crps(e, y), torch.full((3,), 1 / math.sqrt(math.pi)), atol=0.02)
    assert torch.allclose(latent.crps(e[:, :1], t), e[:, 0].abs().mean((0, 2)))


def test_networks_shapes_and_gradients():
    x, count, mask = StormMaps(LEVEL).sample(4, gap=True, generator=gen())
    net = unet.UNet(LEVEL, 1, 1, widths=(8, 8, 16))
    y = net(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    unet.segmentation_loss(y[:, 0], mask).backward()
    assert all(p.grad is not None for p in net.parameters())
    r = resnet.ResNet(LEVEL, 1, 5, widths=(8, 16))
    assert r(torch.nan_to_num(x)).shape == (4, 5)
    lstm = latent.LatentLSTM(1, 3, width=8)
    h = torch.randn(2, 4, 3, 48)
    assert lstm(h, 5).shape == (2, 5, 3, 48)
    diff = latent.LatentDiffusion(1, 3, history=4)
    diff.step_loss(h, h[:, 0]).backward()
    assert all(p.grad is not None for p in diff.parameters())
    assert diff(h, 2, 3, n_steps=3).shape == (2, 3, 2, 3, 48)


@pytest.mark.parametrize("tutorial", [resnet, unet, latent])
def test_tutorial_runs(tutorial, tmp_path):
    name, res = tutorial.main(tmp_path, quick=True)
    assert res and list(tmp_path.glob(f"{name}*.png"))
    if name == "latent":
        assert np.isfinite(sum((v for v in res["rmse"].values()), [])).all()
