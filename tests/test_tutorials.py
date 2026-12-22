"""The ERA5 reader, the toy planet, the references and the networks of the tutorials.  No download."""

import math

import numpy as np
import pytest
import torch

from healpix_ai import grid
from healpix_ai.tutorials import era5, latent, resnet, unet
from healpix_ai.tutorials.toy import Neighbours, RandomField, ToyWeather, unit_vectors

LEVEL = 3


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_regrid_reads_the_right_place():
    lon, lat = np.arange(0, 360, 5.625), np.arange(-87.1875, 90, 5.625)
    x = np.cos(np.radians(lat)) * np.cos(np.radians(lon - 100))[:, None] + np.sin(np.radians(lat))
    clon, clat = (np.radians(a) for a in grid.lonlat(4))
    want = np.cos(clat) * np.cos(clon - np.radians(100)) + np.sin(clat)
    ijw = era5.bilinear(lon, lat, 4)
    assert np.abs(era5.regrid(x, ijw) - want).max() < 0.01
    x[:20] = np.nan                                                      # land: left out, not spread
    y = era5.regrid(x, ijw)
    assert np.isnan(y).any() and np.nanmax(np.abs(y - want)) < 0.1


def test_anomalies_use_the_training_years_only():
    days = np.arange("1979-01-01", "1983-01-01", dtype="datetime64[D]")
    season = 10 * np.cos(2 * np.pi * (days - days.astype("datetime64[Y]")).astype(int) / 365.25)
    x = np.stack([season, season + 5 * (era5.year_of(days) == 1982)], 1)
    a, _ = era5.anomalies(days, x, train=(1979, 1981))
    assert np.abs(a[:, 0]).max() < 1e-3
    assert np.allclose(a[era5.year_of(days) == 1982, 1], 5, atol=1e-3)


def test_load_leaves_out_the_empty_maps(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALPIX_AI_DATA", str(tmp_path))
    x = np.ones((3, 12), np.float16)
    x[1], x[2, 0] = np.nan, np.nan
    np.savez(tmp_path / "sst.npz", days=np.array([0, 10, 20], np.int32), x=x)
    days, y = era5.load("sst")
    assert list(days.astype(int)) == [0, 20] and np.isnan(y[1, 0]) and np.isfinite(y[0]).all()


def test_periods_do_not_overlap():
    days = np.arange("1979-01-01", "2023-01-01", dtype="datetime64[D]")
    assert (sum(era5.period(days, p).astype(int) for p in (era5.TRAIN, era5.VALID, era5.TEST)) == 1).all()


def test_random_field_has_unit_variance():
    f = RandomField(LEVEL)
    x = f.to_map(f.noise(4000, generator=gen()))
    assert abs(float(x.var()) - 1) < 0.03 and float(x.var(0).std()) < 0.05


def test_wind_carries_the_maps_eastward():
    w = ToyWeather(LEVEL, rossby=0.0, memory=1e9)
    a = w.noise(1, generator=gen())
    turned = w.to_map(w.forecast_known_wind(a, torch.tensor([math.pi / 4]), 2))[0, 1]
    v = unit_vectors(LEVEL)                                              # a quarter turn: cell onto cell
    to = (torch.stack([-v[:, 1], v[:, 0], v[:, 2]], 1) @ v.T).argmax(1)
    assert torch.allclose(turned[to], w.to_map(a)[0], atol=2e-3)


def test_toy_weather_bounds_are_exact():
    w = ToyWeather(LEVEL)
    a, u = w.simulate(1500, 12, generator=gen())
    x = w.to_map(a)[:, :, None]

    def err(f):
        return latent.rmse(w.to_map(f)[:, :, None], x[:, 6:])[:, 0]
    known = err(w.forecast_known_wind(a[:, 5], u, 6))
    assert torch.allclose(known, w.spread(torch.arange(1, 7)), rtol=0.03)
    hist, one = err(w.forecast_from_history(a[:, :6], 6)), err(w.forecast_from_history(a[:, 5:6], 6))
    assert (hist >= known * 0.999).all() and hist[-1] < 1.1 * known[-1] and one[-1] > 1.2 * hist[-1]


def test_crps():
    e, y = torch.randn(2000, 20, 3, 2, 4, generator=gen()), torch.randn(2000, 3, 2, 4, generator=gen(1))
    assert torch.allclose(latent.crps(e, y), torch.full((3, 2), 1 / math.sqrt(math.pi)), atol=0.02)
    assert torch.allclose(latent.crps(e[:, :1], 0 * y), e[:, 0].abs().mean((0, 3)))


def test_references_of_the_unet():
    f = RandomField(LEVEL, 4)
    x = f.to_map(f.noise(600, generator=gen()))
    holes = unet.Clouds(LEVEL)(100, gen(1))
    assert 0.4 < holes.float().mean() < 0.75
    y = x[500:].masked_fill(holes, float("nan"))
    oi = unet.OptimalInterpolation(x[:500], 24)                          # 24 patterns make these maps entirely
    oi.rest = torch.tensor(1e-6)
    assert (oi(y, 1.0) - x[500:]).abs().max() < 0.1
    near = unet.spread_out(y, Neighbours(LEVEL), 10)
    assert torch.equal(near[~holes], x[500:][~holes]) and ((near - x[500:])[holes] ** 2).mean() < 0.6


def test_ridge_finds_a_linear_rule():
    x = torch.randn(600, 2, 20, generator=gen())
    y = x[:, 0, 3] - 2 * x[:, 1, 5] + 1
    p = resnet.ridge(x, y, torch.arange(400), torch.arange(400, 500))
    assert resnet.scores(p[500:], y[500:])["correlation"] > 0.99


def test_networks_shapes_and_gradients():
    x = torch.randn(4, 2, 768, generator=gen())
    x[:, 0, :200] = float("nan")
    net = unet.UNet(LEVEL, 2, 1, widths=(8, 8, 16))
    y = net(x)
    assert y.shape == (4, 1, 768) and torch.isfinite(y).all()
    y.square().mean().backward()
    assert all(p.grad is not None for p in net.parameters())
    for weights in (True, False):
        assert resnet.ResNet(LEVEL, 2, 5, widths=(8, 16), weights=weights)(torch.nan_to_num(x)).shape == (4, 5)
    lstm, h, w = latent.LatentLSTM(1, 3, width=8), torch.randn(2, 4, 3, 48), torch.zeros(2, 2)
    assert lstm(h, w, 5).shape == (2, 5, 3, 48)
    diff = latent.LatentDiffusion(1, 3, history=4)
    diff.step_loss(h, w, h[:, 0]).backward()
    assert all(p.grad is not None for p in diff.parameters())
    assert diff(h, w, 2, 3, n_steps=3).shape == (2, 3, 2, 3, 48)


@pytest.mark.parametrize("tutorial, options", [(resnet, {}), (unet, {}), (latent, {}), (latent, {"toy": True})],
                         ids=["resnet", "unet", "latent", "toy"])
def test_tutorial_runs(tutorial, options, tmp_path, monkeypatch):
    monkeypatch.setattr(era5, "_get", lambda *a: pytest.fail("a test must not download"))
    name, res = tutorial.main(tmp_path, quick=True, **options)
    assert res and list(tmp_path.glob(f"{name}*.png"))
    assert "nan" not in str(res).lower()
