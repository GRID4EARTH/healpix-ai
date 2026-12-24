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


def fake_store(monkeypatch, value, chunk):
    """A store in memory: ``value(t, lat)`` everywhere on the parallels, ``t`` counted from 1959 in steps of 6 h."""
    lon, lat = np.arange(0, 360, 5.625), np.arange(-87.1875, 90, 5.625)

    def read(var, key):
        if var in ("longitude", "latitude"):
            return lon if var == "longitude" else lat
        c, *rest = (int(k) for k in key.split("."))
        t = np.arange(c * chunk, (c + 1) * chunk)
        x = np.stack([value(t, level)[:, None, None] + 0 * lon[:, None] + 0 * lat for level in range(len(era5.LEVELS))], 1)
        return x if len(rest) == 3 else x[:, 0]
    monkeypatch.setattr(era5, "_open", lambda *a: (None, read, {f"{v}/.zarray": {"chunks": [chunk]} for v in ("geopotential", "sea_surface_temperature")}))
    monkeypatch.setattr(era5, "YEARS", (1959, 1959))


def test_download_reads_the_right_maps_and_levels(monkeypatch):
    fake_store(monkeypatch, lambda t, level: 98.0665 * (era5.FIELDS["z500"][3] * -1 + t + 1000 * (level == era5.LEVELS.index(850))), 100)
    times, x = era5.download(["z500", "z850"])
    assert times[1] - times[0] == np.timedelta64(12, "h") and len(times) == 730
    assert np.allclose(x[0].mean(1), 2 * np.arange(730), rtol=1e-3)                  # one map out of two of the store
    assert np.allclose(x[1, 0], 1000 + 565 - 145, rtol=1e-3)


def test_download_leaves_out_the_empty_maps(monkeypatch):
    fake_store(monkeypatch, lambda t, level: np.where(t >= 800, np.nan, 273.15 + t / 100.0), 8)
    times, x = era5.download_sst()
    assert np.isfinite(x).all() and times[1] - times[0] == np.timedelta64(24 * era5.SST_DAYS, "h")
    assert len(times) == 50 and np.allclose(x[1], (16 + 3.5) / 100, atol=1e-3)       # the mean of two days


def test_load_reads_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALPIX_AI_DATA", str(tmp_path))
    monkeypatch.setattr(era5, "_get", lambda *a: pytest.fail("a test must not download"))
    np.savez(tmp_path / f"sst_{era5.SST_DAYS}d.npz", hours=np.array([0, 96]), x=np.ones((2, 12), np.float16))
    times, y = era5.load("sst")
    assert times[1] == np.datetime64("1970-01-05T00") and y.shape == (2, 12)


def test_anomalies_remove_the_hour_of_the_day():
    times = np.arange("1979-01-01T00", "1983-01-01T00", 12, dtype="datetime64[h]")
    a, _ = era5.anomalies(times, np.tile([1.0, 7.0], len(times) // 2)[:, None], train=(1979, 1981))
    assert np.abs(a).max() < 1e-3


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
    x = f.to_map(f.noise(3100, generator=gen()))
    windows = torch.arange(3, 3000)[:, None] - torch.arange(unet.MAPS)
    ocean = torch.arange(768) >= 100
    holes = unet.Clouds(LEVEL)(100, gen(1))
    assert 0.4 < holes.float().mean() < 0.75
    y = x[3000:].masked_fill(holes, float("nan")).masked_fill(~ocean, float("nan"))[:, None].repeat(1, unet.MAPS, 1)
    y[:, 1:] = float("nan")                                              # nothing in the maps before
    oi = unet.OptimalInterpolation(x, windows, ocean, 61, 0.001)(y)
    near = unet.spread_out(y, Neighbours(LEVEL), 10, 0.9)
    seen, find = ~holes & ocean, holes & ocean
    for filled in (oi, near):
        assert torch.equal(filled[seen], x[3000:][seen])
    assert ((oi - x[3000:])[find] ** 2).mean() < 0.8 * ((near - x[3000:])[find] ** 2).mean() < 0.6
    y[:, 1] = 2.0                                                        # the last value seen, a little smaller
    assert torch.allclose(unet.spread_out(y, Neighbours(LEVEL), 10, 0.9)[find], torch.tensor(1.8))


def test_an_ensemble_from_past_errors_is_centred_and_has_their_size():
    f, past = torch.zeros(200, 2, 1, 5), torch.randn(300, 2, 1, 5, generator=gen())
    e = latent.with_past_errors(f, past, torch.zeros_like(past), 50, gen(1))
    assert e.shape == (200, 50, 2, 1, 5) and abs(float(e.mean())) < 0.02 and abs(float(e.std()) - 1) < 0.02


def test_networks_shapes_and_gradients():
    x = torch.randn(4, 2, 768, generator=gen())
    x[:, 0, :200] = float("nan")
    net = unet.UNet(LEVEL, 2, 1, widths=(8, 8, 16))
    y = net(x)
    assert y.shape == (4, 1, 768) and torch.isfinite(y).all()
    y.square().mean().backward()
    assert all(p.grad is not None for p in net.parameters())
    assert resnet.ResNet(LEVEL, 2, 3, widths=(8, 16), blocks=(1, 1))(torch.nan_to_num(x)).shape == (4, 3, 192)
    assert latent.AutoEncoder(LEVEL, 2, 4, 8).encode(torch.nan_to_num(x)).shape == (4, 4, 192)
    h, clock = torch.randn(2, 2, 3, 48, generator=gen()), torch.zeros(2, 7, 3)
    lstm = latent.LatentLSTM(1, 3, torch.zeros(5, 48), width=8)
    assert lstm(h, clock, 5).shape == (2, 5, 3, 48)
    diff = latent.LatentDiffusion(1, 3, lstm, history=2, leads=5, width=8)
    f = lstm(h, clock, 5).detach()
    diff.step_loss(h, clock, f + 1, f, torch.tensor([0, 4])).backward()
    assert all(p.grad is not None for p in diff.parameters())
    assert all(p.grad is None for p in lstm.parameters())                # the forecast is given, not trained again
    assert diff(h, clock, 4, n_steps=3).shape == (2, 4, 5, 3, 48)
    ctx = diff.inputs(h, clock, f, torch.tensor([0, 4]))
    assert torch.equal(ctx[0, 3:6], h[0, -1]) and torch.equal(ctx[1, 3:6], f[1, 3])     # the state before the lead
    with torch.no_grad():                                                # no error to add: the forecast itself
        diff.scale_new.zero_()
        assert torch.equal(diff(h, clock, 2, n_steps=2)[:, 1], f)


@pytest.mark.parametrize("tutorial, options", [(resnet, {}), (unet, {}), (latent, {}), (latent, {"surface": True}), (latent, {"toy": True})],
                         ids=["resnet", "unet", "latent", "surface", "toy"])
def test_tutorial_runs(tutorial, options, tmp_path, monkeypatch):
    monkeypatch.setattr(era5, "_get", lambda *a: pytest.fail("a test must not download"))
    name, res = tutorial.main(tmp_path, quick=True, **options)
    assert res and list(tmp_path.glob(f"{name}*.png"))
    assert "nan" not in str(res).lower()
