"""End-to-end checks on synthetic data at a low level (CPU, a minute or two)."""

import json

import numpy as np
import pytest
import torch

from healpix_ai import grid
from healpix_ai.baselines import LIM
from healpix_ai.config import Config
from healpix_ai.data.calendar import harmonic_fit, pentad_of_days
from healpix_ai.data.dataset import PentadData, RolloutDataset
from healpix_ai.data.prepare import prepare
from healpix_ai.data.synthetic import write_synthetic
from healpix_ai.era5.regrid import ERA5_NLAT, ERA5_NLON, LatLonToHealpix
from healpix_ai.models.diffusion import ResidualDiffusion
from healpix_ai.models.forecaster import LatentForecaster, masked_mse

LEVEL = 3


def test_pentads():
    assert pentad_of_days(2001).max() == 72 and np.bincount(pentad_of_days(2001)).tolist() == [5] * 73
    c = np.bincount(pentad_of_days(2004))
    assert c[11] == 6 and c.sum() == 366


def test_harmonic_fit_exact():
    a = 2 * np.pi * (np.arange(73) + 0.5) / 73
    x = (1 + np.sin(a) + 0.3 * np.cos(2 * a))[:, None] * np.ones((1, 4))
    x[5, 2] = np.nan
    y = harmonic_fit(x, 3)
    assert np.allclose(y[:, 0], x[:, 0], atol=1e-5) and np.isfinite(y[:, 2]).all()


def test_regrid_constant_and_land():
    op = LatLonToHealpix(4)
    f = np.full((ERA5_NLAT, ERA5_NLON), 3.0, np.float32)
    assert np.allclose(op(f), 3.0)
    f[:, :720] = np.nan                       # western half "land"
    out = op(f, ocean=True)
    lon, _ = grid.lonlat(4)
    east = np.mod(lon, 360) > 185
    assert np.isfinite(out[east]).all() and np.allclose(out[east], 3.0)
    assert np.isnan(out[np.mod(lon, 360) < 175]).all()


def test_linear_trend():
    from healpix_ai.data.prepare import linear_trend
    t = 1979 + np.arange(400) / 73
    a = np.stack([0.3 + 0.02 * (t - 1990), np.full_like(t, np.nan), -0.01 * (t - 1990)], axis=1)
    a[::7, 0] = np.nan
    off, slope = linear_trend(t, a, 1990.0)
    assert np.allclose(slope[[0, 2]], [0.02, -0.01]) and np.allclose(off[[0, 2]], [0.3, 0.0], atol=1e-6)
    assert np.isnan(off[1]) and np.isnan(slope[1])


def test_lim_recovers_ar1():
    rng = np.random.default_rng(0)
    T, n = 4000, 6
    x = np.zeros((T, n))
    for t in range(1, T):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal(n)
    lim = LIM(n_eofs=n).fit(x, np.ones(T, bool))
    assert np.allclose(lim.propagator(1), 0.8 * np.eye(n), atol=0.05)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    write_synthetic(root, LEVEL, (2000, 2004))
    prepare(root, root, LEVEL, (2000, 2004), (2000, 2002))
    return root


def test_prepare_outputs(dataset):
    d = PentadData(dataset, LEVEL)
    assert d.anom.shape == (73 * 5, 10, 12 * 4 ** LEVEL)
    land = d.static[0] > 0.5
    assert np.isnan(d.anom[:, 0][:, land]).all() and np.isfinite(d.anom[:, 1]).all()
    tr = d.years_mask(2000, 2002)
    assert abs(np.nanmean(d.anom[tr, 0])) < 0.05 * d.std[0]
    assert d.stats["detrend"] and (dataset / f"L{LEVEL}" / "trend.npy").exists()
    # reusing the pentads gives the same anomalies
    a0 = np.array(d.anom[:, 1])
    prepare(dataset, dataset, LEVEL, (2000, 2004), (2000, 2002), reuse_pentads=True)
    assert np.allclose(np.load(dataset / f"L{LEVEL}" / "anomalies.npy")[:, 1], a0)


def test_forcing_modes(dataset):
    d = PentadData(dataset, LEVEL)
    kw = dict(n_hist=2, rollout=3)
    clim = RolloutDataset(d, ["sst"], ["t2m", "u10"], (2000, 2002), **kw)[5]["forcing"]
    pres = RolloutDataset(d, ["sst"], ["t2m", "u10"], (2000, 2002), forcing_mode="prescribed", **kw)[5]["forcing"]
    assert torch.equal(clim[:2], pres[:2]) and (clim[2:] == 0).all() and (pres[2:] != 0).any()


def test_forecaster_and_diffusion(dataset):
    torch.manual_seed(0)
    d = PentadData(dataset, LEVEL)
    sv, fv = ["sst"], ["t2m", "u10", "siconc"]
    ds = RolloutDataset(d, sv, fv, (2000, 2002), n_hist=2, rollout=3)
    b = torch.utils.data.default_collate([ds[i] for i in range(4)])
    land = torch.as_tensor(d.static[0])[None, None].expand(4, 1, -1)
    m = LatentForecaster(LEVEL, 1, 3, n_hist=2, widths=(8, 16), n_prop_blocks=2, dropout=0.1)
    assert type(m.prop[1]).__name__ == "AttnBlock"
    # with a zero propagator update and no latent decay, step 1 = D(z0) + r (x_t - D(z0))
    m.eval()
    with torch.no_grad():
        m.gamma.fill_(-30.0)
        z0 = m.encode(b["state"][:, :2], b["forcing"][:, 1], land, b["season"][:, 1])
        x_t = torch.nan_to_num(b["state"][:, 1])
        expect = m.decode(z0) + m.small_decay() * (x_t - m.decode(z0))
        got = torch.nan_to_num(m(b["state"], b["forcing"], b["season"], land, rollout=1)[:, 0])
        ocean = d.static[0] < 0.5
        assert torch.allclose(got[..., ocean], expect[..., ocean], atol=1e-4)
    m.train()
    pred, zs = m(b["state"], b["forcing"], b["season"], land, rollout=3, return_latents=True)
    z_true = m.target_latents(b["state"], b["forcing"], b["season"], land, 3)
    assert zs.shape == z_true.shape == (4, 3, 16, 12 * 4 ** (LEVEL - 1))
    assert torch.isfinite(z_true).all()
    assert pred.shape == (4, 3, 1, 12 * 4 ** LEVEL)
    assert torch.isnan(pred[:, :, 0, d.static[0] > 0.5]).all()
    assert torch.isfinite(pred[:, :, 0, d.static[0] < 0.5]).all()
    loss = masked_mse(pred, b["state"][:, 2:5])
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)

    diff = ResidualDiffusion(LEVEL, 1, 3, widths=(8, 16))
    x_hat = pred[:, 0].detach()
    ctx = diff.context(x_hat, b["state"][:, 1], b["forcing"][:, 2], land, b["season"][:, 2])
    dl = diff.loss(b["state"][:, 2] - x_hat, ctx)
    dl.backward()
    r = diff.sample(ctx, n_steps=4)
    assert r.shape == x_hat.shape and torch.isfinite(r).all()

    def residual_fn(xh, k, c):
        cc = diff.context(xh, c["hist"][:, -1], c["forcing"], c["static"], c["season"])
        return diff.sample(cc, n_steps=3)

    with torch.no_grad():
        ens = m(b["state"], b["forcing"], b["season"], land, rollout=3, mode="reencode",
                residual_fn=residual_fn)
    assert ens.shape == pred.shape


@pytest.mark.parametrize("operator", ["gauge", "gcn", "gat", "flat"])
def test_operator_families(dataset, operator):
    from healpix_ai.models.operator_forecaster import OperatorForecaster
    from healpix_ai.models.ops import GridToHealpix, HealpixToGrid
    torch.manual_seed(0)
    d = PentadData(dataset, LEVEL)
    ds = RolloutDataset(d, ["sst"], ["t2m", "u10"], (2000, 2002), n_hist=2, rollout=2)
    b = torch.utils.data.default_collate([ds[i] for i in range(2)])
    land = torch.as_tensor(d.static[0])[None, None].expand(2, 1, -1)
    m = OperatorForecaster(LEVEL, 1, 2, widths=(8, 16), n_prop_blocks=1, operator=operator)
    pred, zs = m(b["state"], b["forcing"], b["season"], land, rollout=2, return_latents=True)
    assert pred.shape == (2, 2, 1, 12 * 4 ** LEVEL)
    assert torch.isfinite(pred[..., d.static[0] < 0.5]).all()
    zt = m.target_latents(b["state"], b["forcing"], b["season"], land, 2)
    assert zs.shape == zt.shape
    loss = masked_mse(pred, b["state"][:, 2:4])
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    # checkpointed rollout: same loss and same gradients
    g0 = [p.grad.clone() for p in m.parameters() if p.requires_grad]
    m.zero_grad()
    m.grad_checkpoint = True
    torch.manual_seed(0)
    pred2 = m(b["state"], b["forcing"], b["season"], land, rollout=2)
    loss2 = masked_mse(pred2, b["state"][:, 2:4])
    loss2.backward()
    assert torch.allclose(loss, loss2)
    g1 = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(torch.allclose(a, c, atol=1e-5) for a, c in zip(g0, g1))
    if operator == "flat":   # the projection pair keeps a smooth field
        lon, lat = grid.lonlat(LEVEL)
        f = torch.as_tensor(np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon)), dtype=torch.float32)
        back = GridToHealpix(LEVEL)(HealpixToGrid(LEVEL)(f[None, None]))[0, 0]
        assert (back - f).abs().max() < 0.25


def test_train_and_evaluate(dataset, tmp_path):
    from healpix_ai.evaluate import evaluate
    from healpix_ai.train import train_forecaster

    cfg = Config(data_root=str(dataset), level=LEVEL, forcing_vars=["t2m", "u10", "siconc"],
                 train_years=[2000, 2002], val_years=[2003, 2003], test_years=[2004, 2004],
                 widths=[8, 16], n_prop_blocks=2, epochs=2, rollout_schedule=[[0, 1], [1, 2]],
                 batch_size=4, num_workers=0, n_leads=6, eval_stride=10, lim_eofs=5,
                 out_dir=str(tmp_path))
    d = PentadData(dataset, LEVEL)
    train_forecaster(cfg, d, tmp_path, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    log = [json.loads(line) for line in (tmp_path / "train_forecaster.jsonl").read_text().splitlines()]
    assert len(log) == 2 and np.isfinite(log[-1]["val"])
    assert all(np.isfinite(log[-1][k]) for k in ("train_state", "train_latent", "train_recon"))
    assert 0 < log[-1]["decay_min"] <= log[-1]["decay_median"] < 1
    res, _ = evaluate(cfg, (2004, 2004))
    assert set(res["methods"]) == {"persistence", "damped_persistence", "lim", "network"}
    assert all(np.isfinite(res["methods"]["persistence"]["rmse"]))
