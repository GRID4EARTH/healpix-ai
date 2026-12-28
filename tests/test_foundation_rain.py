"""The rain test of the masked ERA5 model: which maps are read, where the answers go, the simple methods."""

import numpy as np
import pytest
import torch

from healpix_ai.foundation import data, few_labels as few, rain, windows as win
from healpix_ai.foundation.model import Config, MaskedModel

SMALL = Config(dim=32, depth=1, heads=2, decoder_dim=32, decoder_depth=1, decoder_heads=2)


@pytest.fixture(scope="module")
def made():
    """Rain that depends on the vapour of the second map only."""
    d = data.fake(16)
    v = d["surface"]["tcwv"].astype(np.float32)
    x = np.expm1(1 + v / np.abs(v).max()).astype(np.float16)
    ground = np.zeros((2, rain.NPIX), np.float32)
    return rain.Maps(d, np.arange(16), x, ground), win.Windows(d, win.Normaliser.fit(d), ground)


def test_rain_maps_of_a_split():
    for split in data.SPLITS:
        rows, n = data.rain_rows(split), len(data.steps(split))
        assert len(set(rows)) == len(rows) and rows.max() < n
        assert len(rows) == (8 * data.RAIN_FILES if split == "train" else n)
    d = {"time": data.times("train"), "surface": {}, "upper": {}}
    m = rain.Maps(d, data.rain_rows("train"), None, np.zeros((2, 1)))
    k = m.rows[m.usable]
    assert (d["time"][k] - d["time"][k - 1] == np.timedelta64(6, "h")).all()
    assert len(m.usable) == 7 * data.RAIN_FILES                      # the first map of each file has no map before


def test_answers_of_the_windows_go_back_to_their_place(made):
    m, w = made

    class Perfect(few.StormHead):
        def forward(self, b):
            cells = w.cells[:192, :16]
            return torch.as_tensor(m.answer([5])[0]).view(-1, 16)[cells].transpose(1, 2)
    out = rain.outputs(Perfect(MaskedModel(SMALL), True), m, w, [5], torch.device("cpu"))
    assert np.array_equal(out.numpy(), m.answer([5]))


def test_regression_finds_a_simple_rule(made):
    m, _ = made
    c = rain.Cells(m, np.array([2, 5, 9]), np.array([12]), torch.device("cpu"), 0, most=3e4)
    y = m.answer([14])
    out = c.maps(c.regression(), m, [14]).numpy()
    assert ((out - y) ** 2).mean() < 0.02 * y.var()


def test_kept_numbers_are_the_numbers(made):
    m, _ = made
    assert np.array_equal(m.cells(6), rain.features(m, [6])[0]) and m.cells(6) is m.cells(6)
    assert np.array_equal(m.cells(9), rain.features(m, [9])[0])


def test_score():
    y = np.log1p(np.random.default_rng(0).gamma(0.5, 6, (3, rain.NPIX)))
    usual = np.full_like(y, y.mean())
    cut = np.log1p(rain.HEAVY)
    assert rain.score(y, y, usual, cut) == {"error": 0, "error, tropics": 0, "error, middle latitudes": 0, "heavy rain": 1}
    s = rain.score(usual, y, usual, cut)
    assert s["error"] == 1 and s["heavy rain"] == 0


@pytest.mark.parametrize("method", ["pretrained", "ResNet"])
def test_a_run(made, tmp_path, method, monkeypatch):
    m, w = made
    MaskedModel(SMALL).save(tmp_path / "m.pt")
    monkeypatch.setattr(rain, "N_WINDOWS", 192)
    one = rain.Maps(m.d, m.rows, m.rain, m.constants, every=20)
    r = rain.run(method, 4, 0, m, w, {"test": (one, w)}, rain.usual_rain(m), tmp_path / "m.pt", 1, torch.device("cpu"))
    assert np.isfinite(list(r["test"].values())).all() and r["maps"] == 4
