"""The week of September 2024: its days do not mix, and the maps go back to their units and places."""

import numpy as np
import pytest
import torch

from healpix_ai.foundation import data, references as ref, week, windows as win
from healpix_ai.foundation.evaluate import linear_errors, model_errors
from healpix_ai.foundation.model import Config, MaskedModel

TINY = dict(dim=32, depth=1, heads=2, decoder_dim=32, decoder_depth=1, decoder_heads=2)


@pytest.fixture(scope="module")
def made():
    d = data.fake(28)
    d["time"] = np.datetime64("2024-09-01T00", "h") + 6 * np.arange(28).astype("timedelta64[h]")
    norm = win.Normaliser.fit(d)
    torch.manual_seed(0)
    return d, norm, win.Windows(d, norm), MaskedModel(Config(**TINY)).eval()


def test_days_do_not_mix(made):
    w = made[2]
    read = {k: {int(t) - i for t in week.days(w, *d).usable for i in (0, 1)} for k, d in week.DAYS.items()}
    assert read == {"learn": set(range(16)), "choose": set(range(16, 20)), "test": set(range(24, 28))}
    assert len(w.usable) == 27                                       # the windows of the week are not changed


def test_fields_are_the_maps(made):
    d, norm, w, _ = made
    b = w.cut([9] * ref.N_WINDOWS, np.arange(ref.N_WINDOWS))["x"][:, 1, : ref.CENTRAL].flatten(0, 1).numpy()
    for n, x in week.fields(norm, w.time[9], b).items():
        assert np.abs(x - d["surface"][n][9]).max() < 0.05, n


def test_blind_model_does_not_see_the_date(made):
    _, _, w, net = made
    x = week.days(w, 7, 7)
    other = week.days(w, 7, 7)
    other.date = w.date + 1
    with torch.no_grad():
        torch.nn.init.normal_(net.unknown)
    a, b, c, d = (model_errors(net, v, 3, "m", k).table()["hole"]["m"]["wind"]
                  for v, k in ((x, (True, True)), (other, (True, True)), (x, (True, False)), (other, (True, False))))
    assert a != b and c == d


def test_all_methods_are_scored_on_the_same_maps(made, monkeypatch):
    w = made[2]
    test, real = week.days(w, *week.DAYS["test"]), ref.Covariance
    monkeypatch.setattr(week.ref, "Covariance", lambda x: real(x, 32, rings=[0]))
    monkeypatch.setattr(week, "linear_errors", lambda *a, **k: linear_errors(*a, **k, only=("next map",), ridges=(0.1,)))
    many = week.long_linear({"train": w, "valid": w}, test, every=9)
    cov = real(w, 32, rings=[0])
    whole, one = (linear_errors(cov, {"test": test}, n, only=("next map",), ridges=(0.1,))["test"].table() for n in (1, 3))
    assert len(test.usable) == 3
    week.same_maps(many, whole)
    assert many["next map"]["persistence"] == pytest.approx(whole["next map"]["persistence"], rel=1e-5)
    with pytest.raises(ValueError):                                  # the thinned test is a different one
        week.same_maps(many, one)


def test_scene_fills_the_sphere(made, monkeypatch):
    _, norm, w, net = made
    real = ref.Covariance
    monkeypatch.setattr(week.ref, "Covariance", lambda x: real(x, 32, rings=[0]))
    monkeypatch.setattr(week, "ASKED", ("random",))
    s = week.scene({"train": w, "valid": w, "hk27": w}, net, norm, every=20)
    assert set(k.split("/")[0] for k in s) == {"truth", "random, linear", "random, model"}
    assert all(v.shape == (49152,) and np.isfinite(v).all() for v in s.values())
    assert np.abs(s["truth/msl"] - s["random, model/msl"]).max() > 0
