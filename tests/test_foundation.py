"""The masked ERA5 model: windows, masks, no leak of the hidden values, linear references."""

import numpy as np
import pytest
import torch

from healpix_ai import grid
from healpix_ai.foundation import data, few_labels as few, hk27, references as ref, windows as win
from healpix_ai.foundation.evaluate import choose, table
from healpix_ai.foundation.model import Config, MaskedModel, draw_masks, hidden, loss_of
from healpix_ai.foundation.train import prepare, train, validation
from healpix_ai.tutorials import storms

SMALL = Config(dim=32, depth=1, heads=2, decoder_dim=32, decoder_depth=1, decoder_heads=2)


@pytest.fixture(scope="module")
def w():
    torch.manual_seed(0)
    return prepare("cpu", quick=True)[1]


def test_splits_do_not_touch():
    t = {s: data.times(s) for s in data.SPLITS}
    for a in t:
        for b in t:
            if a != b:
                assert np.abs(t[a][:, None][::8] - t[b][None, ::8]).min() > np.timedelta64(300, "D")
    assert all(len(v) % data.PER_FILE == 0 for v in t.values())


def test_windows_of_level_2_tile_the_sphere():
    for level, inside in zip(win.CENTRES, (16, 4)):
        cells, xy = win.window(level)
        assert np.array_equal(cells[:, :inside].ravel(), np.arange(3072))                    # and in NESTED order
        assert all(len(set(c)) == win.N_PLACES for c in cells)
        assert np.linalg.norm(xy, axis=-1).max() < 6.5
    lon, lat = grid.lonlat(4)                                        # y points north, x east, near the equator
    c = np.argmin(np.abs(grid.lonlat(3)[1]))
    cells, xy = win.window(3)
    assert np.corrcoef(xy[c, :, 1], lat[cells[c]])[0, 1] > 0.999
    assert np.corrcoef(xy[c, :, 0], (lon[cells[c]] - lon[cells[c][0]] + 180) % 360)[0, 1] > 0.999


def test_cut_reads_the_right_numbers():
    d = data.fake(16)
    norm = win.Normaliser.fit(data.fake(64, 9))
    w = win.Windows(d, norm)
    b = w.cut([5], [100])
    cells = w.cells[100].numpy()
    v = norm("v10", d["time"], d["surface"]["v10"])
    assert np.allclose(b["x"][0, 1, 7, 0, 16:32], v[5, cells[7] * 16: cells[7] * 16 + 16], atol=2e-2)
    q = norm("q", d["time"], d["upper"]["q"])
    assert np.allclose(b["x"][0, 0, 9, 4 + 2, 4], q[4, 2, cells[9]], atol=2e-2)
    assert b["date"][0].tolist() == [35, 214, 6]                     # 2005-08-02 06 h


def test_normaliser_removes_the_seasons(tmp_path):
    t = np.arange("2001-01-01T00", "2003-01-01T00", 6, dtype="datetime64[h]")
    lat = grid.lonlat(4)[1]
    season = np.cos(2 * np.pi * np.arange(len(t)) / 1461)[:, None] * lat + 3 * (np.arange(len(t)) % 4 == 2)[:, None]
    noise = np.random.default_rng(0).normal(size=(len(t), 3072)) * (1 + np.abs(lat) / 30)
    n = win.Normaliser.fit({"time": t, "surface": {}, "upper": {"z": (season + noise).astype(np.float32)}})
    n.save(tmp_path / "n.npz")
    x = win.Normaliser.load(tmp_path / "n.npz")("z", t, season + noise)
    assert abs(x.std() - 1) < 0.02 and abs(x[:, np.abs(lat) > 60].std() - 1) < 0.05
    assert np.abs(x.mean(0)).max() < 0.05


def test_hidden_values_do_not_leak(w):
    """Changing the hidden values, or those that do not exist, changes nothing in the answer."""
    net = MaskedModel(SMALL).eval()
    b = w["train"].cut([3, 9], [5, 400])
    keep = draw_masks(b["xy"], 0.25)
    h = hidden(keep)
    assert h.sum() == 2 * (win.N_TOKENS - win.N_TOKENS // 4)
    a = net(b, keep)
    x = b["x"] + 100 * h[..., None] + 100 * ~win.used()
    assert torch.equal(a, net({**b, "x": x}, keep))
    assert not torch.equal(a, net({**b, "x": b["x"] + ~h[..., None]}, keep))


def test_unknown_cell_and_date(w):
    net = MaskedModel(SMALL).eval()
    with torch.no_grad():
        net.unknown.normal_()
    b, no = w["train"].cut([3], [5]), torch.zeros(1, dtype=torch.bool)
    assert not torch.equal(net.lead(b), net.lead(b, no, no))
    other = w["train"].cut([9], [70])
    assert torch.equal(net.lead(b, no, no), net.lead(other, no, no))


def test_masks_hide_what_they_should():
    xy = torch.as_tensor(win.window(2)[1])
    g = torch.Generator().manual_seed(0)
    for share in (0.12, 0.5):
        h = hidden(draw_masks(xy, share, g))
        assert h.flatten(1).sum(1).unique().tolist() == [win.N_TOKENS - int(share * win.N_TOKENS)]
    assert h.all(3).all(2).any(1).sum() > 20                         # a whole time
    assert h.all(2).all(1).any(1).sum() > 20                         # a whole field


def test_questions():
    q = ref.questions()
    assert len(q) == 8
    for name, hide in q.items():
        assert ref.scored(hide).any() and not hide.all(), name
        assert not (ref.scored(hide) & ~hide).any()


def test_linear_reference_finds_a_linear_rule(w):
    """Moisture made from the pressure of the same place: the regression finds it, the same field cannot."""
    x = torch.randn(3500, 2, win.N_PLACES, win.N_GROUPS, win.N_VALUES) * win.used()
    x[..., 3, :16] = 0.5 * x[..., 1, :16] - 0.2 * x[..., 1, :16].roll(1, -1)
    pos = torch.full((win.N_TOKENS * win.N_VALUES,), -1)
    few = torch.zeros(2, win.N_PLACES, win.N_GROUPS, dtype=torch.bool)
    few[1, :, [1, 3]] = True
    index = ref.numbers(few)
    pos[index] = torch.arange(len(index))
    z, x = x[500:].flatten(1)[:, index], x[:500]                     # fitted on some draws, scored on others
    hide = ~few
    hide[1, :ref.CENTRAL, 3] = True
    m = ref.scored(hide)
    m[..., [0, 1, 2, 4, 5, 6, 7, 8]] = False
    m = m[..., None] & win.used()
    cov = z.T @ z / len(z)
    for kind, low, high in (("all fields", 0, 0.05), ("same field", 0.8, 1.5)):
        out = ref.Linear(cov, pos, hide, kind, ridges=(1e-3,), groups=[3])(x)[1e-3]
        assert low <= ((out - x) ** 2 * m).sum() / (x ** 2 * m).sum() < high, kind
    with pytest.raises(ValueError):
        ref.Linear(cov, pos, ref.questions()["hole"], "all fields")


def test_persistence_and_errors(w):
    x = w["valid"].cut([3], [5])["x"]
    q = ref.questions()
    e = ref.Errors()
    for name in ("next map", "hole"):
        e.add(name, "persistence", ref.persistence(x, q[name]), x, q[name])
    t = e.table()
    want = float(((x[0, 0, :16, 1, :16] - x[0, 1, :16, 1, :16]) ** 2).mean())
    assert t["next map"]["persistence"]["pressure"] == pytest.approx(want, rel=1e-4)
    assert t["hole"]["persistence"] == t["hole"]["usual value"]


def test_training_runs_and_reloads(w, tmp_path):
    net = MaskedModel(SMALL)
    log = train(net, w["train"], w["valid"], 2, 2, checks=1, path=tmp_path / "m.pt", every=48)
    again = MaskedModel.load(tmp_path / "m.pt")
    v = validation(again, w["valid"], w["valid"].usable[:1], every=48)
    assert set(v) == set(ref.questions()) and np.isfinite(list(v.values())).all() and len(log) == 1


def test_loss_falls_on_one_batch(w):
    torch.manual_seed(1)
    net = MaskedModel(SMALL)
    b = w["train"].draw(4)
    keep = draw_masks(b["xy"], 0.5)
    opt, first = torch.optim.Adam(net.parameters(), 3e-3), None
    for _ in range(25):
        loss = loss_of(net(b, keep), b["x"], hidden(keep), net.used)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.8 * first


def test_choice_of_the_ridge_looks_at_the_validation_only():
    t = {"valid": {"hole": {"persistence": {"wind": 1.0}, "same field 0.1": {"wind": 0.5}, "same field 0.3": {"wind": 0.6}}},
         "test2016": {"hole": {"persistence": {"wind": 1.1}, "same field 0.1": {"wind": 0.9}, "same field 0.3": {"wind": 0.2}}}}
    c = choose(t)
    assert c["test2016"]["hole"] == {"persistence": {"wind": 1.1}, "same field": {"wind": 0.9}}
    assert "0.900" in table(c)


@pytest.fixture(scope="module")
def tracks(w):
    """A storm seen on every map of the training split, which moves one degree east per map."""
    h = w["train"].time.astype(np.int64)
    n = len(h)
    return {"hour": h, "storm": np.zeros(n, int), "lon": 140.0 + np.arange(n), "lat": np.full(n, 18.0),
            "wind": np.full(n, 80.0), "tropical": np.ones(n, bool), "name": np.full(n, "ONE")}


def test_perfect_answers_give_a_perfect_score(w, tracks):
    """The answers of the windows, put back on maps and turned into detections, find the storm where it is."""
    lab = few.Labels(w["train"], tracks, 8, 0)

    class Perfect(few.StormHead):
        def forward(self, b):
            i = torch.as_tensor([int(np.nonzero(lab.t == t)[0][0]) for t in self.t])
            cells = w["train"].cells[self.c, : ref.CENTRAL]
            xy = lab.place[i[:, None], :, cells].transpose(1, 2)
            return torch.cat([(20.0 * (lab.there[i[:, None], cells] == 1) - 10)[:, None], xy], 1)
    net = Perfect(MaskedModel(SMALL), True)

    class Spy:                                                       # tells the network which windows it sees
        device = w["train"].device

        def cut(self, t, c):
            net.t, net.c = t.tolist(), c
    found = few.detections(few.outputs(net, Spy(), lab.t, batch=100))
    s = storms.score(found, tracks, few.hours_of(w["train"], lab.t))
    assert s["f1"] == 1 and s["position_error_km"] < 20


def test_storm_head_trains_only_what_it_should(w, tracks):
    torch.manual_seed(0)
    lab = few.Labels(w["train"], tracks, 8, 1)
    assert set(lab.learn) | set(lab.hold) == set(range(8)) and not set(lab.learn) & set(lab.hold)
    for frozen in (True, False):
        net = few.StormHead(MaskedModel(SMALL), frozen)
        before = {n: p.detach().clone() for n, p in net.named_parameters()}
        loss, _ = few.learn_windows(net, lab, batch=8)
        opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], 0.1)
        loss().backward()
        opt.step()
        changed = {n for n, p in net.named_parameters() if not torch.equal(p, before[n])}
        assert "head.1.weight" in changed
        assert ("body.read" in changed) is not frozen
        assert not any("decoder" in n for n in changed)


def test_whole_maps_hold_the_same_numbers(w):
    m = few.whole_maps(w["valid"], [4])
    x = w["valid"].cut([4], [100])["x"][0]
    c = int(w["valid"].cells[100, 3])
    assert m.shape == (1, 60, 49152)
    assert torch.equal(m[0, 30:32, c * 16: c * 16 + 16].flatten(), x[1, 3, 0])               # the wind now
    assert torch.equal(m[0, 5 + 5 * 2: 5 + 5 * 3, c * 16 + 7], x[0, 3, 4 + 2, :5])           # 500 hPa, 6 hours before


def test_coarse_means_keep_large_scales_and_remove_small_ones():
    lon, lat = (np.radians(a) for a in grid.lonlat(5))
    lo, la = (np.radians(a) for a in grid.lonlat(4))

    def big(a, b):
        return np.stack([np.sin(b) + np.cos(a) * np.cos(b), 3 + 0 * a])
    y = hk27.as_coarse(big(lon, lat))
    assert np.abs(y - big(lo, la)).max() < 0.03
    noise = np.random.default_rng(0).normal(size=(1, len(lon)))
    assert hk27.as_coarse(noise).std() < 0.45                        # four cells of level 5 alone would give 0.5
