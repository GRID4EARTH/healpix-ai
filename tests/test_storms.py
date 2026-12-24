"""Divergence and curl, the tracks and their scores, and the fast convolutions.  No download."""

import numpy as np
import pytest
import torch
from healpix_analyse import HealPixConv, HealPixConvTranspose

from healpix_ai import grid
from healpix_ai.models.blocks import ResBlock
from healpix_ai.tutorials import resnet, storms
from healpix_ai.tutorials.fast import speed_up

LEVEL = 4
R = storms.KM * 1e3


@pytest.fixture(scope="module")
def flows():
    """Divergence and curl of known flows, and what they must be: ``(name, div, curl, true div, true curl)``."""
    from healpix_geo import nested
    lon, lat = (np.radians(np.asarray(a)) for a in nested.healpix_to_lonlat(grid.cell_ids(LEVEL), LEVEL, ellipsoid="sphere"))
    k, zero = 1e-5, np.zeros(len(lon))
    cases = {"rotation": (k * R * np.cos(lat), zero, zero, 2 * k * np.sin(lat)),
             "outflow": (zero, k * R * np.cos(lat), -2 * k * np.sin(lat), zero),
             # the gradient of cos(lat) cos(lon)
             "outflow of a point of the equator": (-k * R * np.sin(lon), -k * R * np.sin(lat) * np.cos(lon), -2 * k * np.cos(lat) * np.cos(lon), zero)}
    div, curl = storms.DivergenceCurl(LEVEL)(*(np.stack([c[i] for c in cases.values()]) for i in (0, 1)))
    return [(n, div[i], curl[i], c[2], c[3]) for i, (n, c) in enumerate(cases.items())]


def test_divergence_and_curl_of_known_flows(flows):
    """Signs, order and units.  1e-5 s-1 is the size of the flows; without iterations the rings near
    the poles are not integrated exactly, hence the tolerance."""
    for name, div, curl, true_div, true_curl in flows:
        for got, want in ((div, true_div), (curl, true_curl)):
            assert np.sqrt(((got - want) ** 2).mean()) < 0.15e-5, name


def test_divergence_and_curl_agree_with_the_library():
    pytest.importorskip("spherical")
    pytest.importorskip("quaternionic")
    from healpix_analyse import HEALPixSHT
    u, v = np.random.default_rng(0).normal(size=(2, 1, 12 * 4 ** LEVEL)).astype(np.float32)
    sht = HEALPixSHT(LEVEL, lmax=2 * 2 ** LEVEL)
    want = sht.uv_to_curl_div(torch.as_tensor(u), torch.as_tensor(v), nest=True)              # (divergence, curl)
    for a, b in zip(storms.DivergenceCurl(LEVEL)(u, v), want):
        b = b.numpy()
        assert np.abs(a - b).max() < 1e-3 * np.abs(b).max()


def moving(n, lon, lat, dlon, dlat):
    t = np.arange(n)
    return (lon + dlon * t) % 360, lat + dlat * t


def as_tracks(paths, hours, wind=100.0):
    rows = [(h, s, lo, la, wind, True, str(s)) for s, (lon, lat) in enumerate(paths) for h, lo, la in zip(hours, lon, lat)]
    return dict(zip(("hour", "storm", "lon", "lat", "wind", "tropical", "name"), (np.array(a) for a in zip(*rows))))


def test_link_follows_two_storms_through_a_gap_and_the_date_line():
    hours = 6 * np.arange(12)
    paths = [moving(12, 175, 15, 1.5, 0.5), moving(12, 172, 22, 2.0, 0.0)]
    det = [(np.array([p[0][t] for p in paths]), np.array([p[1][t] for p in paths]), np.ones(2)) for t in range(12)]
    det[5] = tuple(a[1:] for a in det[5])                                                      # the first one is missed once
    det[8] = (np.append(det[8][0], 40.0), np.append(det[8][1], -10.0), np.ones(3))             # a false alarm, alone
    ids = storms.link(det)
    assert ids[8][2] == -1 and len({i for q in ids for i in q if i >= 0}) == 2
    s = storms.score(det, as_tracks(paths, hours), hours, ids)
    assert s["switches_per_storm"] == 0 and s["false_alarms"] == 0
    assert s["detected"] == pytest.approx(23 / 24) and s["followed"] == pytest.approx((11 / 12 + 1) / 2)
    alone = storms.score(det, as_tracks(paths, hours), hours)
    assert alone["false_alarms"] == pytest.approx(1 / 24)


def test_score_ignores_what_is_not_a_tropical_storm_any_more():
    hours = 6 * np.arange(4)
    path = moving(4, 300, 30, 1, 1)
    tracks = as_tracks([path], hours)
    tracks["tropical"][2:] = False
    det = [(path[0][[t]], path[1][[t]] + 1.0, np.ones(1)) for t in range(4)]
    s = storms.score(det, tracks, hours)
    assert s["storm_points"] == 2 and s["detected"] == 1 and s["false_alarms"] == 0
    assert s["position_error_km"] == pytest.approx(111, abs=1)


def test_answers_are_read_back_by_detect():
    """A network that gives the exact answers must put the storms at their exact places."""
    hours, x, tracks = storms.fake("train")
    there, place = resnet.answers(tracks, hours)

    class Exact(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.cat([torch.as_tensor(np.where(there == 1, 5.0, -9.0)[:, None]), torch.as_tensor(place)], 1).float()
    s = storms.score(resnet.detect(Exact(), x), tracks, hours)
    assert s["f1"] == 1 and s["position_error_km"] < 2
    s = storms.score(resnet.detect_maxima(x, low=10.0, smooth=1), tracks, hours)
    assert s["f1"] > 0.95 and s["position_error_km"] < 60


@pytest.mark.parametrize("make", [lambda: HealPixConv(2, 3, 5, kernel_sz=3), lambda: HealPixConvTranspose(2, 3, 5, kernel_sz=3), lambda: ResBlock(2, 3)],
                         ids=["conv", "transpose", "block"])
def test_fast_convolutions_give_the_same_result(make):
    torch.manual_seed(0)
    net, out = make(), []
    x = torch.randn(2, 3, 48 if isinstance(net, HealPixConvTranspose) else 192)
    for fast in (False, True):
        if fast:
            speed_up(net, force=True)
        net.zero_grad()
        y = net(x.requires_grad_(True))
        g, = torch.autograd.grad(y.sin().sum(), x, retain_graph=True)
        y.sin().sum().backward()
        out.append([y.detach(), g, *(p.grad.clone() for p in net.parameters())])
    for a, b in zip(*out):
        assert torch.allclose(a, b, atol=2e-5, rtol=1e-4)
