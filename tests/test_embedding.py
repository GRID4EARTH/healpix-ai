"""The embedder on synthetic HEALPix maps (CPU)."""

import json

import numpy as np
import pytest
import torch

from healpix_ai.embedding import (EmbedConfig, HealpixEmbedder, TokenDataset, embed_shards, extract_tokens,
                                  write_shard)
from healpix_ai.embedding.model import CellIdEncoder, DateEncoder
from healpix_ai.embedding.ssl import SelfDistillation, random_mask, sinkhorn
from healpix_ai.embedding.tokens import _unit, children, date_features, token_offsets

torch.set_num_threads(4)
GROUPS = [{"name": "fine", "level": 13, "channels": ["a", "b"]}, {"name": "coarse", "level": 12, "channels": ["c"]}]
SMALL = dict(groups=GROUPS, token_level=10, image_level=7, holdout_level=5, holdout_every=4, dim=32, depth=2,
             heads=2, registers=1, prototypes=32, head_hidden=32, head_bottleneck=16, batch_size=8, epochs=2,
             warmup_epochs=1, num_workers=0, local_views=2)
REGION = 5 * 4 ** 3 + 17                      # a level-3 cell


def field(ids, level, shift=0.0):
    v, lon, lat = _unit(ids, level)
    return np.stack([np.sin(900 * lon + shift) * np.cos(700 * lat), np.cos(2500 * v[:, 2])]).astype(np.float32)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("tokens")
    c = EmbedConfig(**SMALL, data_root=str(root / "shards"), out_dir=str(root / "run"))
    images = children([REGION], 3, 7)[0][:96]
    for k, date in enumerate(("2021-03-02", "2024-12-31")):
        maps = {}
        for g in c.groups:
            ids = children(images, 7, g["level"]).ravel()
            maps[g["name"]] = (field(ids, g["level"], 0.05 * k)[:len(g["channels"])], ids)
        maps["fine"][0][:, :300] = np.nan
        lab = (np.arange(images.size * 64) // 32) % 3
        write_shard(root / "shards" / f"s{k}", maps, images, date, c, labels={"demo": lab})
    return c


def test_tokens_are_north_up_and_centred():
    level, tl = 14, 10
    tok = children([REGION], 3, tl)[0][5000:5004]
    dom = np.unique(children(np.arange(tok[0] // 256 - 1, tok[0] // 256 + 2), tl - 4, level).ravel())
    _, lon, lat = _unit(dom, level)
    y = extract_tokens(np.stack([lon, lat]), dom, level, tok, tl, mode="gauge")
    assert y.shape == (4, 2, 16, 16) and np.isfinite(y).all()
    assert (np.diff(y[:, 0], axis=2) > 0).all()        # longitude grows with the column
    assert (np.diff(y[:, 1], axis=1) < 0).all()        # latitude falls with the row
    _, lon0, lat0 = _unit(tok, tl)
    size = 2 * np.pi / np.sqrt(12) / 2 ** level        # about a cell, in radians
    assert np.abs(y.mean((2, 3)) - np.stack([lon0, lat0], 1)).max() < size


def test_tokens_holes_and_nested_mode():
    level, tl = 12, 10
    tok = children([REGION], 3, tl)[0][64:128]
    dom = children(tok, tl, level).ravel()
    x = np.ones((1, dom.size), np.float32)
    x[0, :8] = np.nan
    y = extract_tokens(x, dom, level, tok, tl)
    assert np.isnan(y[0]).any() and np.allclose(y[np.isfinite(y)], 1.0)      # holes do not leak into the values
    z = extract_tokens((dom - dom[0])[None].astype(np.float32), dom, level, tok, tl, mode="nested")
    assert np.array_equal(np.sort(z[3].ravel()), np.arange(48, 64))          # exactly the cells of the token
    with pytest.raises(ValueError, match="increasing"):
        extract_tokens(x, dom[::-1], level, tok, tl)


@pytest.mark.parametrize("lat", [0.0, 15.0, 48.0, 75.0])
@pytest.mark.parametrize("level", [13, 14])
def test_overlap_reads_all_the_ground(lat, level):
    from healpix_geo import nested
    im = np.asarray(nested.lonlat_to_healpix(np.array([5.0]), np.array([lat]), 8, ellipsoid="WGS84")).astype(np.int64)
    ring = np.unique(np.asarray(nested.kth_neighbourhood(im.astype(np.uint64), 8, 1)).astype(np.int64))
    dom, tok = children(ring[ring >= 0], 8, level).ravel(), children(ring[ring >= 0], 8, 10).ravel()
    inside = np.flatnonzero(dom // 4 ** (level - 8) == im[0])

    def unread(overlap):
        """Share of the cells of the image whose value changes no token (each cell has its own spike)."""
        rng = np.random.default_rng(0)
        x = np.zeros((1, dom.size), np.float32)
        y0 = extract_tokens(x, dom, level, tok, 10, overlap=overlap)
        lost = 0
        some = rng.choice(inside, 60, replace=False)
        for k in some:
            x[0, k] = 1
            lost += np.array_equal(extract_tokens(x, dom, level, tok, 10, overlap=overlap), y0)
            x[0, k] = 0
        return lost / len(some)
    assert unread(1.5) == 0


def test_overlap_is_a_centred_margin():
    tok = children([REGION], 3, 10)[0][5000:5010]
    dom = np.unique(children(np.arange(tok[0] // 256 - 1, tok[-1] // 256 + 2), 6, 14).ravel())
    x = field(dom, 14)
    a, b = extract_tokens(x, dom, 14, tok, 10), extract_tokens(x, dom, 14, tok, 10, overlap=1.5)
    assert a.shape[-1] == 16 and b.shape[-1] == 24
    assert np.allclose(b[..., 4:20, 4:20], a, equal_nan=True, atol=1e-6)
    with pytest.raises(ValueError, match="even number"):
        EmbedConfig(token_level=16, groups=[{"name": "g", "level": 17, "channels": ["a"]}])

def test_offsets_follow_the_hierarchy():
    xy = token_offsets([REGION * 4 ** 4], 7, 10)[0]
    assert xy.shape == (64, 2) and np.abs(xy.mean(0)).max() < 0.1
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + 9 * np.eye(64)
    assert 0.6 < d.min() < 1.2


def test_cell_id_encoder_is_lossless_and_truncates():
    torch.manual_seed(0)
    enc = CellIdEncoder(3, 32)
    ids = torch.arange(12 * 4 ** 3)
    e = enc(ids).detach()
    d = torch.cdist(e, e) + 1e3 * torch.eye(len(ids))
    assert d.min() > 1e-4                                                     # every id has its own code
    depth = torch.full_like(ids, 2)
    assert torch.allclose(enc(ids, depth), CellIdParent(enc, ids), atol=1e-6)
    assert torch.allclose(enc(ids, torch.zeros_like(ids)), enc.base(ids // 64))


def CellIdParent(enc, ids):
    """Code of the level-2 parent, written digit by digit."""
    p = ids // 4
    return enc.base(p // 16) + enc.digit(p // 4 % 4) + enc.digit(p % 4 + 4)


def test_dates():
    assert date_features("1970-01-01") == (0, 1) and date_features("2024-12-31") == (54, 366)
    enc = DateEncoder(8)
    y = torch.tensor([50, 50, 50])
    e = enc(y, torch.tensor([1, 365, 183]))
    assert (e[0] - e[1]).norm() < 0.1 * (e[0] - e[2]).norm()                  # 31 December is next to 1 January


def test_sinkhorn_and_masks():
    q = sinkhorn(0.1 * torch.randn(64, 16), 0.05, iters=20)
    assert torch.allclose(q.sum(1), torch.ones(64), atol=1e-4) and torch.allclose(q.sum(0), torch.full((16,), 4.0), atol=0.2)
    m = random_mask(200, 48, 0.5, (0.1, 0.5), "cpu")
    assert (m.view(200, 12, 4).float().std(-1) == 0).all()
    assert 0.3 < m.any(1).float().mean() < 0.7 and m.float().mean(1).max() <= 0.55


def ds_shape(ds):
    return tuple(ds[0]["fine"].shape), tuple(ds[0]["coarse"].shape)


def test_split_is_geographic(cfg):
    tr, va = TokenDataset(cfg, "train"), TokenDataset(cfg, "val")
    a, b = set(tr.image_ids // 16), set(va.image_ids // 16)
    assert ds_shape(tr) == ((64, 2, 12, 12), (64, 1, 6, 6)) and a and b and not a & b and len(tr) + len(va) == 192


def test_model_inputs(cfg):
    torch.manual_seed(0)
    ds = TokenDataset(cfg, "all")
    b = torch.utils.data.default_collate([ds[i] for i in (0, 5, 100)])
    net = HealpixEmbedder(cfg).eval()
    net.tokenizer.set_statistics(ds.statistics(32))
    img, tok = net.embed(b)
    assert img.shape == (3, 32) and tok.shape == (3, 64, 32) and torch.isfinite(tok).all()
    # the order of the tokens does not matter: positions come from the offsets
    p = torch.randperm(64)
    c = {**b, "fine": b["fine"][:, p], "coarse": b["coarse"][:, p], "xy": b["xy"][:, p]}
    img2, tok2 = net.embed(c)
    assert torch.allclose(img, img2, atol=1e-5) and torch.allclose(tok[:, p], tok2, atol=1e-5)
    # the cell id and the date are read, and can be left out
    assert not torch.allclose(img, net.embed(b, use_meta=False)[0], atol=1e-5)
    assert not torch.allclose(img, net.embed({**b, "doy": b["doy"] * 0 + 180})[0], atol=1e-6)
    x = net.tokenizer.normalise({n: b[n] for n in net.tokenizer.names})
    hid = net(x, b["xy"], b["image_id"], b["year"], b["doy"], cell_depth=torch.full((3,), -1),
              date_known=torch.zeros(3, dtype=torch.bool))[0]
    assert torch.allclose(hid, net(x, b["xy"])[0], atol=1e-6)


def test_objective(cfg):
    torch.manual_seed(0)
    ds = TokenDataset(cfg, "train")
    b = torch.utils.data.default_collate([ds[i] for i in range(8)])
    m = SelfDistillation(cfg, ds.statistics(32)).train()
    loss, logs = m(b, 0.05)
    loss.backward()
    assert torch.isfinite(loss) and set(logs) >= {"image", "token", "koleo"}
    none = [n for n, p in m.student.named_parameters() if p.grad is None]
    assert not none, none
    assert all(p.grad is None for p in m.teacher.parameters())
    # the teacher never reads the cell id or the date by default
    assert m._meta({k: b[k] for k in ("image_id", "year", "doy")}, cfg.teacher_meta) == {}
    w0, s = m.teacher["net"].mask_token.clone(), m.student["net"].mask_token
    with torch.no_grad():
        s += 1
    m.update_teacher(0.9)
    assert torch.allclose(m.teacher["net"].mask_token, w0 + 0.1, atol=1e-6)


def test_flat_images_are_drawn_less(cfg):
    from healpix_ai.embedding.data import FlatSampler
    s = FlatSampler(np.arange(100) < 40, 0.25, seed=3)
    a = list(s)
    s.epoch = 1
    b = list(s)
    assert len(s) == len(a) == len(set(a)) == 70 and {i for i in a if i >= 40} == set(range(40, 100))
    assert {i for i in a if i < 40} != {i for i in b if i < 40}              # other flat images at the next epoch
    s.epoch = 0
    assert list(s) == a                                                     # a resumed training sees the same images
    ds = TokenDataset(cfg, "all")
    stats = {n: {"std": [1.0] * c} for n, (c, _) in cfg.group_shapes().items()}
    c = ds.contrast(stats)
    k = 7
    x = ds[k]
    ref = np.mean([v[:, j, v.shape[-1] // 2, v.shape[-1] // 2].double().numpy()[np.isfinite(
        v[:, j, v.shape[-1] // 2, v.shape[-1] // 2].numpy())].std() for v in (x["fine"], x["coarse"]) for j in range(v.shape[1])])
    assert c.shape == (192,) and np.isclose(c[k], ref)


def test_reconstruction_target_is_the_clean_view(cfg):
    from healpix_ai.embedding.ssl import token_summary
    v = torch.randn(2, 5, 3, 4, 4)
    v[0, 0, 0, 0] = float("nan")
    v[1, 1, 2] = float("nan")
    s, known = token_summary({"g": v})
    assert s.shape == (2, 5, 6) and torch.isfinite(s).all() and not known[1, 1, 2] and known.sum() == 58
    assert torch.allclose(s[0, 0, 0], v[0, 0, 0, 1:].mean()) and torch.allclose(s[0, 1, 4], v[0, 1, 1].std(correction=0))
    torch.manual_seed(0)
    c = EmbedConfig(**{**cfg.__dict__, "recon_weight": 1.0, "epochs": 1})
    ds = TokenDataset(c, "train")
    b = torch.utils.data.default_collate([ds[i] for i in range(8)])
    m = SelfDistillation(c, ds.statistics(32)).train()
    opt = torch.optim.AdamW(m.student.parameters(), 3e-3)
    seen = []
    for _ in range(40):
        loss, logs = m(b, 0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen.append(float(logs["recon"]))
    assert m.student["recon"].weight.grad is not None and np.mean(seen[-5:]) < 0.7 * np.mean(seen[:3])


def test_context_features():
    from healpix_ai.embedding.evaluate import add_context
    s = torch.arange(32.0).view(1, 16, 2)
    c = add_context(s)
    assert c.shape == (1, 16, 6) and torch.equal(c[..., :2], s)
    assert torch.allclose(c[0, 5, 2:4], s[0, 4:8].mean(0)) and torch.allclose(c[0, 5, 4:], s[0].mean(0))


def test_train_resume_evaluate_export(cfg):
    from healpix_ai.embedding.evaluate import evaluate
    from healpix_ai.embedding.train import train
    half = EmbedConfig(**{**cfg.__dict__, "epochs": 2, "flat_keep": 0.5, "recon_weight": 1.0})
    train(half, max_steps=3)
    path = train(half)                                                       # resumes from last.pt
    log = [json.loads(s) for s in open(f"{cfg.out_dir}/train.jsonl")]
    assert log[-1]["epoch"] == 1 and log[-1]["step"] > 3 and np.isfinite(log[-1]["image"])
    r = evaluate(path, "demo", num_workers=0)
    assert r["image"]["retrieval"]["queries"] > 0 and 0 <= r["image"]["probe"]["accuracy"] <= 1
    assert {"probe", "probe_mlp", "probe_1000"} <= set(r["spectral+context"])
    net = HealpixEmbedder.load(path)
    out = list(embed_shards(net, cfg.data_root))
    assert len(out) == 2 and out[0]["tokens"].shape == (96 * 64, 32)
    assert np.array_equal(out[0]["token_ids"], np.sort(out[0]["token_ids"])) and out[1]["date"] == "2024-12-31"


def test_probe_1000_does_not_penalise_few_features():
    """Three classes along one feature: the middle one needs large weights, out of reach of a few gradient steps."""
    from healpix_ai.embedding.evaluate import probe
    x = torch.rand(40, 256, 1, generator=torch.Generator().manual_seed(0)) * 2 - 1
    y = ((x[..., 0] > -0.3).long() + (x[..., 0] > 0.3).long()).to(torch.uint8)
    region = np.repeat(np.arange(10), 4)
    assert probe(x, y, region, n_labels=1000)["accuracy"] > 0.95
    assert probe(x, y, region)["accuracy"] > 0.95


def test_seasons_and_stacked_dates(cfg):
    from healpix_ai.embedding.evaluate import evaluate, season, stack_dates
    day = [date_features(d)[1] for d in ("2026-01-05", "2026-02-28", "2026-03-01", "2026-06-01", "2026-09-01", "2026-12-01")]
    assert season(day).tolist() == [0, 0, 1, 2, 3, 0]
    tok = torch.arange(5.0)[:, None, None].expand(5, 2, 3)
    k, x = stack_dates(tok, None, np.array([7, 8, 9, 9, 7]), np.array([0, 0, 0, 1, 1]))
    assert k.tolist() == [0, 2] and x.shape == (2, 2, 6)
    assert x[0, 0].tolist() == [0, 0, 0, 4, 4, 4] and x[1, 0].tolist() == [2, 2, 2, 3, 3, 3]
    net = HealpixEmbedder(cfg)
    net.save(f"{cfg.out_dir}_s.pt")
    r = evaluate(f"{cfg.out_dir}_s.pt", "demo", num_workers=0, split="all", seasons=True, steps=20)      # March and December
    assert r["image"]["retrieval"]["queries"] == 192 and r["image"]["probe_dates"]["n_test"] > 0


def test_direct_conversion_from_utm(tmp_path):
    """A plane in UTM, on two overlapping tiles, comes back in the tokens."""
    pytest.importorskip("healpix_resample")
    zarr = pytest.importorskip("zarr")
    pyproj = pytest.importorskip("pyproj")
    from healpix_ai.embedding import sentinel2_utm as u
    assert u.tile_epsg("a/S2A_X_T30TXR_2.zarr") == 32630 and u.tile_epsg("S2A_X_T55HFA_2") == 32755
    c = EmbedConfig(groups=[{"name": "r10", "level": 20, "channels": ["b02"]}, {"name": "r20", "level": 19, "channels": ["b05"]}],
                    token_level=16, image_level=12, dim=32, heads=2)
    im = 11946 * 4 ** 5 + 511
    _, lon, lat = _unit([im], 12)
    lon, lat = np.degrees(lon), np.degrees(lat)
    lon = (lon + 180) % 360 - 180
    zone = int(lon[0] // 6) + 31
    to = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    e0, n0 = (float(np.round(v[0], -2)) for v in to.transform(lon, lat))

    def plane(e, n):
        return 0.3 + (e - e0) * 2e-5 + (n - n0) * 3e-5
    urls = []
    for k, off in enumerate((-2600.0, -400.0)):                    # neither tile holds the whole image
        f = tmp_path / f"S2A_X_T{zone:02d}UF{'AB'[k]}_1.zarr"
        g = zarr.open_group(str(f), mode="w")
        for res, px, b in (("r10m", 10.0, "b02"), ("r20m", 20.0, "b05")):
            x, y = e0 + off + px * (np.arange(3000 / px) + .5), n0 + 2500 - px * (np.arange(5000 / px) + .5)
            h = g.create_group(f"measurements/reflectance/{res}")
            for nm, v in (("x", x), ("y", y)):
                h.create_array(nm, data=v)
            dn = np.rint((plane(*np.meshgrid(x, y)) + 0.1) * 1e4).astype(np.uint16)
            a = h.create_array(b, data=dn, chunks=(128, 128))
            a.attrs.update({"scale_factor": 1e-4, "add_offset": -0.1})
        urls.append(str(f))
    maps = u.reflectances([u.Product(x) for x in urls], [im], c, workers=1)
    for grp in c.groups:
        v, ids = maps[grp["name"]]
        lo, la = u.lonlat(ids, grp["level"])
        want = plane(*to.transform(lo, la))
        assert np.isfinite(v).all() and np.abs(v[0] - want).max() < 5e-4
    write_shard(tmp_path / "s", maps, [im], "2026-01-05", c)
    assert np.isfinite(np.load(tmp_path / "s" / "tokens_r10.npy")).all()


def test_images_are_the_same_at_every_date():
    from healpix_ai.embedding import sentinel2_utm as u
    c = EmbedConfig(groups=[{"name": "r20", "level": 19, "channels": ["b05"]}], token_level=16, image_level=12)
    scl = np.full(4 ** 12, 4, np.uint8)
    a, n = u.draw_images(scl, 3, c, 48, 0.05, 0.1)
    cloudy = scl.reshape(1024, -1).copy()
    cloudy[a[:8] - 3 * 1024] = 9
    b, m = u.draw_images(cloudy.ravel(), 3, c, 48, 0.05, 0.1)
    assert n == 1024 and m == 1016 and len(b) == 48 and np.isin(b, a).sum() == 40


def test_crop_labels():
    pytest.importorskip("shapely")
    from healpix_ai.embedding.crops_fr import rasterize
    sq = lambda x, code: {"geometry": {"type": "Polygon", "coordinates": [[[x, 0], [x + 1, 0], [x + 1, 1], [x, 1], [x, 0]]]},
                          "properties": {"code_group": code}}
    v = rasterize([sq(0, "1"), sq(1, "19"), sq(2, "28")], np.array([0.5, 1.5, 2.5, 9.0]), np.full(4, 0.5))
    assert v.tolist() == [0, 5, 254, 254] and (rasterize([], np.zeros(2), np.zeros(2)) == 254).all()


def test_pairs_of_dates():
    from healpix_ai.embedding.data import FlatSampler, PairSampler
    ids = np.array([5, 7, 5, 9, 7, 5, 11, 7, 7, 13])                         # 3, 4, 1, 1 and 1 dates
    s = PairSampler(ids, seed=1)
    seen = []
    for s.epoch in range(20):
        i = np.array(list(s))
        assert len(s) == 10 and sorted(i) == list(range(10))
        p = ids[i].reshape(-1, 2)
        assert (p[:, 0] == p[:, 1]).sum() == 3                               # one pair of 5, two of 7
        seen.append(tuple(i))
    assert len(set(seen)) > 10                                               # other partners at the next epoch
    s.epoch = 3
    assert tuple(s) == seen[3]                                               # a resumed training sees the same pairs
    b = PairSampler(ids, base=FlatSampler(ids == 7, 0.5))
    assert len(b) == len(list(b)) == 8 and (ids[list(b)] == 7).sum() == 2


def test_prediction_of_the_other_date(cfg):
    torch.manual_seed(0)
    c = EmbedConfig(**{**cfg.__dict__, "cross_weight": 1.0, "cross_tokens": 8})
    ds = TokenDataset(c, "train")
    n = len(ds) // 2                                                         # the two dates hold the same images
    assert (ds.image_ids[:n] == ds.image_ids[n:]).all()
    b = torch.utils.data.default_collate([ds[i + k * n] for i in range(8, 12) for k in (0, 1)])
    stats = ds.statistics(32)
    m = SelfDistillation(c, stats).train()
    loss, logs = m(b, 0.05)
    loss.backward()
    assert torch.isfinite(loss) and logs["cross_image"] > 0 and logs["cross_token"] > 0
    none = [k for k, p in m.student.named_parameters() if p.grad is None]
    assert not none, none
    # images of different places are not asked to predict each other
    single = torch.utils.data.default_collate([ds[i] for i in range(8)])
    loss, logs = m(single, 0.05)
    assert torch.isfinite(loss) and logs["cross_image"] == 0 and logs["cross_token"] == 0
    # nor is a place without data at the other date, for its tokens
    hole = {k: v.clone() for k, v in b.items()}
    for g in ("fine", "coarse"):
        hole[g][:] = float("nan")
    assert m(hole, 0.05)[1]["cross_token"] == 0
    # the answer depends on the date that is asked for
    p, img, tok = m.student["cross"].eval(), torch.randn(2, 32), torch.randn(2, 64, 32)
    with torch.no_grad():
        for k in p.blocks:
            k.g1.fill_(1.0), k.g2.fill_(1.0)
        day = lambda d: (torch.tensor([2024, 2024]), torch.tensor([d, d]))
        a, z = (p(img, tok, b["xy"][:2], day(10), day(d))[1] for d in (20, 200))
    assert a.shape == tok.shape and not torch.allclose(a, z, atol=1e-4)
    with pytest.raises(ValueError):
        EmbedConfig(**{**c.__dict__, "batch_size": 7})


def test_the_other_date_is_learned(cfg):
    """The prediction beats a predictor that reads the images of other places."""
    torch.manual_seed(0)
    c = EmbedConfig(**{**cfg.__dict__, "cross_weight": 1.0, "cross_tokens": 16})
    ds = TokenDataset(c, "train")
    n = len(ds) // 2
    b = torch.utils.data.default_collate([ds[i + k * n] for i in range(0, 32) for k in (0, 1)])
    m = SelfDistillation(c, ds.statistics(32)).train()
    opt = torch.optim.AdamW(m.student.parameters(), 3e-3)
    for _ in range(60):
        loss, _ = m(b, 0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.update_teacher(0.95)
    m.eval()
    wrong = {k: v.clone() for k, v in b.items()}
    for g in ("fine", "coarse", "xy"):
        wrong[g][::2] = b[g][::2].roll(5, 0)
    with torch.no_grad():
        right, bad = (np.mean([float(m(v, 0.05)[1]["cross_token"]) for _ in range(8)]) for v in (b, wrong))
    assert right < bad


def test_train_with_pairs(cfg):
    from healpix_ai.embedding.train import train
    c = EmbedConfig(**{**cfg.__dict__, "cross_weight": 1.0, "flat_keep": 0.5, "out_dir": cfg.out_dir + "_pairs"})
    train(c, max_steps=3)
    net = HealpixEmbedder.load(train(c))
    log = [json.loads(s) for s in open(f"{c.out_dir}/train.jsonl")]
    assert log[-1]["epoch"] == 1 and np.isfinite(log[-1]["cross_token"])
    assert not [k for k in net.state_dict() if "cross" in k]                 # the predictor is not kept
