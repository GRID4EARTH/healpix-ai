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
GROUPS = [{"name": "fine", "level": 12, "channels": ["a", "b"]}, {"name": "coarse", "level": 11, "channels": ["c"]}]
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


@pytest.mark.parametrize("lat", [2.0, 48.0, 75.0])
def test_overlap_reads_all_the_ground(lat):
    from healpix_geo import nested
    im = np.asarray(nested.lonlat_to_healpix(np.array([5.0]), np.array([lat]), 7, ellipsoid="WGS84")).astype(np.int64)
    ring = np.unique(np.asarray(nested.kth_neighbourhood(im.astype(np.uint64), 7, 1)).astype(np.int64))
    dom, tok = children(ring, 7, 14).ravel(), children(ring, 7, 10).ravel()
    lost = {}
    for overlap in (1, 2):
        # a cell that no token reads has a zero gradient
        from healpix_analyse import HealPixPatches
        op = HealPixPatches(14, 16 * overlap, cell_ids=dom, centre_ids=tok, centres=10, ellipsoid="WGS84",
                            backend="torch", device="cpu")
        x = torch.zeros(1, 1, dom.size, requires_grad=True)
        op(x).sum().backward()
        lost[overlap] = float((x.grad[0, 0][torch.as_tensor(dom // 4 ** 7 == im[0])] < 1e-6).float().mean())
    assert lost[2] == 0 and 0 < lost[1] < 0.15
    y = extract_tokens(np.ones((1, dom.size), np.float32), dom, 14, children(im, 7, 10).ravel(), 10, overlap=2)
    assert y.shape[-1] == 32 and np.allclose(y, 1.0)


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


def test_split_is_geographic(cfg):
    tr, va = TokenDataset(cfg, "train"), TokenDataset(cfg, "val")
    a, b = set(tr.image_ids // 16), set(va.image_ids // 16)
    assert a and b and not a & b and len(tr) + len(va) == 192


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


def test_train_resume_evaluate_export(cfg):
    from healpix_ai.embedding.evaluate import evaluate
    from healpix_ai.embedding.train import train
    half = EmbedConfig(**{**cfg.__dict__, "epochs": 2})
    train(half, max_steps=3)
    path = train(half)                                                       # resumes from last.pt
    log = [json.loads(s) for s in open(f"{cfg.out_dir}/train.jsonl")]
    assert log[-1]["epoch"] == 1 and log[-1]["step"] > 3 and np.isfinite(log[-1]["image"])
    r = evaluate(path, "demo", num_workers=0)
    assert r["image"]["retrieval"]["queries"] > 0 and 0 <= r["image"]["probe"]["accuracy"] <= 1
    net = HealpixEmbedder.load(path)
    out = list(embed_shards(net, cfg.data_root))
    assert len(out) == 2 and out[0]["tokens"].shape == (96 * 64, 32)
    assert np.array_equal(out[0]["token_ids"], np.sort(out[0]["token_ids"])) and out[1]["date"] == "2024-12-31"
