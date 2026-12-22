"""Is the embedder useful?  Checks on the regions held out of the training.

    python -m healpix_ai.embedding.evaluate runs/embed/embedder.pt --label worldcover

* ``retrieval``: an image finds the same cell at another date (needs shards of several dates);
* ``shortcut``: the same test with every pixel hidden: what the cell id and the date give alone;
* ``probe``: a linear classifier of the token labels, trained on one half of the held-out regions
  and tested on the other;
* references: the same scores for an untrained network and for the mean and standard deviation of
  each channel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import TokenDataset
from .model import HealpixEmbedder


def effective_rank(x) -> float:
    """Exponential of the entropy of the spectrum of the centred features."""
    s = torch.linalg.svdvals((x - x.mean(0)).float())
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


@torch.no_grad()
def embedding_health(net, batch) -> dict:
    was = net.training
    img, tok = net.eval().embed(batch, use_meta=False)
    net.train(was)
    t = tok[:, ::7].flatten(0, 1)[:4096]
    return {"rank_image": effective_rank(img), "rank_token": effective_rank(t)}


def spectral_features(batch, names):
    """Mean and standard deviation of every channel in each token: ``[B, T, 2 C]``."""
    f = []
    for n in names:
        x = batch[n].float()
        ok = torch.isfinite(x)
        k = ok.sum((-1, -2)).clamp_min(1)
        m = torch.where(ok, x, 0.0).sum((-1, -2)) / k
        s = (torch.where(ok, x - m[..., None, None], 0.0) ** 2).sum((-1, -2)) / k
        f += [m, s.sqrt()]
    return torch.cat(f, -1)


@torch.no_grad()
def collect(net, ds, how: str, batch_size=128, num_workers=4, label=None):
    """Image and token features of a dataset; ``how``: image | image+meta | meta | spectral."""
    img, tok, lab = [], [], []
    for b in DataLoader(ds, batch_size, num_workers=num_workers):
        b = {k: v.to(net.mask_token.device) for k, v in b.items()}
        if how == "spectral":
            t = spectral_features(b, net.tokenizer.names)
            i = torch.cat([t.mean(1), t.std(1)], -1)
        else:
            if how == "meta":
                for n in net.tokenizer.names:
                    b[n] = torch.full_like(b[n], float("nan"))
            with torch.autocast(b["xy"].device.type, dtype=torch.bfloat16, enabled=b["xy"].is_cuda):
                i, t = net.embed(b, use_meta=how != "image")
        img.append(i.float().cpu())
        if label:
            tok.append(t.float().cpu())
            lab.append(b["label_" + label].cpu())
    return torch.cat(img), torch.cat(tok) if tok else None, torch.cat(lab) if lab else None


def retrieval(img, image_ids, dates, device="cpu") -> dict:
    """Top-1 and top-5 rate of finding the same cell among all the images of another date."""
    x = F.normalize((img - img.mean(0)) / img.std(0).clamp_min(1e-6), dim=-1).to(device)
    ids = torch.as_tensor(image_ids, device=device)
    dates = np.asarray(dates)
    hit1 = hit5 = n = 0
    sizes = []
    for a in np.unique(dates):
        for b in np.unique(dates):
            if a == b:
                continue
            q, g = np.flatnonzero(dates == a), np.flatnonzero(dates == b)
            q = q[np.isin(image_ids[q], image_ids[g])]
            if q.size == 0 or g.size < 5:
                continue
            top = (x[q] @ x[g].T).topk(5, 1).indices
            ok = ids[g][top] == ids[q][:, None]
            hit1, hit5, n = hit1 + int(ok[:, 0].sum()), hit5 + int(ok.any(1).sum()), n + q.size
            sizes.append(g.size)
    return {"top1": hit1 / n, "top5": hit5 / n, "queries": n, "gallery": int(np.mean(sizes))} if n else {}


def linear_probe(tok, lab, region, *, steps=1500, max_tokens=200_000, seed=0, device="cpu") -> dict:
    """Overall accuracy and mean class recall; train and test on different regions."""
    g = torch.Generator().manual_seed(seed)
    T = lab.shape[1]
    # alternate the regions between train and test, in the order of their ids
    side = torch.as_tensor(np.unique(region, return_inverse=True)[1] % 2 == 0)[:, None].expand(-1, T).reshape(-1)
    y, x = lab.reshape(-1), tok.flatten(0, 1)

    def pick(m):
        i = torch.nonzero(m & (y != 255))[:, 0]
        return i[torch.randperm(len(i), generator=g)[:max_tokens]]

    a, b = pick(side), pick(~side)
    if len(a) < 100 or len(b) < 100:
        return {}
    cls = torch.unique(y[a])
    b = b[torch.isin(y[b], cls)]
    mu, sd = x[a].mean(0), x[a].std(0).clamp_min(1e-6)
    xa, xb = ((x[a] - mu) / sd).to(device), ((x[b] - mu) / sd).to(device)
    ya, yb = torch.searchsorted(cls, y[a]).to(device), torch.searchsorted(cls, y[b]).to(device)
    lin = torch.nn.Linear(xa.shape[1], len(cls), device=device)
    torch.nn.init.zeros_(lin.weight)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-3)
    with torch.enable_grad():
        for k in range(steps):
            i = torch.randint(len(xa), (4096,), device=device)
            for q in opt.param_groups:
                q["lr"] = 3e-3 * (1 - k / steps)
            opt.zero_grad()
            F.cross_entropy(lin(xa[i]), ya[i]).backward()
            opt.step()
    p = lin(xb).argmax(1)
    rec = [float((p[yb == c] == c).float().mean()) for c in range(len(cls)) if (yb == c).sum() >= 50]
    return {"accuracy": float((p == yb).float().mean()), "mean_recall": float(np.mean(rec)),
            "majority": float(torch.bincount(yb).max() / len(yb)), "classes": len(rec), "n_test": len(yb)}


def evaluate(path, label: str | None = None, data_root: str | None = None, num_workers: int = 4,
             split: str = "val") -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = HealpixEmbedder.load(path, dev)
    if data_root:
        net.cfg.data_root = data_root
    cfg = net.cfg
    ds = TokenDataset(cfg, split, labels=(label,) if label else ())
    dates = np.array([y * 1000 + d for y, d in ds.dates])[ds.index[:, 0]]
    region = ds.image_ids // 4 ** max(cfg.image_level - cfg.holdout_level, 0)
    torch.manual_seed(1)
    blank = HealpixEmbedder(cfg).to(dev).eval()
    blank.tokenizer.load_state_dict({**blank.tokenizer.state_dict(), **{
        k: v for k, v in net.tokenizer.state_dict().items() if k.startswith(("mean_", "std_"))}})
    res = {"images": len(ds), "regions": int(np.unique(region).size)}
    for name, model, how in (("image", net, "image"), ("image+meta", net, "image+meta"), ("shortcut", net, "meta"),
                             ("untrained", blank, "image"), ("spectral", net, "spectral")):
        lab_ = label if name != "shortcut" else None
        img, tok, lab = collect(model, ds, how, num_workers=num_workers, label=lab_)
        r = {"retrieval": retrieval(img, ds.image_ids, dates, dev), "rank_image": effective_rank(img)}
        if lab_:
            r["probe"] = linear_probe(tok, lab, region, device=dev)
        res[name] = r
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("embedder")
    p.add_argument("--label")
    p.add_argument("--data-root")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    r = evaluate(a.embedder, a.label, a.data_root, a.workers)
    Path(a.embedder).with_name("evaluation.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
