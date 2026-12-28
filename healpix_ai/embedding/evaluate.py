"""Is the embedder useful?  Checks on the regions held out of the training.

    python -m healpix_ai.embedding.evaluate runs/embed/embedder.pt --label worldcover

* ``retrieval``: an image finds the same cell at another date (needs shards of several dates);
* ``shortcut``: the same test with every pixel hidden: what the cell id and the date give alone;
  ``top1_contrast`` leaves out the flat images (open sea), where there is nothing to recognise;
* ``probe``, ``probe_mlp``: a linear classifier and a small network on the token labels; each half
  of the held-out regions is tested with a classifier trained on the other half;
* ``probe_1000``: the linear classifier with 1000 labelled tokens only, mean of 6 draws;
* references: the same scores for an untrained network, for the mean and standard deviation of each
  channel (``spectral``), and for these with their means over 4, 16, 64... tokens around
  (``spectral+context``), the one to beat.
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


def add_context(s):
    """Token features and their means over the 4, 16, 64... tokens of the same parent cells."""
    B, T, C = s.shape
    out, n = [s], 4
    while n <= T:
        out.append(s.view(B, T // n, n, C).mean(2).repeat_interleave(n, 1))
        n *= 4
    return torch.cat(out, -1)


@torch.no_grad()
def collect(net, ds, how: str, batch_size=128, num_workers=4, label=None):
    """Image and token features of a dataset; ``how``: image | image+meta | meta | spectral | spectral+context."""
    img, tok, lab = [], [], []
    for b in DataLoader(ds, batch_size, num_workers=num_workers):
        b = {k: v.to(net.mask_token.device) for k, v in b.items()}
        if how.startswith("spectral"):
            t = spectral_features(b, net.tokenizer.names)
            t = add_context(t) if how.endswith("context") else t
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


def retrieval(img, image_ids, dates, device="cpu", flat=None) -> dict:
    """Top-1 and top-5 rate of finding the same cell among all the images of another date."""
    flat = np.zeros(len(image_ids), bool) if flat is None else np.asarray(flat)
    hitc = nc = 0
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
            hitc, nc = hitc + int(ok[:, 0].cpu().numpy()[~flat[q]].sum()), nc + int((~flat[q]).sum())
    return {"top1": hit1 / n, "top5": hit5 / n, "queries": n, "gallery": int(np.mean(sizes)),
            "top1_contrast": hitc / nc if nc else None, "queries_contrast": nc} if n else {}


def fit_logistic(x, y, n_classes, group, penalties=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1), max_select=20_000):
    """Logistic regression run to convergence: returns the function ``features -> scores``.

    A fixed number of gradient steps favours wide features: with few of them the weights have no time
    to grow.  The L2 penalty is chosen on a fifth of the groups (regions), then all the rows are used.
    A random fifth of the rows would share its regions with the others and ask for too little penalty."""
    def fit(x, y, l2):
        w = torch.zeros(x.shape[1] + 1, n_classes, device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, history_size=10, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            v = F.cross_entropy(x @ w[1:] + w[0], y) + l2 * (w[1:] ** 2).sum()
            v.backward()
            return v
        opt.step(loss)
        w = w.detach()
        return lambda q: q @ w[1:] + w[0]
    g = torch.unique(group[:max_select], return_inverse=True)[1].to(x.device)
    test = g % 5 == 0
    if bool(test.all()):
        return fit(x, y, 1e-2)
    a, b = x[:max_select], y[:max_select]
    score = [float((fit(a[~test], b[~test], q)(a[test]).argmax(1) == b[test]).float().mean()) for q in penalties]
    return fit(x, y, penalties[int(np.argmax(score))])


def probe(tok, lab, region, *, hidden=0, n_labels=None, draws=1, steps=1500, max_tokens=200_000, seed=0,
          device="cpu") -> dict:
    """Accuracy and mean class recall of a classifier (``hidden``: width of its hidden layer, 0 for linear).

    The regions are split in two halves, each tested with a classifier trained on the other one.
    ``steps``: length of the training of the small network; the linear classifier runs to convergence."""
    T, x, y = lab.shape[1], tok.flatten(0, 1), lab.reshape(-1)
    group = torch.as_tensor(np.unique(region, return_inverse=True)[1])[:, None].expand(-1, T).reshape(-1)
    side = group % 2 == 0
    K = 256
    acc, conf = [], torch.zeros(K, K, dtype=torch.int64)
    for draw in range(draws):
        for fold in (0, 1):
            g = torch.Generator().manual_seed(1000 * seed + 10 * draw + fold)

            def pick(m, n):
                i = torch.nonzero(m & (y != 255))[:, 0]
                return i[torch.randperm(len(i), generator=g)[:n]]
            s = side if fold == 0 else ~side
            pool, b = pick(s, max_tokens), pick(~s, max_tokens)
            if len(pool) < 100 or len(b) < 100:
                return {}
            mu, sd = x[pool].float().mean(0), x[pool].float().std(0).clamp_min(1e-6)
            a = pool[:n_labels] if n_labels else pool
            cls = torch.unique(y[a])
            xa, ya = ((x[a].float() - mu) / sd).to(device), torch.searchsorted(cls, y[a]).to(device)
            with torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []), torch.enable_grad():
                torch.manual_seed(1000 * seed + 10 * draw + fold)
                d, k_ = x.shape[1], len(cls)
                if not hidden:
                    net = fit_logistic(xa, ya, k_, group[a])
                else:
                    net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.GELU(),
                                              torch.nn.Linear(hidden, k_)).to(device)
                    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.1 if n_labels else 1e-3)
                    for k in range(steps):
                        i = torch.randint(len(xa), (min(4096, 4 * len(xa)),), device=device)
                        opt.param_groups[0]["lr"] = 3e-3 * (1 - k / steps)
                        opt.zero_grad()
                        F.cross_entropy(net(xa[i]), ya[i]).backward()
                        opt.step()
            with torch.no_grad():
                p = cls[net(((x[b].float() - mu) / sd).to(device)).argmax(1).cpu()]
            acc.append(float((p == y[b]).float().mean()))
            conf += torch.bincount(y[b].long() * K + p.long(), minlength=K * K).view(K, K)
    n = conf.sum(1)
    ok = n >= 50
    return {"accuracy": float(conf.trace() / conf.sum()), "mean_recall": float((conf.diagonal()[ok] / n[ok]).mean()),
            "majority": float(n.max() / n.sum()), "classes": int(ok.sum()), "n_test": int(n.sum()),
            "accuracy_range": [min(acc), max(acc)]}


def season(days) -> np.ndarray:
    """0 to 3 from the day of the year: December to February, March to May, June to August, September to November."""
    return np.searchsorted([60, 152, 244, 335], np.asarray(days), side="right") % 4


def stack_dates(tok, lab, image_ids, group):
    """Token features of the same image in every ``group`` (season), side by side: ``(rows, features)``.

    Only the images seen in all the groups are kept; ``rows`` are their positions in the first one."""
    where = [dict(zip(image_ids[group == g].tolist(), np.flatnonzero(group == g).tolist())) for g in np.unique(group)]
    ids = sorted(set.intersection(*(set(w) for w in where)))
    rows = [np.array([w[i] for i in ids], np.int64) for w in where]
    return rows[0], torch.cat([tok[r] for r in rows], -1) if ids else tok[:0]


def evaluate(path, label: str | None = None, data_root: str | None = None, num_workers: int = 4,
             split: str = "val", seasons: bool = False, steps: int = 1500) -> dict:
    """``seasons``: the dates of one season count as one, for shards where every cell has its own dates.
    ``retrieval`` then looks for a place in another season, and ``probe_dates`` reads the label from
    all the seasons of a place together.  ``steps``: length of the training of the classifiers."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = HealpixEmbedder.load(path, dev)
    if data_root:
        net.cfg.data_root = data_root
    cfg = net.cfg
    ds = TokenDataset(cfg, split, labels=(label,) if label else ())
    dates = np.array([y * 1000 + d for y, d in ds.dates])[ds.index[:, 0]]
    if seasons:
        dates = season(dates % 1000)
    region = ds.image_ids // 4 ** max(cfg.image_level - cfg.holdout_level, 0)
    stats = {n: {"std": getattr(net.tokenizer, "std_" + n).cpu().numpy()} for n in net.tokenizer.names}
    flat = ds.contrast(stats) < cfg.flat_threshold
    torch.manual_seed(1)
    blank = HealpixEmbedder(cfg).to(dev).eval()
    blank.tokenizer.load_state_dict({**blank.tokenizer.state_dict(), **{
        k: v for k, v in net.tokenizer.state_dict().items() if k.startswith(("mean_", "std_"))}})
    res = {"images": len(ds), "regions": int(np.unique(region).size), "flat": int(flat.sum())}
    for name, model, how in (("image", net, "image"), ("image+meta", net, "image+meta"), ("shortcut", net, "meta"),
                             ("untrained", blank, "image"), ("spectral", net, "spectral"),
                             ("spectral+context", net, "spectral+context")):
        lab_ = label if name != "shortcut" else None
        img, tok, lab = collect(model, ds, how, num_workers=num_workers, label=lab_)
        r = {"retrieval": retrieval(img, ds.image_ids, dates, dev, flat), "rank_image": effective_rank(img)}
        if lab_:
            r["probe"] = probe(tok, lab, region, steps=steps, device=dev)
            r["probe_mlp"] = probe(tok, lab, region, hidden=256, steps=steps, device=dev)
            r["probe_1000"] = probe(tok, lab, region, n_labels=1000, draws=3, steps=steps, device=dev)
            if seasons:
                k, x = stack_dates(tok, lab, ds.image_ids, dates)
                r["probe_dates"] = probe(x, lab[k], region[k], hidden=256, steps=steps, device=dev) if len(k) else {}
                # the same images with one season, to compare
                for g in np.unique(dates):
                    m = np.flatnonzero((dates == g) & np.isin(ds.image_ids, ds.image_ids[k]))
                    r[f"probe_season{g}"] = probe(tok[m], lab[m], region[m], hidden=256, steps=steps, device=dev) if len(k) else {}
        res[name] = r
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("embedder")
    p.add_argument("--label")
    p.add_argument("--data-root")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--split", default="val", choices=("val", "train", "all"))
    p.add_argument("--seasons", action="store_true", help="one group per season instead of one per date")
    p.add_argument("--out", default="evaluation.json", help="file written next to the embedder")
    a = p.parse_args(argv)
    r = evaluate(a.embedder, a.label, a.data_root, a.workers, a.split, a.seasons)
    Path(a.embedder).with_name(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
