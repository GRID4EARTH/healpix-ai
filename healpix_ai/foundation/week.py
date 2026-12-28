"""What one week is worth, what the model does with the place and the date, and maps to look at.

    python -m healpix_ai.foundation.week week  --weights runs/foundation/masked_0.pt --out runs/foundation
    python -m healpix_ai.foundation.week blind --weights runs/foundation/masked_0.pt --out runs/foundation
    python -m healpix_ai.foundation.week scene --weights runs/foundation/masked_0.pt --out runs/foundation

``week`` trains a small model on 1 to 4 September 2024 only, 16 maps, chooses its weights on the 5th, skips
the 6th and scores the 7th.  The linear references are fitted on the same 16 maps, and also on the twelve
training years.  The usual values of the season are those of the training years for everybody: a week cannot give them.
``blind`` asks the questions again without telling the model the cell, or the date.
``scene`` keeps the maps of one instant, with what the model and the best linear reference make of them.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from . import references as ref, windows as win
from .evaluate import KINDS, choose, linear_errors, model_errors
from .model import Config, MaskedModel
from .train import answer, prepare, train

SMALL = dict(dim=128, depth=4, heads=4, decoder_dim=96, decoder_depth=2, decoder_heads=3)
DAYS = {"learn": (1, 4), "choose": (5, 5), "test": (7, 7)}
FEW = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)                       # ridges for a covariance made with 16 maps
SCENE = np.datetime64("2024-09-05T12", "h")
ASKED = ("hole", "no wind")


def days(w: win.Windows, first: int, last: int) -> win.Windows:
    """The same maps, but only the times whose two maps are both in these days of the month."""
    day = (w.time.astype("datetime64[D]") - w.time.astype("datetime64[M]")).astype(int) + 1
    k = w.usable.cpu().numpy()
    out = copy.copy(w)
    out.usable = w.usable[torch.as_tensor((day[k - 1] >= first) & (day[k] <= last), device=w.device)]
    return out


def thin(w: win.Windows, every: int) -> win.Windows:
    """The same maps, one usable time in ``every``."""
    out = copy.copy(w)
    out.usable = w.usable[::every]
    return out


def long_linear(w: dict, test: win.Windows, every: int = 3) -> dict:
    """The linear references of the training years on ``test``, all its times; ``every`` thins only the
    validation years, which choose the ridges."""
    sets = {"valid": thin(w["valid"], every), "test": test}
    return choose({s: e.table() for s, e in linear_errors(ref.Covariance(w["train"]), sets).items()})["test"]


def same_maps(*tables: dict) -> None:
    """Methods can share a table only if they are scored on the same maps: the usual value must have the same error."""
    for q, v in tables[0].items():
        for t in tables[1:]:
            for g, x in v["usual value"].items():
                if not np.isclose(t[q]["usual value"][g], x, rtol=1e-3):
                    raise ValueError(f"{q}, {g}: the methods are not scored on the same maps")


def week(w: dict, net, steps: int, out: Path, every: int = 3) -> dict:
    part = {k: days(w["hk27"], *d) for k, d in DAYS.items()}
    test = {"choose": part["choose"], "test": part["test"]}
    small = MaskedModel(Config(**SMALL)).to(w["hk27"].device)
    log = train(small, part["learn"], part["choose"], steps, path=out / "week_only.pt")
    small = MaskedModel.load(out / "week_only.pt", w["hk27"].device)
    few = choose({s: e.table() for s, e in linear_errors(ref.Covariance(part["learn"]), test, ridges=FEW).items()}, "choose")["test"]
    many = long_linear(w, part["test"], every)
    same_maps(many, few)
    res = {q: dict(v) for q, v in many.items()}
    for q in res:
        res[q].update({f"{k}, week only": few[q][k] for k in KINDS if k in few[q]})
    for name, m in (("masked model", net), ("masked model, week only", small)):
        found = model_errors(m, part["test"], 1, name).table()
        same_maps(many, found)
        for q, v in found.items():
            res[q][name] = v[name]
    return {"test": res, "log": log}


def blind(w: dict, net, every: int = 3) -> dict:
    out = {}
    for s, x in w.items():
        t = {}
        for name, know in (("all known", (True, True)), ("cell unknown", (False, True)), ("date unknown", (True, False)),
                           ("both unknown", (False, False))):
            for q, v in model_errors(net, x, every, name, know).table().items():
                t.setdefault(q, {}).update(v)
        out[s] = t
    return out


def fields(norm: win.Normaliser, time, x) -> dict:
    """``x [3072, G, V]`` -> the surface fields in physical units, ``[49152]`` each."""
    out = {}
    for g, names in enumerate(win.SURFACE_GROUPS.values()):
        for k, n in enumerate(names):
            v = np.asarray(x[:, g, k * win.PIXELS: (k + 1) * win.PIXELS], np.float32).reshape(1, -1)
            out[n] = (v * norm.size[n] + np.tensordot(win.terms(np.array([time])), norm.usual[n], 1))[0]
    return out


def scene(w: dict, net, norm, time=SCENE, every: int = 6) -> dict:
    """Truth, model and linear reference for the questions ``ASKED``; every window fills its 16 central cells."""
    x = w["hk27"]
    t = torch.as_tensor([int(np.nonzero(x.time == time)[0][0])], device=x.device)
    if t.item() not in x.usable.tolist():
        raise ValueError(f"no map 6 hours before {time}")
    cov, asked, res = ref.Covariance(w["train"]), ref.questions(), {}
    tables = linear_errors(cov, {"valid": w["valid"]}, every, only=ASKED)["valid"].table()
    centres = torch.arange(ref.N_WINDOWS, device=x.device)
    b = x.cut(t.expand(len(centres)), centres)

    def flat(y):
        return y[:, 1, : ref.CENTRAL].flatten(0, 1).float().cpu().numpy()
    res["truth"] = fields(norm, time, flat(b["x"]))
    guess = {q: torch.zeros_like(b["x"]) for q in ASKED}
    for ring in cov.rings:
        c, here = cov(ring).double(), torch.as_tensor(np.nonzero(cov.ring == ring)[0], device=x.device)
        for q in ASKED:
            rule = ref.Linear(c, cov.position, asked[q], "all fields")
            y = rule(b["x"][here])
            for g, name in enumerate(win.GROUPS):
                if name in tables[q]["usual value"]:
                    best = min(rule.ridges, key=lambda r: tables[q][f"all fields {r}"][name])
                    guess[q][here, :, :, g] = y[best][:, :, :, g]
    for q in ASKED:
        res[f"{q}, linear"] = fields(norm, time, flat(guess[q]))
        res[f"{q}, model"] = fields(norm, time, flat(torch.cat([o for o, _ in answer(net, x, t, asked[q])])))
    return {f"{k}/{n}": v for k, d in res.items() for n, v in d.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("week", "blind", "scene"))
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="runs/foundation")
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    torch.manual_seed(0)
    dev, out = torch.device("cuda" if torch.cuda.is_available() else "cpu"), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = ("test2016", "test2021", "hk27") if a.what == "blind" else ("train", "valid", "hk27")
    norm, w = prepare(dev, splits=splits)
    net = MaskedModel.load(a.weights, dev)
    if a.what == "scene":
        np.savez(out / "scene.npz", time=str(SCENE), **scene(w, net, norm))
        return
    res = week(w, net, a.steps, out) if a.what == "week" else blind(w, net)
    (out / f"{a.what}.json").write_text(json.dumps(res, indent=1) + "\n")
    for s, t in ({"test": res["test"]} if a.what == "week" else res).items():
        methods = list(dict.fromkeys(m for q in t.values() for m in q))
        print("\n".join([f"| {s} | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)] + [
            f"| {q} | " + " | ".join(f"{np.mean(list(v[m].values())):.3f}" if m in v else "" for m in methods) + " |" for q, v in t.items()]), flush=True)


if __name__ == "__main__":
    main()
