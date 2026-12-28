"""Scores of the reconstruction: the masked model against the linear references and persistence.

    python -m healpix_ai.foundation.evaluate references --out runs/foundation      # can be made before the model
    python -m healpix_ai.foundation.evaluate model --out runs/foundation --weights runs/foundation/masked_0.pt
    python -m healpix_ai.foundation.evaluate table --out runs/foundation

The strength of the ridge is chosen for each question and field on the validation years, which also choose
the weights of the model.  A score is the mean squared error of the hidden numbers in units of the usual
anomalies: 1 is the error of the usual value of the season, 0 is perfect.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import references as ref

KINDS = ("same field", "all fields")


def linear_errors(cov: ref.Covariance, sets: dict, every: int = 1, rings=None, batch: int = 256, only=None, ridges=None) -> dict:
    """``{split: Errors}`` of the linear references and of persistence.

    ``sets``: the windows of each split.  One time in ``every`` is scored.
    """
    errors, asked, t0 = {s: ref.Errors() for s in sets}, ref.questions(), time.monotonic()
    for ring in cov.rings if rings is None else rings:
        c = cov(ring).double()
        centres = np.nonzero(cov.ring == ring)[0]
        for name in only or asked:
            hide = asked[name]
            rules = {k: ref.Linear(c, cov.position, hide, k, **({} if ridges is None else {"ridges": ridges})) for k in KINDS}
            for s, w in sets.items():
                dev = w.device
                pairs = torch.cartesian_prod(w.usable[::every], torch.as_tensor(centres, device=dev))
                for p in pairs.split(batch):
                    x = w.cut(p[:, 0], p[:, 1])["x"]
                    errors[s].add(name, "persistence", ref.persistence(x, hide.to(dev)), x, hide)
                    for k, rule in rules.items():
                        if rule.parts:
                            for ridge, y in rule(x).items():
                                errors[s].add(name, f"{k} {ridge}", y, x, hide)
        print(f"references: latitude {ring + 1}  {time.monotonic() - t0:.0f} s", flush=True)
    return errors


def choose(tables: dict, by: str = "valid") -> dict:
    """Keep, for each question, kind and field, the ridge that is best on the split ``by``."""
    out = {s: {} for s in tables}
    for q, methods in tables[by].items():
        for s in tables:
            out[s][q] = {m: v for m, v in tables[s][q].items() if not m.startswith(KINDS)}
        for kind in KINDS:
            names = [m for m in methods if m.startswith(kind)]
            if names:
                best = {g: min(names, key=lambda m: methods[m][g]) for g in methods[names[0]]}
                for s in tables:
                    out[s][q][kind] = {g: tables[s][q][m][g] for g, m in best.items()}
    return out


def model_errors(net, w, every: int = 1, name: str = "masked model", know=(True, True)) -> ref.Errors:
    """``know``: is the model told the cell, and the date."""
    from .train import answer
    e = ref.Errors()
    for q, hide in ref.questions().items():
        for out, x in answer(net, w, w.usable[::every], hide, know=know):
            e.add(q, name, out, x, hide)
    return e


def table(tables: dict) -> str:
    """Markdown: a line per question, a column per method, means over the fields asked."""
    methods = ["usual value", "persistence", *KINDS] + sorted({m for t in tables.values() for q in t.values() for m in q}
                                                              - {"usual value", "persistence", *KINDS})
    lines = []
    for s, t in tables.items():
        lines += [f"| {s} | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
        for q, v in t.items():
            lines.append(f"| {q} | " + " | ".join(f"{np.mean(list(v[m].values())):.3f}" if m in v else "" for m in methods) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("references", "model", "table"))
    p.add_argument("--out", default="runs/foundation")
    p.add_argument("--weights")
    p.add_argument("--name", default="masked model", help="its name in the tables")
    p.add_argument("--splits", nargs="+", default=["valid", "test2016", "test2021", "hk27"])
    p.add_argument("--every", type=int, default=3, help="score one time in so many")
    p.add_argument("--samples", type=int, default=200000, help="windows per latitude; there are 140,000 at most in the training years")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "table":
        parts = [json.loads(f.read_text()) for f in sorted(out.glob("scores_*.json"))]
        merged = {s: {q: {m: v for d in parts for m, v in d.get(s, {}).get(q, {}).items()} for q in ref.questions()} for s in a.splits}
        print(table(merged))
        return
    from .train import prepare
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = prepare(dev, splits=(["train"] if a.what == "references" else []) + a.splits)[1]
    sets = {s: w[s] for s in a.splits}
    if a.what == "references":
        tables = choose({s: e.table() for s, e in linear_errors(ref.Covariance(w["train"], a.samples), sets, a.every).items()})
        name = "references"
    else:
        from .model import MaskedModel
        net = MaskedModel.load(a.weights, dev)
        tables = {s: model_errors(net, v, a.every, a.name).table() for s, v in sets.items()}
        name = a.name.replace(" ", "_")
    (out / f"scores_{name}.json").write_text(json.dumps(tables, indent=1) + "\n")
    print(table(tables))


if __name__ == "__main__":
    main()
