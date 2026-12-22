"""Weather forecast in a latent space: an autoencoder, then an LSTM and a diffusion model.

    python -m healpix_ai.tutorials.latent --out docs/figures          # ERA5
    python -m healpix_ai.tutorials.latent --out docs/figures --toy    # a planet whose best forecast is known
"""

from __future__ import annotations

import math

import numpy as np
import torch
from healpix_analyse import HealPixConv
from torch import nn

from ..models.blocks import ConvNormAct, Down, ResBlock, Up, noise_embedding
from ..models.diffusion import ResidualDiffusion
from . import era5
from .common import cli, device, draw_map, fit, location, n_params, patterns
from .toy import ToyWeather

LEVEL, HISTORY, LEADS = 4, 4, 10


# ---- 1. the latent space -----------------------------------------------------------
class AutoEncoder(nn.Module):
    """Maps ``[B, V, N]`` at ``level`` <-> latents ``[B, c, N / 16]`` two levels coarser.

    The path outside the residual blocks has no normalisation, so amplitudes go through.
    """

    def __init__(self, level: int, n_var: int = 1, c: int = 8, width: int = 32, device=None):
        super().__init__()
        kw = {"device": device}
        self.encoder = nn.Sequential(HealPixConv(level, n_var, width, kernel_sz=3, **kw), ResBlock(level, width, **kw),
                                     Down(level, width, width, **kw), ResBlock(level - 1, width, **kw),
                                     Down(level - 1, width, c, **kw))
        self.decoder = nn.Sequential(Up(level - 1, c, width, **kw), ResBlock(level - 1, width, **kw),
                                     Up(level, width, width, **kw), ResBlock(level, width, **kw),
                                     HealPixConv(level, width, n_var, kernel_sz=3, **kw))
        self.register_buffer("mean", torch.zeros(1, c, 1, device=device))
        self.register_buffer("std", torch.ones(1, c, 1, device=device))

    def encode(self, x):
        return (self.encoder(x) - self.mean) / self.std

    def decode(self, z):
        return self.decoder(z * self.std + self.mean)

    @torch.no_grad()
    def normalise(self, x):
        """Give the latents of ``x`` zero mean and unit variance: the diffusion needs it."""
        z = self.encoder(x)
        self.mean.copy_(z.mean((0, 2), keepdim=True))
        self.std.copy_(z.std((0, 2), keepdim=True))


# ---- 2. the LSTM: one forecast, the most likely ------------------------------------
class ConvLSTMCell(nn.Module):
    """An LSTM whose matrix products are convolutions on the sphere."""

    def __init__(self, level, c_in, c, device=None):
        super().__init__()
        self.c = c
        self.gates = HealPixConv(level, c_in + c, 4 * c, kernel_sz=3, device=device)

    def forward(self, x, state):
        h, m = state
        i, f, o, new = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        m = torch.sigmoid(f + 1) * m + torch.sigmoid(i) * torch.tanh(new)     # + 1: remember at the start
        return torch.sigmoid(o) * torch.tanh(m), m


class Context(nn.Module):
    """Where and when: the position of each cell and the day of the year, as 5 more channels."""

    def __init__(self, level, device=None):
        super().__init__()
        self.register_buffer("where", location(level, device))

    def forward(self, season):                                                # [B, 2]
        B, N = len(season), self.where.shape[1]
        return torch.cat([self.where.expand(B, -1, -1), season[:, :, None].expand(-1, -1, N)], 1)


class LatentLSTM(nn.Module):
    """Reads the history, then feeds its own forecasts back."""

    def __init__(self, level, c, width=64, layers=2, device=None):
        super().__init__()
        self.context = Context(level, device)
        self.cells = nn.ModuleList([ConvLSTMCell(level, c + 5 if i == 0 else width, width, device) for i in range(layers)])
        self.out = HealPixConv(level, width, c, kernel_sz=3, device=device)

    def step(self, z, states, ctx):
        h, new = torch.cat([z, ctx], 1), []
        for cell, s in zip(self.cells, states):
            h, m = cell(h, s)
            new.append((h, m))
        return z + self.out(h), new                                           # the change, not the state

    def forward(self, hist, season, steps: int):                              # [B, T, c, N] -> [B, steps, c, N]
        B, T, _, N = hist.shape
        zero, ctx = hist.new_zeros(B, self.cells[0].c, N), self.context(season)
        states = [(zero, zero) for _ in self.cells]
        for t in range(T):
            z, states = self.step(hist[:, t], states, ctx)
        out = [z]
        for _ in range(steps - 1):
            z, states = self.step(z, states, ctx)
            out.append(z)
        return torch.stack(out, 1)


# ---- 3. the diffusion: many forecasts, all plausible -------------------------------
class Denoiser(nn.Module):
    def __init__(self, level, c, history, width=96, blocks=4, device=None):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.stem = ConvNormAct(level, c * (1 + history) + 5, width, width, device=device)
        self.blocks = nn.ModuleList([ResBlock(level, width, width, device=device) for _ in range(blocks)])
        self.skip = HealPixConv(level, c * (1 + history) + 5, c, kernel_sz=3, device=device)
        self.head = HealPixConv(level, width, c, kernel_sz=3, device=device)

    def forward(self, x, c_noise):
        e = self.emb(noise_embedding(c_noise, 64))
        h = self.stem(x, e)
        for b in self.blocks:
            h = b(h, e)
        return self.head(h) + self.skip(x)


class LatentDiffusion(ResidualDiffusion):
    """The change of the latent over one step, drawn given the last maps.

    The noise schedule, the loss and the sampler (EDM) are those of the SST experiment.
    """

    def __init__(self, level, c, history=HISTORY, device=None):
        nn.Module.__init__(self)
        self.level, self.n_state, self.sigma_data = level, c, 1.0
        self.where_when = Context(level, device)
        self.net = Denoiser(level, c, history, device=device)
        self.register_buffer("scale", torch.ones(1, c, 1))
        self.to(device)                                   # the plain linear layers too

    def step_loss(self, hist, season, nxt):
        return self.loss((nxt - hist[:, -1]) / self.scale, torch.cat([hist.flatten(1, 2), self.where_when(season)], 1))

    @torch.no_grad()
    def forward(self, hist, season, steps: int, members: int, n_steps: int = 10, generator=None):
        """``[B, T, c, N]`` -> ``[B, members, steps, c, N]``: each member feeds its own draws back."""
        B = len(hist)
        h, out, ctx = hist.repeat_interleave(members, 0), [], self.where_when(season.repeat_interleave(members, 0))
        for _ in range(steps):
            z = h[:, -1] + self.scale * self.sample(torch.cat([h.flatten(1, 2), ctx], 1), n_steps=n_steps, generator=generator)
            h = torch.cat([h[:, 1:], z[:, None]], 1)
            out.append(z)
        return torch.stack(out, 1).unflatten(0, (B, members))


# ---- scores ------------------------------------------------------------------------
def rmse(f, truth):
    """Per lead and variable: ``[B, K, V, N]`` -> ``[K, V]``.  The cells have equal areas: no weights."""
    return ((f - truth) ** 2).mean((0, 3)).sqrt()


def crps(ens, truth):
    """Fair CRPS per lead and variable of an ensemble ``[B, M, K, V, N]``; for one member, the mean error."""
    M = ens.shape[1]
    err = (ens - truth[:, None]).abs().mean((0, 1, 4))
    s = ens.sort(1).values
    w = (2 * torch.arange(1, M + 1, device=ens.device) - M - 1).view(1, M, 1, 1, 1)
    return err - (w * s).sum(1).mean((0, 3)) / (M * max(M - 1, 1))


# ---- the two planets: series [S, T, V, N], the season [S, T, 2], and the references ----
class Era5:
    """Daily pressure and temperature: anomalies from the usual annual cycle, in units of their spread."""

    names, units = ("pressure", "temperature"), ("hPa", "°C")

    def __init__(self, dev, quick=False):
        x, self.std, self.usual = [], [], []
        for name in ("msl", "t2m"):
            days, v = era5.load(name, quick=quick)
            a, cycle = era5.anomalies(days, v)
            self.std.append(float(a[era5.period(days, era5.TRAIN)].std()))
            x.append(torch.as_tensor(a / self.std[-1]))
            self.usual.append(cycle)
        self.days, x = days, torch.stack(x, 1).to(dev)                        # [days, 2, N]
        s = torch.as_tensor(era5.seasons(days, 1)[:, 1:], dtype=torch.float32, device=dev)
        part = [torch.as_tensor(np.nonzero(era5.period(days, p))[0], device=dev) for p in (era5.TRAIN, era5.VALID, era5.TEST)]
        self.train, self.valid, self.test = ((x[i][None], s[i][None]) for i in part)
        self.first_test = int(part[2][0])

    def references(self, hist, start):
        """Persistence, the usual weather of the season, and a linear regression from the last two days."""
        n = len(hist)
        out = {"persistence": hist[:, -1:].expand(-1, LEADS, -1, -1), "climatology": torch.zeros_like(hist[:, :1]).expand(-1, LEADS, -1, -1)}
        x, xv = self.train[0][0].flatten(1), self.valid[0][0].flatten(1)
        e = patterns(x)[0][:400].T
        k = e.shape[1]

        def two_days(q):
            return torch.cat([q[1:], q[:-1]], 1)
        p, pv, ph = two_days(x @ e), two_days(xv @ e), torch.cat([hist[:, -1].flatten(1) @ e, hist[:, -2].flatten(1) @ e], 1)
        f = []
        for lead in range(1, LEADS + 1):
            a, b = p[:-lead].double(), (x[1 + lead:] @ e).double()
            best = None
            for penalty in (1e2, 1e3, 1e4, 1e5):
                w = torch.linalg.solve(a.T @ a + penalty * torch.eye(2 * k, device=a.device), a.T @ b).float()
                err = float((pv[:-lead] @ w @ e.T - xv[1 + lead:]).square().mean())
                best = min(best or (err, 0, w), (err, penalty, w), key=lambda q: q[0])
            f.append(ph @ best[2] @ e.T)
        out["linear"] = torch.stack(f, 1).view(n, LEADS, 2, -1)
        g = torch.Generator(hist.device).manual_seed(0)                       # any day of the past, as an ensemble
        past = self.train[0][0][torch.randint(len(x), (n, 16, LEADS), generator=g, device=hist.device)]
        return out, {"climatology": past}

    def show(self, m, start, lead):
        """A pressure map in hPa: the usual value of that day plus the anomaly."""
        s = era5.seasons(self.days[[self.first_test + start + HISTORY + lead - 1]])
        return m[0].cpu().numpy() * self.std[0] + (s @ self.usual[0])[0] + 1000


class Toy:
    """Waves carried by a hidden wind (see ``toy.py``)."""

    names, units, std = ("waves",), ("",), (1.0,)

    def __init__(self, dev, quick=False):
        self.planet = ToyWeather(LEVEL, device=dev)

        def series(n, seed):
            a, wind = self.planet.simulate(n, HISTORY + LEADS, generator=torch.Generator(dev).manual_seed(seed))
            return a, wind, (self.planet.to_map(a)[:, :, None], torch.zeros(n, HISTORY + LEADS, 2, device=dev))
        self.train = series(16 if quick else 2000, 0)[2]
        self.valid = series(4 if quick else 64, 1)[2]
        self.a, self.wind, self.test = series(4 if quick else 64, 2)

    def references(self, hist, start):
        def maps(a):
            return self.planet.to_map(a)[:, :, None]
        a, p = self.a[:, :HISTORY], self.planet
        out = {"persistence": hist[:, -1:].expand(-1, LEADS, -1, -1),
               "best from one day": maps(p.forecast_from_history(a[:, -1:], LEADS)),
               "best possible": maps(p.forecast_from_history(a, LEADS))}
        ideal = p.forecast_known_wind(a[:, -1], self.wind, LEADS)[:, None]    # draws around the best forecast
        sd = p.spread(range(1, LEADS + 1)).to(hist.device)[:, None]
        g = torch.Generator(hist.device).manual_seed(3)
        ens = p.to_map(ideal + sd * p.noise(len(hist), 16, LEADS, generator=g))
        return out, {"best possible": ens[:, :, :, None]}

    def show(self, m, start, lead):
        return m[0].cpu().numpy()


def windows(n_days: int, n: int):
    """The first days of ``n`` windows spread over a series."""
    return torch.linspace(0, n_days - HISTORY - LEADS, n).long()


def main(out, quick=False, toy=False):
    dev = device()
    n_ae, n_lstm, n_diff, n_test, members = (2, 2, 2, 3, 3) if quick else (1500, 1000, 4000, 64, 16)
    planet = (Toy if toy else Era5)(dev, quick)
    x, season = planet.train
    n_var = x.shape[2]
    ae = AutoEncoder(LEVEL, n_var, 8 * n_var, device=dev)

    def copy_error(m):
        return ((ae.decode(ae.encode(m)) - m) ** 2).mean()
    flat, flat_valid = x.flatten(0, 1), planet.valid[0].flatten(0, 1)
    fit(ae, lambda: copy_error(flat[torch.randint(len(flat), (48,), device=dev)]), n_ae, name="autoencoder",
        valid=lambda: copy_error(flat_valid[:: max(len(flat_valid) // 200, 1)]))
    ae.normalise(flat[:: max(len(flat) // 200, 1)])
    ae.requires_grad_(False)

    # from here on the training never sees a map again: everything happens on the latents
    def encode(m):
        return torch.cat([ae.encode(b) for b in m.flatten(0, 1).split(256)]).unflatten(0, m.shape[:2])

    def decode(v):
        return torch.cat([ae.decode(b) for b in v.flatten(0, -3).split(256)]).unflatten(0, v.shape[:-2])
    with torch.no_grad():
        z, zv = encode(x), encode(planet.valid[0])

    def draw(n, length):
        """``n`` pieces of ``length`` consecutive days, and their season."""
        i = torch.randint(z.shape[0], (n, 1), device=dev)
        t0 = torch.randint(z.shape[1] - length + 1, (n, 1), device=dev)
        t = t0 + torch.arange(length, device=dev)
        return z[i, t], season[i[:, 0], t0[:, 0]]

    def cut(series, season, n, length):
        """The same, at fixed places: all the sequences of the toy planet, or windows of the long series."""
        if len(series) > 1:
            return series[:, :length], season[:, 0], torch.zeros(len(series), dtype=torch.long)
        t0 = windows(series.shape[1], n)
        t = t0[:, None] + torch.arange(length)
        return series[0][t.to(series.device)], season[0][t0.to(series.device)], t0
    lat, c = LEVEL - 2, z.shape[2]
    lstm = LatentLSTM(lat, c, device=dev)
    sv, wv, _ = cut(zv, planet.valid[1], n_test, HISTORY + LEADS)

    def lstm_error(s, w):
        return ((lstm(s[:, :HISTORY], w, LEADS) - s[:, HISTORY:]) ** 2).mean()
    fit(lstm, lambda: lstm_error(*draw(32, HISTORY + LEADS)), n_lstm, name="lstm", valid=lambda: lstm_error(sv, wv))

    diff = LatentDiffusion(lat, c, device=dev)
    diff.scale.copy_((z[:, 1:] - z[:, :-1]).std((0, 1, 3)).view(1, -1, 1))

    def diffusion_loss():
        s, w = draw(64, HISTORY + 1)
        return diff.step_loss(s[:, :-1], w, s[:, -1])

    def diffusion_valid():
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(0)                                              # the same noise at each check
            return sum(diff.step_loss(sv[:, i:i + HISTORY], wv, sv[:, i + HISTORY]) for i in range(LEADS)) / LEADS
    fit(diff, diffusion_loss, n_diff, name="diffusion", valid=diffusion_valid)

    # ---- the test years, never used until here ----
    s, w, start = cut(*planet.test, n_test, HISTORY + LEADS)
    hist, truth = s[:, :HISTORY], s[:, HISTORY:]
    with torch.no_grad():
        zh = encode(hist)
        forecasts = {"LSTM": decode(lstm(zh, w, LEADS))}
        ens = decode(diff(zh, w, LEADS, members, generator=torch.Generator(dev).manual_seed(1234)))
        rec = copy_error(hist[:, -1]).sqrt()
        refs, ref_ens = planet.references(hist, start)
    forecasts |= {"diffusion, mean": ens.mean(1), "diffusion, one member": ens[:, 0], **refs}
    ensembles = {"LSTM": forecasts["LSTM"][:, None], "diffusion": ens, **ref_ens}
    std = torch.tensor(planet.std, device=dev)
    # a perfect ensemble of M members has spread / rmse of its mean = sqrt(M / (M + 1))
    ratio = ens.var(1).mean((0, 3)).sqrt() / rmse(ens.mean(1), truth) * math.sqrt((members + 1) / members)

    def table(rows):                                                          # {variable: {method: [leads]}}
        return {v: {k: [round(float(q), 4) for q in m[:, i]] for k, m in rows.items()} for i, v in enumerate(planet.names)}
    res = {"parameters": {"autoencoder": n_params(ae), "lstm": n_params(lstm), "diffusion": n_params(diff)},
           "map_values": n_var * x.shape[-1], "latent_values": c * z.shape[3], "copy_error": float(rec),
           "std": dict(zip(planet.names, planet.std)), "starts": len(hist), "members": members,
           "rmse": table({k: rmse(f, truth) * std for k, f in forecasts.items()}),
           "crps": table({k: crps(e, truth) * std for k, e in ensembles.items()}),
           "map_std": table({k: f.var(-1).mean(0).sqrt() * std for k, f in
                             (("truth", truth), ("LSTM", forecasts["LSTM"]), ("diffusion, one member", ens[:, 0]))}),
           "spread_over_error": table({"diffusion": ratio})}
    name = "latent_toy" if toy else "latent"
    figure_scores(out / f"{name}_scores.png", res, planet)
    figure_maps(out / f"{name}_maps.png", planet, truth, forecasts, ens, start, era5.land(5, quick) if not toy else None)
    return name, res


STYLE = {"persistence": ("0.6", ":"), "climatology": ("0.35", "--"), "best from one day": ("0.35", "--"), "linear": ("C2", "-"),
         "LSTM": ("C0", "-"), "diffusion, mean": ("C1", "-"), "diffusion, one member": ("C1", ":"), "diffusion": ("C1", "-"),
         "best possible": ("k", "--"), "truth": ("k", "-")}


def figure_scores(path, res, planet):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(planet.names)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.4 * n), squeeze=False)
    for ax, v, unit in zip(axes, planet.names, planet.units):
        for a, key, title in zip(ax, ("rmse", "crps", "map_std"), ("RMS error", "CRPS (lower is better)", "contrast of the maps")):
            for k, y in res[key][v].items():
                a.plot(range(1, LEADS + 1), y, color=STYLE[k][0], ls=STYLE[k][1], label=k)
            a.set_title(f"{v}: {title}" + f" ({unit})" * bool(unit), fontsize=10)
            a.set_xlabel("lead (days)" if n > 1 else "lead (steps)")
            a.set_ylim(0)
            a.legend(fontsize=7)
            a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_maps(path, planet, truth, forecasts, ens, start, coast):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = "linear" if "linear" in forecasts else "best possible"
    columns = (("truth", truth), (ref, forecasts[ref]), ("LSTM", forecasts["LSTM"]), ("diffusion, member 1", ens[:, 0]),
               ("diffusion, member 2", ens[:, 1]))
    kw = {"cmap": "RdBu_r", "vmin": -3, "vmax": 3} if coast is None else {"cmap": "RdBu_r", "vmin": 980, "vmax": 1044}
    fig, ax = plt.subplots(3, 5, figsize=(14, 5.2), subplot_kw={"projection": "mollweide"})
    for r, k in enumerate((1, 3, LEADS)):
        for j, (t, m) in enumerate(columns):
            draw_map(ax[r, j], planet.show(m[0, k - 1], int(start[0]), k), t * (r == 0), coast, **kw)
        ax[r, 0].set_ylabel(f"lead {k}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main, ("toy", "the toy planet instead of ERA5"))
