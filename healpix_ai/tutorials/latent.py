"""Weather forecast in a latent space: an autoencoder, then an LSTM and a diffusion model.

    python -m healpix_ai.tutorials.latent --out docs/figures
"""

from __future__ import annotations

import math

import torch
from healpix_analyse import HealPixConv
from torch import nn

from ..models.blocks import ConvNormAct, Down, ResBlock, Up, noise_embedding
from ..models.diffusion import ResidualDiffusion
from .common import cli, device, draw_map, fit, n_params
from .toy import ToyWeather

HISTORY, LEADS = 6, 12


# ---- 1. the latent space -----------------------------------------------------------
class AutoEncoder(nn.Module):
    """Maps ``[B, 1, N]`` at ``level`` <-> latents ``[B, c, N / 16]`` two levels coarser.

    The path outside the residual blocks has no normalisation, so amplitudes go through.
    """

    def __init__(self, level: int, c: int = 8, width: int = 24, device=None):
        super().__init__()
        kw = {"device": device}
        self.encoder = nn.Sequential(HealPixConv(level, 1, width, kernel_sz=3, **kw), ResBlock(level, width, **kw),
                                     Down(level, width, width, **kw), ResBlock(level - 1, width, **kw),
                                     Down(level - 1, width, c, **kw))
        self.decoder = nn.Sequential(Up(level - 1, c, width, **kw), ResBlock(level - 1, width, **kw),
                                     Up(level, width, width, **kw), ResBlock(level, width, **kw),
                                     HealPixConv(level, width, 1, kernel_sz=3, **kw))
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


class LatentLSTM(nn.Module):
    """Reads the history, then feeds its own forecasts back."""

    def __init__(self, level, c, width=64, layers=2, device=None):
        super().__init__()
        self.cells = nn.ModuleList([ConvLSTMCell(level, c if i == 0 else width, width, device) for i in range(layers)])
        self.out = HealPixConv(level, width, c, kernel_sz=3, device=device)

    def step(self, z, states):
        h, new = z, []
        for cell, s in zip(self.cells, states):
            h, m = cell(h, s)
            new.append((h, m))
        return z + self.out(h), new                                           # the change, not the state

    def forward(self, hist, steps: int):                                      # [B, T, c, N] -> [B, steps, c, N]
        B, T, _, N = hist.shape
        zero = hist.new_zeros(B, self.cells[0].c, N)
        states = [(zero, zero) for _ in self.cells]
        for t in range(T):
            z, states = self.step(hist[:, t], states)
        out = [z]
        for _ in range(steps - 1):
            z, states = self.step(z, states)
            out.append(z)
        return torch.stack(out, 1)


# ---- 3. the diffusion: many forecasts, all plausible -------------------------------
class Denoiser(nn.Module):
    def __init__(self, level, c, history, width=64, blocks=3, device=None):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.stem = ConvNormAct(level, c * (1 + history), width, width, device=device)
        self.blocks = nn.ModuleList([ResBlock(level, width, width, device=device) for _ in range(blocks)])
        self.skip = HealPixConv(level, c * (1 + history), c, kernel_sz=3, device=device)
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
        self.net = Denoiser(level, c, history, device=device)
        self.register_buffer("scale", torch.ones(1, c, 1))
        self.to(device)                                   # the plain linear layers too

    def step_loss(self, hist, nxt):
        return self.loss((nxt - hist[:, -1]) / self.scale, hist.flatten(1, 2))

    @torch.no_grad()
    def forward(self, hist, steps: int, members: int, n_steps: int = 10, generator=None):
        """``[B, T, c, N]`` -> ``[B, members, steps, c, N]``: each member feeds its own draws back."""
        B = len(hist)
        h, out = hist.repeat_interleave(members, 0), []
        for _ in range(steps):
            z = h[:, -1] + self.scale * self.sample(h.flatten(1, 2), n_steps=n_steps, generator=generator)
            h = torch.cat([h[:, 1:], z[:, None]], 1)
            out.append(z)
        return torch.stack(out, 1).unflatten(0, (B, members))


# ---- scores ------------------------------------------------------------------------
def rmse(f, truth):
    """Per lead: ``[B, K, N]`` -> ``[K]``."""
    return ((f - truth) ** 2).mean((0, 2)).sqrt()


def crps(ens, truth):
    """Fair CRPS per lead of an ensemble ``[B, M, K, N]``; for one member it is the mean error."""
    M = ens.shape[1]
    err = (ens - truth[:, None]).abs().mean((0, 1, 3))
    s = ens.sort(1).values
    w = (2 * torch.arange(1, M + 1, device=ens.device) - M - 1).view(1, M, 1, 1)
    return err - (w * s).sum(1).mean((0, 2)) / (M * max(M - 1, 1))


def main(out, quick=False):
    dev = device()
    level = 4
    n_ae, n_dyn, n_seq, n_test, members = (5, 5, 16, 4, 4) if quick else (400, 2000, 2000, 64, 16)
    planet = ToyWeather(level, device=dev)

    def maps(n):
        return planet.to_map(planet.noise(n))[:, None]
    ae = AutoEncoder(level, device=dev)

    def reconstruction():
        x = maps(48)
        return ((ae.decode(ae.encode(x)) - x) ** 2).mean()
    fit(ae.parameters(), reconstruction, n_ae, name="autoencoder")
    ae.normalise(maps(200))
    ae.requires_grad_(False)

    # from here on the training never sees a map again: everything happens on the latents
    T = HISTORY + LEADS
    with torch.no_grad():
        z = torch.cat([ae.encode(planet.to_map(planet.simulate(20, T)[0]).flatten(0, 1)[:, None]).unflatten(0, (-1, T))
                       for _ in range(math.ceil(n_seq / 20))])

    def draw(n, length):
        i = torch.randint(len(z), (n,), device=dev)
        t = int(torch.randint(T - length + 1, ()))
        return z[i, t:t + length]
    lat, c = level - 2, z.shape[2]
    lstm = LatentLSTM(lat, c, device=dev)

    def lstm_loss():
        s = draw(32, T)
        return ((lstm(s[:, :HISTORY], LEADS) - s[:, HISTORY:]) ** 2).mean()
    fit(lstm.parameters(), lstm_loss, n_dyn // 2, name="lstm")

    diff = LatentDiffusion(lat, c, device=dev)
    diff.scale.copy_((z[:, 1:] - z[:, :-1]).std((0, 1, 3)).view(1, -1, 1))

    def diffusion_loss():
        s = draw(64, HISTORY + 1)
        return diff.step_loss(s[:, :-1], s[:, -1])
    fit(diff.parameters(), diffusion_loss, n_dyn, name="diffusion")

    # ---- test on new sequences ----
    g = torch.Generator(dev).manual_seed(1234)
    a, wind = planet.simulate(n_test, T, generator=g)
    x = planet.to_map(a)
    truth, last = x[:, HISTORY:], x[:, HISTORY - 1]

    def decode(v):
        return torch.cat([ae.decode(b)[:, 0] for b in v.flatten(0, -3).split(512)]).unflatten(0, v.shape[:-2])
    with torch.no_grad():
        zh = ae.encode(x[:, :HISTORY].flatten(0, 1)[:, None]).unflatten(0, (n_test, HISTORY))
        f_lstm = decode(lstm(zh, LEADS))
        ens = decode(diff(zh, LEADS, members, generator=g))
        rec = (ae.decode(ae.encode(last[:, None]))[:, 0] - last).square().mean().sqrt()
    hist = a[:, :HISTORY]
    best = planet.to_map(planet.forecast_from_history(hist, LEADS))
    leads = torch.arange(1, LEADS + 1)
    mean = ens.mean(1)
    spread = ens.var(1).mean((0, 2)).sqrt()
    skill = rmse(mean, truth)
    curves = {
        "persistence": rmse(last[:, None].expand_as(truth), truth),
        "best_from_one_map": rmse(planet.to_map(planet.forecast_from_history(hist[:, -1:], LEADS)), truth),
        "lstm": rmse(f_lstm, truth),
        "diffusion_one_member": rmse(ens[:, 0], truth),
        "diffusion_mean": skill,
        "best_from_history": rmse(best, truth),
        "best_known_wind": rmse(planet.to_map(planet.forecast_known_wind(hist[:, -1], wind, LEADS)), truth)}
    # variance of the maps: a forecast that hedges is too smooth
    power = {"truth": truth.var(-1).mean(0).sqrt(), "lstm": f_lstm.var(-1).mean(0).sqrt(),
             "diffusion_one_member": ens[:, 0].var(-1).mean(0).sqrt()}
    c_scores = {"lstm": crps(f_lstm[:, None], truth), "diffusion": crps(ens, truth),
                "best_known_wind": planet.spread(leads) / math.sqrt(math.pi)}
    # a perfect ensemble of M members has spread / rmse of its mean = sqrt(M / (M + 1))
    ratio = spread / skill * math.sqrt((members + 1) / members)

    def r(v):
        return [round(float(q), 4) for q in v]
    res = {"parameters": {"autoencoder": n_params(ae), "lstm": n_params(lstm), "diffusion": n_params(diff)},
           "map_values": x.shape[-1], "latent_values": z.shape[2] * z.shape[3], "reconstruction_rmse": float(rec),
           "test_sequences": n_test, "members": members, "rmse": {k: r(v) for k, v in curves.items()},
           "crps": {k: r(v) for k, v in c_scores.items()}, "map_std": {k: r(v) for k, v in power.items()},
           "spread_over_error": r(ratio)}
    figure_scores(out / "latent_scores.png", res)
    figure_maps(out / "latent_maps.png", truth, f_lstm, ens, best, level)
    return "latent", res


def figure_scores(path, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = range(1, LEADS + 1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    style = {"persistence": ("persistence", "0.6", ":"), "best_from_one_map": ("best from one map", "0.4", "--"),
             "lstm": ("LSTM", "C0", "-"), "diffusion_mean": ("diffusion, mean", "C1", "-"),
             "diffusion_one_member": ("diffusion, one member", "C1", ":"),
             "best_from_history": ("best possible", "k", "--")}
    for n, (lab, col, ls) in style.items():
        ax[0].plot(k, res["rmse"][n], color=col, ls=ls, label=lab)
    ax[0].set_title("RMS error", fontsize=10)
    for n, lab, col, ls in (("lstm", "LSTM", "C0", "-"), ("diffusion", "diffusion", "C1", "-"),
                            ("best_known_wind", "best possible", "k", "--")):
        ax[1].plot(k, res["crps"][n], color=col, ls=ls, label=lab)
    ax[1].set_title("CRPS (lower is better)", fontsize=10)
    for n, lab, col in (("truth", "truth", "k"), ("lstm", "LSTM", "C0"), ("diffusion_one_member", "diffusion, one member", "C1")):
        ax[2].plot(k, res["map_std"][n], color=col, label=lab)
    ax[2].set_title("Standard deviation of the maps", fontsize=10)
    for a in ax:
        a.set_xlabel("lead (steps)")
        a.set_ylim(0)
        a.legend(fontsize=7)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_maps(path, truth, f_lstm, ens, best, level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    leads = (1, 4, 12)
    fig, ax = plt.subplots(3, 5, figsize=(13, 4.8), subplot_kw={"projection": "mollweide"})
    for r, k in enumerate(leads):
        rows = (("truth", truth[0]), ("best possible", best[0]), ("LSTM", f_lstm[0]), ("diffusion, member 1", ens[0, 0]),
                ("diffusion, member 2", ens[0, 1]))
        for j, (t, m) in enumerate(rows):
            draw_map(ax[r, j], m[k - 1].cpu(), level, t * (r == 0), cmap="RdBu_r", vmin=-3, vmax=3)
        ax[r, 0].set_ylabel(f"lead {k}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main)
