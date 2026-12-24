"""Weather forecast in a latent space: an autoencoder, then an LSTM and a diffusion model.

    python -m healpix_ai.tutorials.latent --out docs/figures              # ERA5, ten fields
    python -m healpix_ai.tutorials.latent --out docs/figures --surface    # the same with two surface fields
    python -m healpix_ai.tutorials.latent --out docs/figures --toy        # a planet whose best forecast is known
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
from .common import cli, device, draw_map, fit, location, n_params, trained
from .fast import speed_up
from .toy import ToyWeather

LEVEL = 4                                                                     # cells of 410 km
LATENT = LEVEL - 1                                                            # the networks work on cells of 810 km


# ---- 1. the latent space -----------------------------------------------------------
class AutoEncoder(nn.Module):
    """Maps ``[B, V, N]`` at ``level`` <-> latents ``[B, c, N / 4]`` one level coarser.

    The path outside the residual blocks has no normalisation, so amplitudes go through.
    """

    def __init__(self, level: int, n_var: int = 1, c: int = 8, width: int = 64, device=None):
        super().__init__()
        kw = {"device": device}
        self.encoder = nn.Sequential(HealPixConv(level, n_var, width, kernel_sz=3, **kw), ResBlock(level, width, **kw),
                                     Down(level, width, c, **kw))
        self.decoder = nn.Sequential(Up(level, c, width, **kw), ResBlock(level, width, **kw),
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


class Block(nn.Module):
    """Residual blocks at two levels: the coarser one sees far in one step."""

    def __init__(self, level, w, emb=None, device=None):
        super().__init__()
        kw = {"device": device}
        self.first, self.last = ResBlock(level, w, emb, **kw), ResBlock(level, w, emb, **kw)
        self.down, self.up = Down(level, w, 2 * w, **kw), Up(level, 2 * w, w, **kw)
        self.coarse = nn.ModuleList([ResBlock(level - 1, 2 * w, emb, **kw) for _ in range(2)])

    def forward(self, x, e=None):
        x = self.first(x, e)
        y = self.down(x)
        for b in self.coarse:
            y = b(y, e)
        return self.last(x + self.up(y), e)


class Context(nn.Module):
    """Where and when: the constant maps (position, land, height) and the clock (season, hour) as channels."""

    def __init__(self, constants):                                            # [s, N]
        super().__init__()
        self.register_buffer("where", constants)
        self.channels = len(constants) + 3

    def forward(self, clock):                                                 # [B, 3]
        B, N = len(clock), self.where.shape[1]
        return torch.cat([self.where.expand(B, -1, -1), clock[:, :, None].expand(-1, -1, N)], 1)


class LatentLSTM(nn.Module):
    """Reads the history, then feeds its own forecasts back."""

    def __init__(self, level, c, constants, width=96, device=None):
        super().__init__()
        self.context = Context(constants)
        self.cell = ConvLSTMCell(level, c + self.context.channels, width, device)
        self.block = Block(level, width, device=device)
        self.out = HealPixConv(level, width, c, kernel_sz=3, device=device)
        with torch.no_grad():
            self.out.weight.mul_(0.1)                                         # it starts close to "no change"

    def step(self, z, state, clock):
        h, m = self.cell(torch.cat([z, self.context(clock)], 1), state)
        return z + self.out(self.block(h)), (h, m)                            # the change, not the state

    def forward(self, hist, clock, steps: int):                               # [B, T, c, N], [B, T + steps, 3]
        B, T, _, N = hist.shape
        zero = hist.new_zeros(B, self.cell.c, N)
        state = (zero, zero)
        for t in range(T):
            z, state = self.step(hist[:, t], state, clock[:, t])
        out = [z]
        for k in range(steps - 1):
            z, state = self.step(z, state, clock[:, T + k])
            out.append(z)
        return torch.stack(out, 1)                                            # [B, steps, c, N]


# ---- 3. the diffusion: many forecasts, all plausible -------------------------------
class Denoiser(nn.Module):
    def __init__(self, level, c_in, c, width=96, device=None):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.stem = ConvNormAct(level, c_in, width, width, device=device)
        self.block = Block(level, width, width, device=device)
        self.skip = HealPixConv(level, c_in, c, kernel_sz=3, device=device)
        self.head = HealPixConv(level, width, c, kernel_sz=3, device=device)

    def forward(self, x, c_noise):
        e = self.emb(noise_embedding(c_noise, 64))
        return self.head(self.block(self.stem(x, e), e)) + self.skip(x)


class LatentDiffusion(ResidualDiffusion):
    """What the LSTM misses at each lead, drawn given its forecast.

    The noise schedule, the loss and the sampler (EDM) are those of the SST experiment.  ``scale`` is
    the size of the errors of the LSTM for each lead and channel: the network learns errors of size 1.
    """

    def __init__(self, level, c, lstm, history, leads, width=96, device=None):
        nn.Module.__init__(self)
        self.level, self.n_state, self.sigma_data, self.history, self.leads = level, c, 1.0, history, leads
        self.lstm = [lstm]                                                    # in a list: not a part of this network
        self.net = Denoiser(level, 4 * c + lstm.context.channels + 1, c, width, device=device)
        self.register_buffer("scale", torch.ones(leads, c, 1))                # on the training years, to learn
        self.register_buffer("scale_new", torch.ones(leads, c, 1))            # on the validation years, to forecast
        self.to(device)                                                       # the plain linear layers too

    @torch.no_grad()
    def inputs(self, hist, clock, f, lead):
        """The forecast at the lead of each sample, the one before, the last known state, the date and the lead."""
        i, H = torch.arange(len(f), device=f.device), self.history
        states = torch.cat([hist[:, -1:], f], 1)
        ahead = ((lead + 1) / self.leads)[:, None, None].expand(-1, 1, f.shape[-1])
        return torch.cat([f[i, lead], states[i, lead], hist[:, -1], self.lstm[0].context(clock[i, H + lead]), ahead], 1)

    def step_loss(self, hist, clock, truth, f, lead):
        """``truth`` and ``f [B, leads, c, N]``: what happened, and the forecast of the LSTM; ``lead [B]`` from 0."""
        i = torch.arange(len(f), device=f.device)
        return self.loss((truth - f)[i, lead] / self.scale[lead], self.inputs(hist, clock, f, lead))

    @torch.no_grad()
    def forward(self, hist, clock, members: int, n_steps: int = 8, generator=None):
        """``[B, T, c, N]`` -> ``[B, members, leads, c, N]``.

        A member starts from the same noise at all its leads, so its maps follow each other smoothly.
        """
        f = self.lstm[0](hist, clock, self.leads).repeat_interleave(members, 0)
        h, clock, out = hist.repeat_interleave(members, 0), clock.repeat_interleave(members, 0), []
        generator = generator or torch.Generator(hist.device).manual_seed(0)
        noise = generator.get_state()
        for k in range(self.leads):
            generator.set_state(noise)
            ctx = self.inputs(h, clock, f, torch.full((len(h),), k, device=h.device))
            out.append(f[:, k] + self.scale_new[k] * self.sample(ctx, n_steps=n_steps, generator=generator))
        return torch.stack(out, 1).unflatten(0, (len(hist), members))


# ---- scores ------------------------------------------------------------------------
def rmse(f, truth):
    """Per lead and variable: ``[B, K, V, N]`` -> ``[K, V]``.  The cells have equal areas: no weights."""
    return ((f - truth) ** 2).mean((0, 3)).sqrt()


def crps(ens, truth):
    """Fair CRPS per lead and variable of an ensemble ``[B, M, K, V, N]``; for one member, the mean error."""
    M, w = ens.shape[1], None
    w = (2 * torch.arange(1, M + 1, device=truth.device) - M - 1).view(1, M, 1, 1)
    out = []
    for k in range(ens.shape[2]):                                             # lead by lead: less memory
        e = ens[:, :, k].to(truth.device)
        err = (e - truth[:, None, k]).abs().mean((0, 1, 3))
        out.append(err - (w * e.sort(1).values).sum(1).mean((0, 2)) / (M * max(M - 1, 1)))
    return torch.stack(out)


def with_past_errors(forecast, past_forecast, past_truth, members, generator):
    """The simple way to make an ensemble: a forecast plus the errors it made at other dates."""
    i = torch.randint(len(past_truth), (len(forecast), members), generator=generator, device=forecast.device)
    return (forecast[:, None] + (past_truth - past_forecast)[i]).cpu()    # large: kept out of the GPU


# ---- the two planets ---------------------------------------------------------------
class Era5:
    """Maps every 12 hours: anomalies from the usual value of the season and hour, in units of their spread.

    ``x [T, V, N]`` in half precision, ``clock [T, 3]``, and the steps of the training, validation and
    test years.
    """

    history, leads, per_day = 2, 20, 2
    shown = {"msl": ("pressure", "hPa"), "t2m": ("temperature", "°C"), "z500": ("height of 500 hPa", "dam")}

    def __init__(self, dev, quick=False, surface=False):
        fields = ("msl", "t2m") if surface else tuple(era5.FIELDS)
        x, self.std = None, []
        for k, name in enumerate(fields):
            self.times, v = era5.load(name, quick)
            a, usual = era5.anomalies(self.times, v)
            self.std.append(float(a[era5.period(self.times, era5.TRAIN)].std()))
            if x is None:
                x, self.usual = torch.empty(len(a), len(fields), a.shape[1], dtype=torch.float16, device=dev), usual
            x[:, k] = torch.as_tensor(a / self.std[-1], device=dev)
        self.x, s = x, era5.seasons(self.times, 1)[:, 1:]
        noon = (self.times - self.times.astype("datetime64[D]")).astype(int) >= 12
        self.clock = torch.as_tensor(np.concatenate([s, 2.0 * noon[:, None] - 1], 1), dtype=torch.float32, device=dev)
        self.parts = [np.nonzero(era5.period(self.times, p))[0] for p in (era5.TRAIN, era5.VALID, era5.TEST)]
        self.constants = torch.cat([location(LATENT, dev), torch.as_tensor(
            np.stack([era5.constant(n, LATENT, quick) for n in ("land", "height")]), device=dev)])
        self.show_at = [fields.index(n) for n in self.shown if n in fields]
        self.names, self.units = zip(*(self.shown[n] for n in self.shown if n in fields))
        self.latent = 12 if surface else 32

    def references(self, starts, past, quick):
        """Persistence, the usual weather of the season, and a linear regression from the last two maps."""
        x, tr, H, K, show = self.x, self.parts[0], self.history, self.leads, self.show_at
        fit_on, check = (torch.as_tensor(p[1: -K], device=x.device) for p in self.parts[:2])
        some = x[torch.as_tensor(tr[:: 1 if quick else 5], device=x.device)].float().flatten(1)
        var, e = torch.linalg.eigh((some @ some.T).double())                  # the main patterns of all the fields
        q = min(1200, len(some) // 2)
        e = some.T @ (e[:, -q:] / var[-q:].sqrt()).float()
        pc = torch.cat([b.float().flatten(1) @ e for b in x.split(512)])

        def two(i):
            return torch.cat([pc[i], pc[i - 1]], 1)
        a = two(fit_on).double()
        aa, eye = a.T @ a, torch.eye(2 * q, device=x.device)
        f, fp, back = [], [], e.view(len(x[0]), -1, q)[show]
        for lead in range(1, K + 1):
            b, best = a.T @ pc[fit_on + lead].double(), None
            for penalty in (3e4, 3e5, 3e6, 1e7):
                w = torch.linalg.solve(aa + penalty * eye, b).float()
                err = float((two(check) @ w - pc[check + lead]).square().mean())
                best = min(best or (err, 0, w), (err, penalty, w), key=lambda r: r[0])
            for out, s in ((f, starts), (fp, past)):
                out.append(torch.einsum("bq,vnq->bvn", two(s + H - 1) @ best[2], back))
        f, fp = torch.stack(f, 1), torch.stack(fp, 1)
        now = x[starts + H - 1][:, None, show].float()
        out = {"persistence": now.expand(-1, K, -1, -1), "climatology": torch.zeros_like(now).expand(-1, K, -1, -1), "linear": f}
        # the weather of the past on the same date, give or take ten days, as an ensemble
        rng, M = np.random.default_rng(0), 16
        t = starts.cpu().numpy()[:, None, None] + H + np.arange(K)
        years = era5.year_of(self.times[t]) - rng.integers(era5.TRAIN[0], era5.TRAIN[1] + 1, (len(t), M, 1))
        old = np.clip(t - 2 * np.round(365.25 * years).astype(int) + 2 * rng.integers(-10, 11, (len(t), M, 1)), 0, tr[-1])
        old = torch.stack([x[torch.as_tensor(o, device=x.device)][:, :, show].float().cpu() for o in old])
        g = torch.Generator(x.device).manual_seed(0)
        return out, {"climatology": old, "linear + past errors": with_past_errors(f, fp, self.truth(past), M, g)}

    def truth(self, starts):
        return torch.stack([self.x[starts + self.history + k][:, self.show_at] for k in range(self.leads)], 1).float()

    def show(self, m, start, lead):
        """A pressure map in hPa: the usual value of that day plus the anomaly."""
        s = era5.usual_terms(self.times[[start + self.history + lead - 1]])
        return m[0].cpu().numpy() * self.std[0] + (s @ self.usual)[0] + 1000

    def coast(self, quick):
        return era5.land(5, quick)


class Toy:
    """Waves carried by a hidden wind (see ``toy.py``): many short series, put end to end."""

    history, leads, per_day, latent = 4, 10, 1, 3
    names, units, std, show_at = ("waves",), ("",), (1.0,), [0]

    def __init__(self, dev, quick=False):
        self.planet, x, self.parts, L = ToyWeather(LEVEL, device=dev), [], [], self.history + self.leads
        for seed, n in enumerate((16, 4, 4) if quick else (2000, 64, 64)):
            self.a, self.wind = self.planet.simulate(n, L, generator=torch.Generator(dev).manual_seed(seed))
            first = sum(len(q) for q in x)
            x.append(self.planet.to_map(self.a).flatten(0, 1)[:, None])
            self.parts.append(np.arange(first, first + n * L))
        self.x, self.length = torch.cat(x).half(), L
        self.clock, self.constants = torch.zeros(len(self.x), 3, device=dev), location(LATENT, dev)

    def truth(self, starts):
        return torch.stack([self.x[starts + self.history + k] for k in range(self.leads)], 1).float()

    def references(self, starts, past, quick):
        n, H, K, p = len(starts), self.history, self.leads, self.planet

        def maps(a):
            return p.to_map(a)[:, :, None]
        a = self.a[:n, :H]
        out = {"persistence": self.x[starts + H - 1][:, None].float().expand(-1, K, -1, -1),
               "best from one day": maps(p.forecast_from_history(a[:, -1:], K)), "best possible": maps(p.forecast_from_history(a, K))}
        ideal = p.forecast_known_wind(a[:, -1], self.wind[:n], K)[:, None]    # draws around the best forecast
        sd = p.spread(range(1, K + 1)).to(a.device)[:, None]
        ens = p.to_map(ideal + sd * p.noise(n, 16, K, generator=torch.Generator(a.device).manual_seed(3)))
        return out, {"best possible": ens[:, :, :, None]}

    def show(self, m, start, lead):
        return m[0].cpu().numpy()

    def coast(self, quick):
        return None


def starts_of(planet, part, n, dev):
    """The first step of ``n`` forecasts spread over the years ``part``: 0 training, 1 validation, 2 test."""
    i, need = planet.parts[part], planet.history + planet.leads
    if hasattr(planet, "length"):
        return torch.as_tensor(i[:: planet.length][:n], device=dev)
    return torch.linspace(int(i[0]), int(i[-1]) - need + 1, n).long().to(dev)


# ---- everything together -----------------------------------------------------------
PLAN = ((1, 0.2), (4, 0.4), (8, 0.4))                                         # steps forecast in the loss, share of the training


def main(out, quick=False, weights=None, surface=False, toy=False, n_ae=2500, n_lstm=6000, n_diff=6000, n_test=120, members=16, width=128,
         only_valid=False):
    dev, name = device(), "latent" + "_toy" * toy + "_surface" * surface
    if quick:
        n_ae, n_lstm, n_diff, n_test, members, width = 2, 4, 2, 3, 3, 16
    planet = Toy(dev, quick) if toy else Era5(dev, quick, surface)
    H, K, x, clock = planet.history, planet.leads, planet.x, planet.clock
    n_var, c = x.shape[1], planet.latent
    amp = torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")
    train, valid = (torch.as_tensor(p, device=dev) for p in planet.parts[:2])
    ae = speed_up(AutoEncoder(LEVEL, n_var, c, device=dev))

    def copy_error(m):
        return ((ae.decode(ae.encode(m)) - m) ** 2).mean()
    some = x[valid[:: max(len(valid) // 200, 1)]].float()

    def train_ae():
        best = fit(ae, lambda: copy_error(x[train[torch.randint(len(train), (32,), device=dev)]].float()), n_ae, name="autoencoder",
                   valid=lambda: copy_error(some))
        ae.normalise(x[train[:: max(len(train) // 200, 1)]].float())
        return best
    trained(weights, f"{name}_ae", ae, train_ae)
    ae.requires_grad_(False)

    # from here on the training never sees a map again: everything happens on the latents
    with torch.no_grad():
        z = torch.cat([ae.encode(b.float()).half() for b in x.split(256)])

    def decode(v):
        """Latents ``[..., c, N / 4]`` -> the maps of the variables to show ``[..., V, N]``."""
        return torch.cat([ae.decode(b.float())[:, planet.show_at] for b in v.flatten(0, -3).split(128)]).unflatten(0, v.shape[:-2])

    def sequence(i, length):
        t = i[:, None] + torch.arange(length, device=dev)
        return z[t].float(), clock[t]

    def draw(n, length):
        """``n`` pieces of ``length`` successive steps of the training years."""
        if toy:
            i = torch.randint(len(train) // planet.length, (n,), device=dev) * planet.length
            return sequence(i + torch.randint(planet.length - length + 1, (n,), device=dev), length)
        return sequence(train[torch.randint(len(train) - length + 1, (n,), device=dev)], length)
    checks = starts_of(planet, 1, 80 if not quick else 3, dev)
    zv, cv = sequence(checks, H + 10)
    lstm = speed_up(LatentLSTM(LATENT, c, planet.constants, width, device=dev))
    done = [0]

    def lstm_loss():
        """First one step, then several: the network learns to live with its own errors."""
        share, k = done[0] / n_lstm, PLAN[-1][0]
        done[0] += 1
        for steps, part in PLAN:
            if share < part:
                k = steps
                break
            share -= part
        s, w = draw(32 if k < 6 else 16, H + k)
        with amp:
            f = lstm(s[:, :H], w, k)
        return ((f.float() - s[:, H:]) ** 2).mean()
    trained(weights, f"{name}_lstm", lstm, lambda: fit(
        lstm, lstm_loss, n_lstm, lr=1e-3, name="lstm", valid=lambda: ((lstm(zv[:, :H], cv, 10) - zv[:, H:]) ** 2).mean()))
    lstm.requires_grad_(False)

    diff = LatentDiffusion(LATENT, c, lstm, H, K, min(width, 96), device=dev)
    speed_up(diff)

    @torch.no_grad()
    def with_forecast(s, w):
        """A piece of ``H + K`` steps: the history, the clock, what happened, and the forecast of the LSTM."""
        with amp:
            f = lstm(s[:, :H], w, K)
        return s[:, :H], w, s[:, H:], f.float()
    with torch.no_grad():
        for part, scale in ((0, diff.scale), (1, diff.scale_new)):
            pieces = [with_forecast(*sequence(b, H + K)) for b in starts_of(planet, part, 3 if quick else 480, dev).split(24)]
            scale.copy_(torch.cat([p[2] - p[3] for p in pieces]).square().mean((0, 3)).sqrt()[:, :, None])
        del pieces
    several = 4                                                               # leads drawn from each forecast: they come for free

    def diffusion_loss():
        parts = [p.repeat_interleave(several, 0) for p in with_forecast(*draw(16, H + K))]
        with amp:
            return diff.step_loss(*parts, torch.randint(K, (len(parts[0]),), device=dev))
    zk, ck = sequence(checks, H + K)
    checked = with_forecast(zk, ck)

    def diffusion_valid():
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(0)                                              # the same noise at each check
            return sum(diff.step_loss(*checked, torch.full((len(zk),), k, device=dev)) for k in range(0, K, 2)) / len(range(0, K, 2))
    trained(weights, f"{name}_diffusion", diff, lambda: fit(diff, diffusion_loss, n_diff, lr=1e-3, name="diffusion", valid=diffusion_valid))

    @torch.no_grad()
    def run(starts, members):
        """The forecasts of both networks from the ``starts``, as maps."""
        f, e = [], []
        for b in starts.split(20):
            s, w = sequence(b, H + K)
            f.append(decode(lstm(s[:, :H], w, K)))
            if members:
                with amp:
                    v = diff(s[:, :H], w, members, generator=noise)
                e.append(decode(v))
        return torch.cat(f), torch.cat(e) if members else None
    noise = torch.Generator(dev)
    std = torch.tensor([planet.std[i] for i in planet.show_at], device=dev)

    past = starts_of(planet, 1, n_test, dev)
    truth_past, past_lstm = planet.truth(past), run(past, 0)[0]

    # ---- the test years, never used until here ----
    starts = past if only_valid else starts_of(planet, 2, n_test, dev)
    truth = planet.truth(starts)
    noise.manual_seed(1234)
    f, ens = run(starts, members)
    refs, ref_ens = planet.references(starts, past, quick)
    with torch.no_grad():
        m = x[starts].float()
        rec = ((ae.decode(ae.encode(m)) - m) ** 2)[:, planet.show_at].mean((0, 2)).sqrt() * std
    forecasts = {"LSTM": f, "diffusion, mean": ens.mean(1), "diffusion, one member": ens[:, 0], **refs}
    ensembles = {"LSTM + past errors": with_past_errors(f, past_lstm, truth_past, 16, noise.manual_seed(5)), "diffusion": ens, **ref_ens}
    # a perfect ensemble of M members has spread / rmse of its mean = sqrt(M / (M + 1))
    ratio = ens.var(1).mean((0, 3)).sqrt() / rmse(ens.mean(1), truth) * math.sqrt((members + 1) / members)

    def table(rows):                                                          # {variable: {method: [leads]}}
        return {v: {k: [round(float(q), 4) for q in m[:, i]] for k, m in rows.items()} for i, v in enumerate(planet.names)}
    res = {"parameters": {"autoencoder": n_params(ae), "lstm": n_params(lstm), "diffusion": n_params(diff)},
           "fields": n_var, "map_values": n_var * x.shape[-1], "latent_values": c * z.shape[2], "per_day": planet.per_day,
           "copy_error": dict(zip(planet.names, rec.tolist())), "std": dict(zip(planet.names, std.tolist())), "starts": len(starts), "members": members,
           "rmse": table({k: rmse(m, truth) * std for k, m in forecasts.items()}),
           "crps": table({k: crps(e, truth) * std for k, e in ensembles.items()}),
           "map_std": table({k: m.var(-1).mean(0).sqrt() * std for k, m in
                             (("truth", truth), ("LSTM", f), ("diffusion, one member", ens[:, 0]))}),
           "spread_over_error": table({"diffusion": ratio})}
    name += "_valid" * only_valid
    figure_scores(out / f"{name}_scores.png", res, planet)
    figure_maps(out / f"{name}_maps.png", planet, truth, forecasts, ens, starts, planet.coast(quick))
    return name, res


STYLE = {"persistence": ("0.6", ":"), "climatology": ("0.35", "--"), "best from one day": ("0.35", "--"), "linear": ("C2", "-"),
         "linear + past errors": ("C2", "-"), "LSTM": ("C0", "-"), "LSTM + past errors": ("C0", "-"), "diffusion, mean": ("C1", "-"),
         "diffusion, one member": ("C1", ":"), "diffusion": ("C1", "-"), "best possible": ("k", "--"), "truth": ("k", "-")}


def figure_scores(path, res, planet):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(planet.names)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.2 * n), squeeze=False)
    for ax, v, unit in zip(axes, planet.names, planet.units):
        for a, key, title in zip(ax, ("rmse", "crps", "map_std"), ("RMS error", "CRPS (lower is better)", "contrast of the maps")):
            for k, y in res[key][v].items():
                a.plot(np.arange(1, len(y) + 1) / planet.per_day, y, color=STYLE[k][0], ls=STYLE[k][1], label=k)
            a.set_title(f"{v}: {title}" + f" ({unit})" * bool(unit), fontsize=10)
            a.set_xlabel("lead (days)" if planet.units[0] else "lead (steps)")
            a.set_ylim(0)
            if v == planet.names[0]:
                a.legend(fontsize=7)
            a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_maps(path, planet, truth, forecasts, ens, starts, coast):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = "linear" if "linear" in forecasts else "best possible"
    columns = (("truth", truth), (ref, forecasts[ref]), ("LSTM", forecasts["LSTM"]), ("diffusion, member 1", ens[:, 0]),
               ("diffusion, member 2", ens[:, 1]))
    kw = {"cmap": "RdBu_r", "vmin": -3, "vmax": 3} if coast is None else {"cmap": "RdBu_r", "vmin": 980, "vmax": 1044}
    fig, ax = plt.subplots(3, 5, figsize=(14, 5.2), subplot_kw={"projection": "mollweide"})
    for r, day in enumerate((1, 3, planet.leads // planet.per_day)):
        k = day * planet.per_day
        for j, (t, m) in enumerate(columns):
            draw_map(ax[r, j], planet.show(m[0, k - 1], int(starts[0]), k), t * (r == 0), coast, **kw)
        ax[r, 0].set_ylabel(f"{'day' if coast is not None else 'step'} {day}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main, ("surface", "only the pressure and the temperature of the surface"), ("toy", "the toy planet instead of ERA5"))
