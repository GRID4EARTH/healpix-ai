"""Self-supervised objective: self-distillation (DINO) and masked tokens (iBOT), as in DINOv2.

The student sees changed, cropped and masked views; the teacher, a moving average of the
student, sees the unmasked global views and gives the targets.

Crops follow the HEALPix hierarchy, at a fixed ground scale (no zoom): a global view is three
of the four children of the image cell, a local view is one child.  Masks hide whole cells one
level above the tokens.

With ``cross_weight``, two dates of the same place stand side by side in the batch and share their
crops.  From the embeddings of one date, a small predictor that is told the other date gives the
targets of that one.  The two embeddings are not asked to be equal: that would erase the seasons.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .config import EmbedConfig
from .model import Block, DateEncoder, HealpixEmbedder, rotary


class Head(nn.Module):
    def __init__(self, dim, hidden, bottleneck, prototypes):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last = nn.Parameter(torch.randn(prototypes, bottleneck))

    def forward(self, x):
        x = self.mlp(x)
        with torch.autocast(x.device.type, enabled=False):              # logits in full precision
            return F.normalize(x.float(), dim=-1, eps=1e-6) @ F.normalize(self.last.float(), dim=-1).T


@torch.no_grad()
def sinkhorn(logits, temp: float, iters: int = 3):
    """Balanced assignment of the samples to the prototypes (rows sum to 1)."""
    q = (logits.float() / temp)
    q = torch.exp(q - q.max())
    B, K = q.shape
    for _ in range(iters):
        q = q / q.sum(0, keepdim=True).clamp_min(1e-30) / K
        q = q / q.sum(1, keepdim=True).clamp_min(1e-30) / B
    return q * B


def koleo(x):
    """Spreads the embeddings of a batch: minus the mean log distance to the nearest neighbour."""
    x = F.normalize(x.float(), dim=-1, eps=1e-6)
    with torch.no_grad():
        s = x @ x.T
        s.fill_diagonal_(-2)
        nn_ = s.argmax(1)
    return -torch.log((x - x[nn_]).norm(dim=-1) + 1e-6).mean()


def token_summary(x: dict):
    """Mean and standard deviation of every channel of normalised tokens ``[B, T, 2 C]``, and where they are known."""
    out, known = [], []
    for v in x.values():
        ok = torch.isfinite(v)
        n = ok.sum((-1, -2))
        z = torch.where(ok, v, 0.0)
        m = z.sum((-1, -2)) / n.clamp_min(1)
        s = (torch.where(ok, z - m[..., None, None], 0.0) ** 2).sum((-1, -2)) / n.clamp_min(1)
        out += [m, s.sqrt()]
        known += [n > 0, n > 0]
    return torch.cat(out, -1), torch.cat(known, -1)


def random_mask(B: int, T: int, prob: float, ratio, device) -> torch.Tensor:
    """Masks of whole groups of four sibling tokens, on a share ``prob`` of the samples."""
    r = torch.empty(B, 1, device=device).uniform_(*ratio) * (torch.rand(B, 1, device=device) < prob)
    n = T // 4
    rank = torch.rand(B, n, device=device).argsort(1).argsort(1)
    return (rank < (r * n).round()).repeat_interleave(4, dim=1)


class DatePredictor(nn.Module):
    """Embeddings of an image at one date -> its embeddings at another date."""

    def __init__(self, dim: int, heads: int, depth: int):
        super().__init__()
        self.source, self.target = DateEncoder(dim), DateEncoder(dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm, self.heads = nn.LayerNorm(dim, eps=1e-6), heads

    def forward(self, img, tok, xy, source: tuple, target: tuple):
        """``source``, ``target``: (year, day of the year) of the two dates."""
        lead = torch.stack([img, self.source(*source).to(img.dtype), self.target(*target).to(img.dtype)], 1)
        h, cs = torch.cat([lead, tok], 1), rotary(xy, tok.shape[-1] // self.heads)
        for b in self.blocks:
            h = b(h, cs)
        h = self.norm(h)
        return h[:, 0], h[:, 3:]


class SelfDistillation(nn.Module):
    def __init__(self, cfg: EmbedConfig, stats: dict | None = None):
        super().__init__()
        self.cfg = cfg
        net = HealpixEmbedder(cfg)
        if stats is not None:
            net.tokenizer.set_statistics(stats)
        h = (cfg.dim, cfg.head_hidden, cfg.head_bottleneck, cfg.prototypes)
        self.student = nn.ModuleDict({"net": net, "image": Head(*h), "token": Head(*h)})
        if cfg.recon_weight:
            self.student["recon"] = nn.Linear(cfg.dim, 2 * sum(len(g["channels"]) for g in cfg.groups))
        if cfg.cross_weight:
            self.student["cross"] = DatePredictor(cfg.dim, cfg.heads, cfg.cross_depth)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, m: float):
        s, t = list(self.student.parameters()), list(self.teacher.parameters())
        torch._foreach_lerp_(t, s, 1 - m)

    # ---- views -----------------------------------------------------------------
    def _augment(self, x: dict) -> dict:
        c = self.cfg
        names = list(x)
        B, dev = x[names[0]].shape[0], x[names[0]].device
        gain = 1 + c.aug_gain * torch.randn(B, 1, 1, 1, 1, device=dev)
        drop = torch.rand(B, len(names), device=dev) < c.aug_group_drop
        drop &= ~drop.all(1, keepdim=True)
        out = {}
        for i, n in enumerate(names):
            v = x[n]
            C = v.shape[2]
            tok = self.student["net"].tokenizer
            zero = (getattr(tok, "mean_" + n) / getattr(tok, "std_" + n))[:, None, None]
            g = gain * (1 + c.aug_channel_gain * torch.randn(B, 1, C, 1, 1, device=dev))
            v = (v + zero) * g - zero                       # a gain on the physical values
            v = v + c.aug_offset * torch.randn(B, 1, C, 1, 1, device=dev) + c.aug_noise * torch.randn_like(v)
            out[n] = v.masked_fill(drop[:, i, None, None, None, None], float("nan"))
        return out

    @staticmethod
    def _crop(x: dict, xy, quads):
        """Keep the children ``quads [B, q]`` (0-3) of each image."""
        T = xy.shape[1]
        idx = (quads[..., None] * (T // 4) + torch.arange(T // 4, device=xy.device)).flatten(1)
        row = torch.arange(len(idx), device=xy.device)[:, None]
        return {n: v[row, idx] for n, v in x.items()}, xy[row, idx]

    def _meta(self, batch, known: bool):
        """Cell id with a random precision and date, each hidden with probability ``meta_drop``."""
        c = self.cfg
        if not known:
            return {}
        ids = batch["image_id"]
        B, dev = len(ids), ids.device
        depth = torch.randint(0, c.image_level + 1, (B,), device=dev)
        depth = torch.where(torch.rand(B, device=dev) < c.meta_drop, -1, depth)
        return dict(image_id=ids, year=batch["year"], doy=batch["doy"], cell_depth=depth,
                    date_known=torch.rand(B, device=dev) >= c.meta_drop)

    # ---- loss ------------------------------------------------------------------
    def forward(self, batch: dict, teacher_temp: float):
        c, S, H = self.cfg, self.student, self.teacher
        x = S["net"].tokenizer.normalise({g["name"]: batch[g["name"]] for g in c.groups})
        xy = batch["xy"]
        B, dev = xy.shape[0], xy.device
        order = torch.rand(2 + c.local_views, B, 4, device=dev).argsort(-1)
        if c.cross_weight:
            if B % 2:
                raise ValueError("cross_weight: the batch must hold pairs.")
            order = order[:, ::2].repeat_interleave(2, 1)              # the two dates share their crops

        globals_ = [self._crop(self._augment(x), xy, order[i, :, :3]) for i in range(2)]
        gx = {n: torch.cat([g[0][n] for g in globals_]) for n in x}
        gxy = torch.cat([g[1] for g in globals_])
        two = {k: torch.cat([batch[k]] * 2) for k in ("image_id", "year", "doy")}
        mask = random_mask(2 * B, gxy.shape[1], c.mask_prob, c.mask_ratio, dev)

        with torch.no_grad():
            t_img, t_tok = H["net"](gx, gxy, **self._meta(two, c.teacher_meta))
            target = sinkhorn(H["image"](t_img), teacher_temp).view(2, B, -1).flip(0)   # the other view
            target_tok = sinkhorn(H["token"](t_tok[mask]), teacher_temp) if mask.any() else None
            if c.cross_weight:
                other = torch.arange(2 * B, device=dev) ^ 1             # the other date, same view
                paired = two["image_id"] == two["image_id"][other]
                pick = torch.rand(gxy.shape[:2], device=dev).argsort(1)[:, :c.cross_tokens]
                row = torch.arange(2 * B, device=dev)[:, None]
                want_tok = sinkhorn(H["token"](t_tok[other][row, pick].flatten(0, 1)), teacher_temp)
                want_img = target.flip(0).flatten(0, 1)[other]
                # the tokens without data at the other date have nothing to predict
                seen = torch.stack([torch.isfinite(v).flatten(2).any(-1) for v in x.values()]).any(0)
                seen = torch.cat([self._crop({"s": seen}, xy, order[i, :, :3])[0]["s"] for i in range(2)])
                known_tok = (seen[other] & paired[:, None])[row, pick].flatten()

        s_img, s_tok = S["net"](gx, gxy, **self._meta(two, True), mask=mask)

        def ce(logits, q):
            return -(q * F.log_softmax(logits / c.student_temp, -1)).sum(-1).mean()

        loss_g = ce(S["image"](s_img), target.flatten(0, 1))
        loss = {"image": loss_g}
        if c.local_views:
            L = c.local_views
            loc = [self._crop(self._augment(x), xy, order[2 + i, :, :1]) for i in range(L)]
            rep = {k: torch.cat([batch[k]] * L) for k in ("image_id", "year", "doy")}
            l_img, _ = S["net"]({n: torch.cat([v[0][n] for v in loc]) for n in x},
                                torch.cat([v[1] for v in loc]), **self._meta(rep, True))
            loss_l = ce(S["image"](l_img), target.mean(0).repeat(L, 1))
            loss["image"] = (loss_g + L * loss_l) / (1 + L)
        zero = s_img.sum() * 0.0
        if c.recon_weight:
            # the values before augmentation, hidden groups included; hidden and visible tokens weigh the same
            clean = [self._crop(x, xy, order[i, :, :3])[0] for i in range(2)]
            want, known = token_summary({n: torch.cat([v[n] for v in clean]) for n in x})
            with torch.autocast(dev.type, enabled=False):
                err = F.smooth_l1_loss(S["recon"](s_tok.float()), want.clamp(-10, 10), reduction="none") * known
            parts = [(err[m].sum() / known[m].sum().clamp_min(1)) for m in (mask, ~mask)]
            loss["recon"] = 0.5 * (parts[0] + parts[1])
        if c.cross_weight:
            when = (two["year"], two["doy"])
            p_img, p_tok = S["cross"](s_img, s_tok, gxy, when, tuple(v[other] for v in when))

            def ce_known(logits, q, known):
                e = -(q * F.log_softmax(logits / c.student_temp, -1)).sum(-1)
                return (e * known).sum() / known.sum().clamp_min(1)
            loss["cross_image"] = ce_known(S["image"](p_img), want_img, paired)
            loss["cross_token"] = ce_known(S["token"](p_tok[row, pick].flatten(0, 1)), want_tok, known_tok)
        loss["token"] = ce(S["token"](s_tok[mask]), target_tok) if target_tok is not None else zero
        # each image spreads from the other places, not from its own other date
        parts = [v[k::2] for v in s_img.chunk(2) for k in (0, 1)] if c.cross_weight else s_img.chunk(2)
        loss["koleo"] = sum(koleo(v) for v in parts) / len(parts) if c.koleo_weight and len(parts[0]) > 1 else zero
        total = loss["image"] + c.patch_weight * loss["token"] + c.koleo_weight * loss["koleo"] \
            + c.recon_weight * loss.get("recon", 0.0) \
            + c.cross_weight * 0.5 * (loss.get("cross_image", 0.0) + loss.get("cross_token", 0.0))
        logs = {k: v.detach() for k, v in loss.items()}
        # entropy of the targets, and of their mean: collapse shows as the second one falling to 0
        p = target.flatten(0, 1)
        logs["target_entropy"] = -(p * (p + 1e-12).log()).sum(-1).mean()
        # the student keeps its token head in the graph even when nothing is masked
        if target_tok is None:
            total = total + 0.0 * S["token"](s_tok[:1, :1].flatten(0, 1)).sum()
        return total, logs
