"""rob4b.py - robot action policies II, first-pass check (S-train).

    python p4/rob4b.py --model videovla
    # video + action: videovla cosmos_policy videopolicy ge_act dit4dit motus ud_vla trivla
    # efficient / dual-system / prompting: ceed_vla fast_in_slow mole_vla cogvla tracevla
Data, metric, reference and rules are those of rob4.py (LIBERO-Spatial at 64 x 64, mean absolute error of 16 normalised actions, reference = the
mean action, open loop, task number instead of a language model). Networks of 5-20 M parameters trained from scratch: compact re-implementations of
the main idea of each paper, not the authors' code or weights.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rob4 as R
from rob4 import BIN, D, H, NA, ActHead, Block, Video, mlp, temb

NOTES = {
    "videovla": "VideoVLA (2025): one multi-modal diffusion transformer denoises future video latents and the action chunk together",
    "cosmos_policy": "Cosmos Policy (2026): actions are written into the latent video sequence as extra frames and denoised by the video model itself",
    "videopolicy": "Video Policy (Liang et al. 2025): video generator with an action decoder on its hidden states; the action loss does not change the video model",
    "ge_act": "GE-Act (Genie Envisioner, Liao et al. 2025): pre-trained video transformer and a parallel action transformer that reads it block by block, action "
              "denoising only in the test",
    "dit4dit": "DiT4DiT (2026): video and action diffusion transformers trained jointly with separate time steps, the action model reads video features of "
               "one fixed step",
    "motus": "Motus (2025): understanding, video and action experts with own weights and one shared attention, separate noise level per expert. "
             "Workshop: no latent actions from optical flow",
    "ud_vla": "UD-VLA (2025): future image tokens and action tokens filled in by one synchronous discrete denoising process; actions see the image, not the "
              "other way round",
    "trivla": "TriVLA (Liu et al. 2025): scene features, one-step features of a video dynamics model and a flow-matching policy that reads both",
    "ceed_vla": "CEED-VLA (Song et al. 2025): autoregressive action tokens distilled for parallel (Jacobi) decoding by consistency training, early-exit decoding",
    "fast_in_slow": "Fast-in-Slow (Chen et al. 2025): the last blocks of the slow network are the fast system, run on the present frame with the slow features "
                    "of an older frame",
    "mole_vla": "MoLe-VLA (Zhang et al. 2025): a router chooses which layers run for each input under a budget, self-distillation from the full network",
    "cogvla": "CogVLA (Li et al. 2025): instruction-driven routing: task-modulated aggregation of the visual tokens to 25 %, task-guided pruning of half of the "
              "rest inside the network",
    "tracevla": "TraceVLA (Zheng et al. 2024): visual trace prompting. Workshop: the motion of the last 16 steps enters as difference tokens beside the image",
}
VIDEO = ("videopolicy", "ge_act", "dit4dit", "trivla")


class MoT(nn.Module):
    """block with own weights per expert and one joint attention; groups = token counts, conds = one condition per expert"""
    def __init__(self, n=3):
        super().__init__()
        self.q, self.o = nn.ModuleList([nn.Linear(D, 3 * D) for _ in range(n)]), nn.ModuleList([nn.Linear(D, D) for _ in range(n)])
        self.f = nn.ModuleList([nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)) for _ in range(n)])
        self.c = nn.ModuleList([nn.Linear(D, 4 * D) for _ in range(n)])
        self.n = nn.LayerNorm(D, elementwise_affine=False)
        for c in self.c:
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)

    def forward(self, xs, cs, mask):
        k, m = [], [c(F.silu(v)).chunk(4, -1) for c, v in zip(self.c, cs)]
        for x, q, (s1, b1, _, _) in zip(xs, self.q, m):
            k.append(q(self.n(x) * (1 + s1) + b1))
        q, e, v = torch.cat(k, 1).unflatten(-1, (3, 8, D // 8)).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, e, v, attn_mask=mask).transpose(1, 2).flatten(2).split([x.shape[1] for x in xs], 1)
        xs = [x + o(a) for x, o, a in zip(xs, self.o, h)]
        return [x + f(self.n(x) * (1 + s2) + b2) for x, f, (_, _, s2, b2) in zip(xs, self.f, m)]


class Net(R.Net):
    def __init__(self, m, ntask, pre=True):
        super().__init__("irasim_", ntask, pre)
        self.m = m
        if m in VIDEO:
            self.net = Video()
            self.head = ActHead()
        if m in ("ge_act", "dit4dit"):
            self.rd = nn.ModuleList([nn.Linear(D, D) for _ in range(4)])
        if m in ("trivla", "fast_in_slow", "tracevla", "mole_vla", "cogvla", "motus", "ceed_vla"):
            self.i, self.pi = nn.Linear(16, D), nn.Parameter(torch.randn(1, 128, D) * 0.02)
        if m == "trivla":
            self.b, self.q, self.mx = nn.ModuleList([Block() for _ in range(4)]), nn.Parameter(torch.randn(1, 32, D) * 0.02), nn.Linear(D, D)
        if m == "videovla":
            self.vi, self.ai, self.pv = nn.Linear(16, D), nn.Linear(7, D), nn.Parameter(torch.randn(1, 3 * 64 + NA, D) * 0.02)
            self.b, self.vo, self.ao = nn.ModuleList([Block() for _ in range(8)]), nn.Linear(D, 16), nn.Linear(D, 7)
            self.n = nn.LayerNorm(D)
        if m == "cosmos_policy":                                                                                 # 1 image + 4 action frames + 4 image frames
            self.net, self.am = Video(frames=9), nn.Parameter(torch.randn(1, 4, 64, 16) * 0.3)
            self.register_buffer("pj", torch.randn(28, 1024) / 28 ** 0.5)
        if m == "motus":
            self.vi, self.ai, self.pv = nn.Linear(16, D), nn.Linear(7, D), nn.Parameter(torch.randn(1, 2 * 64, D) * 0.02)
            self.pa, self.b = nn.Parameter(torch.randn(1, NA, D) * 0.02), nn.ModuleList([MoT() for _ in range(7)])
            self.vo, self.ao = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 16)), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 7))
        if m == "ud_vla":
            self.te2, self.pv = nn.Embedding(512 + BIN + 2, D), nn.Parameter(torch.randn(1, 64 + 64 + NA * 7, D) * 0.02)
            self.b, self.vo, self.ao = nn.ModuleList([Block() for _ in range(8)]), nn.Linear(D, 512), nn.Linear(D, BIN)
            self.n = nn.LayerNorm(D)
        if m == "ceed_vla":
            self.e, self.pa = nn.Embedding(BIN + 1, D), nn.Parameter(torch.randn(1, NA * 7, D) * 0.02)
            self.b, self.o = nn.ModuleList([Block() for _ in range(8)]), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, BIN))
        if m == "fast_in_slow":
            self.b, self.q, self.head = nn.ModuleList([Block() for _ in range(8)]), nn.Parameter(torch.randn(1, 16, D) * 0.02), ActHead()
        if m in ("tracevla", "cogvla", "mole_vla"):
            self.b, self.q, self.ao = nn.ModuleList([Block() for _ in range(8)]), nn.Parameter(torch.randn(1, NA, D) * 0.02), mlp(D, 7)
        if m == "tracevla":
            self.tr, self.tp = nn.Linear(32, D), nn.Parameter(torch.randn(1, 64, D) * 0.02)
        if m == "mole_vla":
            self.ro = mlp(D, 8)
        if m == "cogvla":
            self.agg, self.film, self.gt = nn.ModuleList([Block(True) for _ in range(2)]), nn.Linear(D, 2 * D), nn.Parameter(torch.randn(1, 32, D) * 0.02)
            self.sc = nn.Linear(D, 1)
            nn.init.zeros_(self.film.weight)                                                                     # modulation starts at zero
            nn.init.zeros_(self.film.bias)

    # ---------------------------------------------------------------- shared parts
    def im(self, b, f=0):
        return self.i(torch.cat([b["z"][:, f], b["zw"][:, f]], 1)) + self.pi

    def feats(self, b, t=0.0, grad=False):
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            return self.one_step(b, t)

    def mem(self, hs):
        """memory of the action model: every fourth token of the hidden states of four video blocks"""
        if self.m in ("ge_act", "dit4dit"):
            return [r(h[:, ::4].flatten(1, 2)) for r, h in zip(self.rd, hs[1:5])]
        return torch.cat([hs[2][:, ::4].flatten(1, 2), hs[4][:, ::4].flatten(1, 2)], 1)

    def act(self, x, t, mem):
        """action transformer; with a list as memory block n reads video block n"""
        if not isinstance(mem, list):
            return self.head(x, t, mem)
        h, c = self.head.i(x) + self.head.p, self.head.t(temb(t))[:, None]
        for b, k in zip(self.head.b, mem):
            h = b(h, c, None, k)
        return self.head.o(h).float()

    def flow(self, fn, shape, dev, steps=10):
        x = torch.randn(shape, device=dev)
        for i in range(steps):
            x = x + fn(x, torch.full((shape[0],), i / steps, device=dev)) / steps
        return x

    @staticmethod
    def noisy(a):
        t, n = 1 - torch.rand(len(a), device=a.device) ** (1 / 1.5), torch.randn_like(a)
        k = t.view(-1, *[1] * (a.dim() - 1))
        return t, (1 - k) * n + k * a, a - n

    # ---------------------------------------------------------------- single-sequence and expert models
    def joint(self, b, xv, xa, tv, ta):
        """videovla / motus: velocities of two future frames (steps 8, 16) and of the actions"""
        c = self.task(b["t"])[:, None]
        if self.m == "videovla":
            h = torch.cat([self.vi(torch.cat([b["z"][:, 0], xv], 1)), self.ai(xa)], 1) + self.pv
            c = c + self.te(temb(tv))[:, None]
            for k in self.b:
                h = k(h, c)
            h = self.n(h)
            return self.vo(h[:, 64:192]).float(), self.ao(h[:, 192:]).float()
        xs = [self.im(b), self.vi(xv) + self.pv, self.ai(xa) + self.pa]
        cs = [c, c + self.te(temb(tv))[:, None], c + self.te(temb(ta))[:, None]]
        g = torch.cat([torch.full((x.shape[1],), k) for k, x in enumerate(xs)]).to(xa.device)
        mask = ~((g[:, None] == 0) & (g[None] > 0))                                                              # the understanding expert does not see noise
        for k in self.b:
            xs = k(xs, cs, mask)
        return self.vo(xs[1]).float(), self.ao(xs[2]).float()

    def write(self, a):
        """actions [B 16 7] -> 4 latent frames [B 4 64 16] (fixed random projection, unit variance)"""
        return (a.reshape(-1, 4, 28) @ self.pj).view(-1, 4, 64, 16)

    def read(self, z):
        return (z.flatten(2).float() @ torch.linalg.pinv(self.pj.float())).reshape(-1, NA, 7)

    def cosmos(self, b, x, t):
        c = self.task(b["t"])[:, None].expand(-1, 9, -1) + self.te(temb(torch.cat([torch.ones_like(t)[:, None], t[:, None].expand(-1, 8)], 1)))
        x = torch.cat([x[:, :4] + self.am.to(x.dtype), x[:, 4:]], 1)
        return self.net(torch.cat([b["z"][:, :1], x], 1), c)[:, 1:]

    def ud(self, b, ki, ka):
        h = self.te2(torch.cat([b["k"][:, 0], ki, ka], 1)) + self.pv
        g = torch.cat([torch.zeros(64), torch.ones(64), torch.full((NA * 7,), 2)]).to(h.device)
        c = self.task(b["t"])[:, None]
        for k in self.b:
            h = k(h, c, g[:, None] < g[None])                                                                    # free inside a group, forward between groups
        h = self.n(h)
        return self.vo(h[:, 64:128]).float(), self.ao(h[:, 128:]).float()

    def ar(self, b, k, blocks=None):
        """ceed_vla: logits of all action tokens from the shifted tokens k (causal)"""
        s = torch.cat([torch.full((len(k), 1), BIN, device=k.device), k[:, :-1]], 1)
        h, n = torch.cat([self.im(b), self.e(s) + self.pa], 1), 128 + NA * 7
        m = torch.triu(torch.ones(n, n, dtype=torch.bool, device=k.device), 1)
        m[:128, :128] = False
        for q in self.b:
            h = q(h, self.task(b["t"])[:, None], m)
        return self.o(h[:, 128:]).float()

    def fis(self, b, late):
        """slow features of an older frame (all blocks), fast pass of the last three blocks on the present frame"""
        c = self.task(b["t"])[:, None]
        h = self.i(torch.cat([b["zp"][:, late], b["zwp"][:, late]], 1)) + self.pi
        h = torch.cat([h, self.q.expand(len(h), -1, -1).to(h.dtype)], 1)
        for k in self.b[:5]:
            h = k(h, c)
        s = h[:, 128:]
        f = torch.cat([self.im(b), s], 1)
        for k in self.b[5:]:
            f = k(f, c)
        return f

    def one_pass(self, b, full=False):
        """tracevla, cogvla, mole_vla: action queries through the network -> actions, extra loss"""
        c, B = self.task(b["t"])[:, None], len(b["z"])
        h, q, ex = self.im(b), self.q.expand(B, -1, -1), 0.0
        if self.m == "tracevla":
            d = torch.cat([b["zp"][:, 1] - b["zp"][:, 0], b["z"][:, 0] - b["zp"][:, 1]], -1)
            h = torch.cat([h, self.tr(d) + self.tp], 1)
        if self.m == "cogvla":
            g, s = self.gt.expand(B, -1, -1), self.film(c)                                                       # 128 -> 32 tokens, modulated by the task
            h = h * (1 + s[..., :D]) + s[..., D:]
            v = F.avg_pool2d(h.reshape(B * 2, 8, 8, D).permute(0, 3, 1, 2).float(), 2).flatten(2).transpose(1, 2)          # start from 2 x 2 image regions
            g = F.layer_norm(v.reshape(B, 32, D), (D,)).to(h.dtype) + g
            for k in self.agg:
                g = k(g, c, None, h)
            h = g
        n = h.shape[1]
        x = torch.cat([h, q.to(h.dtype)], 1)
        if self.m == "mole_vla":
            p = torch.sigmoid(self.ro(h.mean(1).float() + c[:, 0]).float())
            keep = torch.zeros_like(p).scatter_(1, p.topk(4, 1).indices, 1.0)                                      # half of the layers
            w = torch.ones_like(p) if full else keep + p - p.detach()
        for i, k in enumerate(self.b):
            y = k(x, c)
            x = x + (y - x) * w[:, i, None, None].to(x.dtype) if self.m == "mole_vla" else y
            if self.m == "cogvla" and i == 3:                                                                    # keep the 16 tokens that fit the task best
                s = torch.sigmoid(self.sc(x[:, :n] * c).float())[..., 0]
                j = s.topk(n // 2, 1).indices[..., None]
                x = torch.cat([x[:, :n].gather(1, j.expand(-1, -1, D)) * (1 + s.gather(1, j[..., 0])[..., None] - s.gather(1, j[..., 0])[..., None].detach()).to(x.dtype),
                               x[:, n:]], 1)
        return self.ao(x[:, -NA:]).float(), ex

    # ---------------------------------------------------------------- training
    def loss(self, b):
        m, a = self.m, b["a"]
        vc = self.task(b["t"])[:, None].expand(-1, H + 1, -1)
        if m in VIDEO:
            v = self.vid_loss(b["z"][:, :1], b["z"][:, 1:], vc) if self.ph == 0 or m in ("videopolicy", "dit4dit") else 0.0
            if m in ("ge_act", "trivla") and self.ph == 0:
                return v
            t, x, y = self.noisy(a)
            k = self.mem(self.feats(b, 0.0, m == "dit4dit"))
            if m == "trivla":
                k = torch.cat([self.mx(k), self.enc(b, self.q.expand(len(a), -1, -1), self.b)], 1)
            return F.mse_loss(self.act(x, t, k), y) + v
        if m in ("videovla", "motus"):
            z = torch.cat([b["z"][:, 4], b["z"][:, 8]], 1)
            tv, xv, yv = self.noisy(z)
            if m == "videovla":                                                                                  # one noise level for both
                n = torch.randn_like(a)
                k = tv[:, None, None]
                ta, xa, ya = tv, (1 - k) * n + k * a, a - n
            else:
                ta, xa, ya = self.noisy(a)
            v, u = self.joint(b, xv, xa, tv, ta)
            return F.mse_loss(u, ya) + 0.5 * F.mse_loss(v, yv)
        if m == "cosmos_policy":
            t, x, y = self.noisy(torch.cat([self.write(a), b["z"][:, 2::2]], 1))
            o = self.cosmos(b, x, t)
            return F.mse_loss(o[:, :4], y[:, :4]) + 0.5 * F.mse_loss(o[:, 4:], y[:, 4:])
        if m == "ud_vla":
            ka, ki = self.bins(a), b["k"][:, 8]
            r = torch.cos(torch.rand(len(a), 1, device=a.device) * np.pi / 2).clamp_min(0.03)
            ma, mi = torch.rand(ka.shape, device=a.device) < r, torch.rand(ki.shape, device=a.device) < r
            ma[:, 0] = mi[:, 0] = True
            oi, oa = self.ud(b, torch.where(mi, 512 + BIN, ki), torch.where(ma, 512 + BIN + 1, ka + 512))
            return F.cross_entropy(oa[ma], ka[ma]) + 0.2 * F.cross_entropy(oi[mi], ki[mi])
        if m == "ceed_vla":
            k = self.bins(a)
            if self.ph == 0:
                return F.cross_entropy(self.ar(b, k).flatten(0, 1), k.flatten())
            with torch.no_grad():                                                                                # a state of the Jacobi trajectory and the next one
                s = torch.randint(BIN, k.shape, device=k.device)
                for _ in range(int(torch.randint(3, (1,)))):
                    s = self.ar(b, s).argmax(-1)
                nx = self.ar(b, self.ar(b, s).argmax(-1)).softmax(-1)
            o = self.ar(b, s)
            return F.kl_div(o.log_softmax(-1), nx, reduction="none").sum(-1).mean() + F.cross_entropy(o.flatten(0, 1), k.flatten()) + \
                0.5 * F.cross_entropy(self.ar(b, k).flatten(0, 1), k.flatten())
        if m == "fast_in_slow":
            return self.head.loss(a, self.fis(b, int(torch.randint(2, (1,)))))
        o, ex = self.one_pass(b)
        r = F.l1_loss(o, a) + ex
        if m == "mole_vla":
            f, _ = self.one_pass(b, True)
            r = r + F.l1_loss(f, a) + 0.5 * F.mse_loss(o, f.detach())
        return r

    # ---------------------------------------------------------------- test
    def predict(self, b):
        m, B, dev = self.m, len(b["z"]), b["z"].device
        if m in VIDEO:
            k = self.mem(self.feats(b))
            if m == "trivla":
                k = torch.cat([self.mx(k), self.enc(b, self.q.expand(B, -1, -1), self.b)], 1)
            return self.flow(lambda x, t: self.act(x, t, k), (B, NA, 7), dev)
        if m in ("videovla", "motus"):
            xv, xa = torch.randn(B, 128, 16, device=dev), torch.randn(B, NA, 7, device=dev)
            for i in range(16):
                t = torch.full((B,), i / 16, device=dev)
                v, u = self.joint(b, xv, xa, t, t)
                xv, xa = xv + v / 16, xa + u / 16
            return xa
        if m == "cosmos_policy":
            return self.read(self.flow(lambda x, t: self.cosmos(b, x, t), (B, 8, 64, 16), dev, 16)[:, :4])
        if m == "ud_vla":
            ki, ka = torch.full((B, 64), 512 + BIN, device=dev), torch.full((B, NA * 7), 512 + BIN + 1, device=dev)
            for i in range(8):
                oi, oa = self.ud(b, ki, ka)
                f = np.cos((i + 1) / 8 * np.pi / 2)
                for o, n in ((oi, 64), (oa, NA * 7)):
                    c, t = o.softmax(-1).max(-1)
                    left = int(f * n)
                    t = t + (512 if n != 64 else 0)
                    t = t.scatter(1, c.topk(left, 1, largest=False).indices, 512 + BIN + (n != 64)) if left else t
                    if n == 64:
                        ki = t
                    else:
                        ka = t
            return self.unbin(oa.softmax(-1)).view(B, NA, 7)
        if m == "ceed_vla":
            k = torch.full((B, NA * 7), BIN // 2, device=dev)
            for _ in range(6):                                                                                   # early exit: at most 6 parallel passes instead of 112
                o = self.ar(b, k)
                n = o.argmax(-1)
                if (n == k).float().mean() > 0.98:
                    break
                k = n
            return self.unbin(o.softmax(-1)).view(B, NA, 7)
        if m == "fast_in_slow":
            return self.head.sample(self.fis(b, 0))
        return self.one_pass(b)[0]


if __name__ == "__main__":
    R.Net, R.VQ, R.TWO = Net, ("ud_vla",), ("ge_act", "trivla", "ceed_vla")
    R.NOTES.clear()
    R.NOTES.update(NOTES)
    R.main()
