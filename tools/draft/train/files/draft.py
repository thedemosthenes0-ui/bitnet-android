"""The draft model: a narrow transformer that continues BitNet's hidden state.

Entry i of the context holds BitNet's residual at token i (after TAPS layers) and the embedding of token i+1, and predicts
token i+2. Later draft steps have no residual yet and take the draft's own output instead."""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
TAPS = (11, 23, 28); WINDOW = 256

def norm(x):
    x = x.float(); return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)

class Layer(nn.Module):
    def __init__(s, d, hd=64, kv=4, ff=3):
        super().__init__(); s.d, s.hd, s.nh, s.nk = d, hd, d // hd, kv
        s.q = nn.Linear(d, d, bias=False); s.kv = nn.Linear(d, 2 * kv * hd, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.gu = nn.Linear(d, 2 * ff * d, bias=False); s.dn = nn.Linear(ff * d, d, bias=False)
        s.n1 = nn.Parameter(torch.ones(d)); s.n2 = nn.Parameter(torch.ones(d))
        for m in (s.o, s.dn): nn.init.zeros_(m.weight)
    def split(s, x, rot):
        B, T, _ = x.shape; h = norm(x) * s.n1
        q = s.q(h).reshape(B, T, s.nh, s.hd).transpose(1, 2); k, v = s.kv(h).reshape(B, T, 2, s.nk, s.hd).permute(2, 0, 3, 1, 4)
        return rot(q), rot(k), v
    def rest(s, x, a):
        x = x + s.o(a); h = norm(x) * s.n2
        g, u = s.gu(h).chunk(2, -1); return x + s.dn(F.silu(g) * u)

class Draft(nn.Module):
    def __init__(s, d, layers, vocab, E):
        """vocab: ids of the tokens it can propose; E: BitNet's embedding table (frozen, shared)."""
        super().__init__(); s.cfg = dict(d=d, layers=layers, vocab=len(vocab))
        s.f = nn.Linear(2560 * len(TAPS), d, bias=False); s.e = nn.Linear(2560, d, bias=False); s.a = nn.Linear(d, d, bias=False)
        s.lay = nn.ModuleList([Layer(d) for _ in range(layers)]); s.nf = nn.Parameter(torch.ones(d)); s.head = nn.Linear(d, len(vocab), bias=False)
        sub = E[vocab].float(); _, V = torch.linalg.eigh(sub.T @ sub); P = V[:, -d:]  # main directions of the embeddings
        with torch.no_grad():
            s.head.weight.copy_(sub @ P); s.head.weight.mul_(3 / s.head.weight.norm(dim=1).mean()); s.e.weight.copy_(P.T / E.float().pow(2).mean().sqrt() * .5); s.f.weight.mul_(.5)
            s.f.weight[:, -2560:] += P.T * .7; s.a.weight.copy_(torch.eye(d) * .7)
    def rot(s, pos):
        inv = 1 / (10000. ** (torch.arange(0, 64, 2, device=pos.device) / 64)); t = pos.float()[:, None] * inv; c, n = t.cos(), t.sin()
        def f(x):
            a, b = x[..., :32].float(), x[..., 32:].float(); return torch.cat([a * c - b * n, b * c + a * n], -1).to(x.dtype)
        return f
    def context(s, feats, emb, pad):
        """Step 0 for every position: outputs [B,T,d], and each layer's K and V for the later steps."""
        B, T = feats[0].shape[:2]; ar = torch.arange(T, device=emb.device); rot = s.rot(ar); kv = []
        x = s.f(torch.cat([norm(f) for f in feats], -1)) + s.e(emb[:, :T].float())
        m = (((ar[:, None] >= ar) & (ar[:, None] - ar < WINDOW))[None] & pad[:, None] | torch.eye(T, dtype=torch.bool, device=emb.device))[:, None]
        for L in s.lay:
            q, k, v = L.split(x, rot); g = L.nh // L.nk; kv += [k, v]
            a = F.scaled_dot_product_attention(q.reshape(B, L.nk, g * T, L.hd), k, v, attn_mask=m.repeat(1, 1, g, 1)); x = L.rest(x, a.reshape(B, L.nh, T, L.hd).transpose(1, 2).reshape(B, T, L.d))
        return (norm(x) * s.nf, *kv)
    def step(s, j, o, e, at, m, *kv):
        """Step j of the starts at [B,P]: o = the last outputs [B,P,d], e = embedding of the token guessed last, m [B,1,1,P,T] what a start sees.
        kv: per layer K, V of the context, then K, V [B,nk,P,j-1,hd] of this start's own steps."""
        B, P = at.shape; x = s.a(o) + s.e(e.float()); new = []; t = (at + j).float()[:, None, :, None] / (10000. ** (torch.arange(0, 64, 2, device=at.device) / 64)); c, n = t.cos(), t.sin()
        def rot(x): a, b = x[..., :32].float(), x[..., 32:].float(); return torch.cat([a * c - b * n, b * c + a * n], -1).to(x.dtype)
        for li, L in enumerate(s.lay):
            k0, v0, ks, vs = kv[4 * li:4 * li + 4]; q, k, v = L.split(x, rot); ks, vs = torch.cat([ks, k[:, :, :, None]], 3), torch.cat([vs, v[:, :, :, None]], 3); new += [ks, vs]
            Q = q.reshape(B, L.nk, -1, P, L.hd); s0 = (Q @ k0[:, :, None].transpose(-1, -2)).float().masked_fill(~m, -1e9); s1 = torch.einsum('bngtd,bntjd->bngtj', Q, ks).float()
            p = (torch.cat([s0, s1], -1) / L.hd ** .5).softmax(-1).to(v0.dtype); T = k0.shape[2]; a = p[..., :T] @ v0[:, :, None] + torch.einsum('bngtj,bntjd->bngtd', p[..., T:], vs)
            x = L.rest(x, a.reshape(B, L.nh, P, L.hd).transpose(1, 2).reshape(B, P, L.d))
        return (norm(x) * s.nf, *new)
    def unroll(s, feats, emb, K, pad, at=None):
        """feats: [B,T,2560] per tap; emb [B,T+K,2560] embedding of token i+1; pad [B,T] valid entries.
        Runs the K guess steps of the start positions at [B,P] (default: all); returns K normed outputs [B,P,d]. Memory: one step at a time."""
        B, T = feats[0].shape[:2]; ck = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if torch.is_grad_enabled() else (lambda f, *a: f(*a)); ar = torch.arange(T, device=emb.device)
        if at is None: at = ar[None].expand(B, T)
        pick = lambda x, i: x.gather(1, i[..., None].expand(-1, -1, x.shape[-1])); o, *kv = ck(s.context, feats, emb, pad); outs = [pick(o, at)]
        m = ((at[..., None] >= ar) & (at[..., None] - ar < WINDOW) & pad[:, None] | (at[..., None] == ar))[:, None, None]; own = []
        for li, L in enumerate(s.lay): own += [x.gather(2, at[:, None, :, None].expand(-1, L.nk, -1, L.hd))[:, :, :, None][:, :, :, :0] for x in kv[2 * li:2 * li + 2]]
        for j in range(1, K):
            a = [y for li in range(len(s.lay)) for y in (*kv[2 * li:2 * li + 2], *own[2 * li:2 * li + 2])]; o, *own = ck(s.step, j, outs[-1], pick(emb, at + j), at, m, *a); outs.append(o)
        return outs
