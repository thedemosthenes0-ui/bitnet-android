"""The draft model: a narrow transformer that continues BitNet's hidden state.

Entry i of the context holds BitNet's residual at token i (after TAPS layers) and the embedding of token i+1, and predicts
token i+2. Later draft steps have no residual yet and take the draft's own output instead."""
import torch, torch.nn as nn, torch.nn.functional as F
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
    def unroll(s, feats, emb, K, pad):
        """feats: [B,T,2560] per tap; emb [B,T+K,2560] embedding of token i+1; pad [B,T] valid entries.
        Runs the K draft steps of every start position at once; returns K normed outputs [B,T,d]."""
        B, T = feats[0].shape[:2]; dev = emb.device; ar = torch.arange(T, device=dev)
        x = s.f(torch.cat([norm(f) for f in feats], -1)) + s.e(emb[:, :T].float())
        m0 = ((ar[:, None] >= ar) & (ar[:, None] - ar < WINDOW))[None] & pad[:, None]; m0 = m0 | torch.eye(T, dtype=torch.bool, device=dev)
        outs = []; ctx = [None] * len(s.lay)
        for j in range(K):
            rot = s.rot(ar + j)
            if j: x = s.a(outs[-1]) + s.e(emb[:, j:j + T].float())
            for li, L in enumerate(s.lay):
                q, k, v = L.split(x, rot); g = L.nh // L.nk
                if j == 0:
                    ctx[li] = [k, v, [], []]
                    a = F.scaled_dot_product_attention(q.reshape(B, L.nk, g * T, L.hd), k, v, attn_mask=m0[:, None].repeat(1, 1, g, 1))
                else:
                    k0, v0, ks, vs = ctx[li]; ks.append(k); vs.append(v); Q = q.reshape(B, L.nk, g, T, L.hd)
                    s0 = (Q.reshape(B, L.nk, g * T, L.hd) @ k0.transpose(2, 3)).reshape(B, L.nk, g, T, T).float().masked_fill(~m0[:, None, None], -1e9)
                    KS, VS = torch.stack(ks, 3), torch.stack(vs, 3)  # [B,nk,T,j,hd]: what this very start has drafted so far
                    s1 = torch.einsum('bngtd,bntjd->bngtj', Q, KS).float()
                    p = (torch.cat([s0, s1], -1) / L.hd ** .5).softmax(-1).to(v0.dtype)
                    a = p[..., :T] @ v0[:, :, None] + torch.einsum('bngtj,bntjd->bngtd', p[..., T:], VS)
                a = a.reshape(B, L.nh, T, L.hd).transpose(1, 2).reshape(B, T, L.d)
                x = L.rest(x, a)
            outs.append(norm(x) * s.nf)
        return outs
