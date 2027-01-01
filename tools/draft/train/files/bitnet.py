"""BitNet b1.58 2B4T in fp16 for a T4, with the same arithmetic as the phone engine."""
import torch, torch.nn.functional as F
from safetensors import safe_open

def rms(x, w=None):
    x = x.float()
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5)
    return y if w is None else y * w

def a8(x):
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
    return (x / s * 127).round().div(127).half(), s

class BitNet:
    L, H, NH, NK, HD, I = 30, 2560, 20, 5, 128, 6912
    def __init__(s, path, dev):
        s.dev = dev
        f = safe_open(path, 'pt')
        def w(n):
            p = f.get_tensor(n + '.weight').to(dev); sc = f.get_tensor(n + '.weight_scale').float().item()
            return torch.cat([((p >> (2 * i)) & 3).to(torch.int8) - 1 for i in range(4)]).half(), sc
        g = lambda n: f.get_tensor(n).float().to(dev)
        s.E = g('model.embed_tokens.weight').half(); s.norm = g('model.norm.weight'); s.lay = []
        for l in range(s.L):
            P = f'model.layers.{l}.'
            (q, sq), (k, sk), (v, sv) = [w(P + f'self_attn.{c}_proj') for c in 'qkv']
            (gt, sg), (up, su) = w(P + 'mlp.gate_proj'), w(P + 'mlp.up_proj')
            sc = torch.cat([torch.full((2560,), sq), torch.full((640,), sk), torch.full((640,), sv)]).to(dev)
            s.lay.append(dict(qkv=torch.cat([q, k, v]), sc=sc, o=w(P + 'self_attn.o_proj'), gu=torch.cat([gt, up]), down=w(P + 'mlp.down_proj'), sgu=sg * sg * su,
                n1=g(P + 'input_layernorm.weight'), n2=g(P + 'self_attn.attn_sub_norm.weight'), n3=g(P + 'post_attention_layernorm.weight'), n4=g(P + 'mlp.ffn_sub_norm.weight')))
        inv = 1 / (500000.0 ** (torch.arange(0, 128, 2, device=dev) / 128))
        t = torch.arange(4096, device=dev)[:, None] * inv
        s.cos, s.sin = t.cos(), t.sin()

    def rope(s, x, pos):  # x [B,h,T,128], pos [B,T]
        c, n = s.cos[pos][:, None], s.sin[pos][:, None]
        a, b = x[..., :64].float(), x[..., 64:].float()
        return torch.cat([a * c - b * n, b * c + a * n], -1).half()

    def forward(s, ids, pos, mask, cache=None, at=0, taps=(), slot=None, lim=0):
        """mask: bool [B,1,T,S]. cache: (K,V) [L,B,5,S,128]. Returns the final hidden state (normed) and the tapped residuals.
        slot [B]: the cache rows of this batch; every row then writes at its own pos, and sees the first lim positions."""
        B, T = ids.shape
        x = F.embedding(ids, s.E).float(); out = []
        m4 = mask.expand(-1, -1, T, -1).repeat(1, 1, 4, 1)
        for l, p in enumerate(s.lay):
            h, sc = a8(rms(x, p['n1']))
            y = F.linear(h, p['qkv']).float() * sc * p['sc']
            q = s.rope(y[..., :2560].reshape(B, T, 20, 128).transpose(1, 2), pos)
            k = s.rope(y[..., 2560:3200].reshape(B, T, 5, 128).transpose(1, 2), pos)
            v = y[..., 3200:].reshape(B, T, 5, 128).transpose(1, 2).half()
            if slot is not None:
                for c, n in zip(cache, (k, v)): c[l][slot[:, None], :, pos] = n.transpose(1, 2)
                k, v = (c[l][:, :, :lim] if B == c.shape[1] else c[l][slot, :, :lim] for c in cache)
            elif cache is not None:
                cache[0][l][:, :, at:at + T] = k; cache[1][l][:, :, at:at + T] = v
                k, v = cache[0][l][:, :, :at + T], cache[1][l][:, :, :at + T]
            # the 4 query heads that share a key head become extra query rows: no copy of K and V
            a = F.scaled_dot_product_attention(q.reshape(B, 5, 4 * T, 128), k, v, attn_mask=m4).reshape(B, 20, T, 128).transpose(1, 2).reshape(B, T, 2560)
            h, sc = a8(rms(a, p['n2'])); x = x + F.linear(h, p['o'][0]).float() * sc * p['o'][1]
            h, sc = a8(rms(x, p['n3'])); u = F.linear(h, p['gu']).float() * sc
            u = F.relu(u[..., :6912]) ** 2 * u[..., 6912:] * p['sgu']
            h, sc = a8(rms(u, p['n4'])); x = x + F.linear(h, p['down'][0]).float() * sc * p['down'][1]
            if l in taps: out.append(x)
        return rms(x, s.norm).half(), out
