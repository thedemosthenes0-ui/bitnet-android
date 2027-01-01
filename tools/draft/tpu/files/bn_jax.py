"""BitNet b1.58 2B4T in JAX (bf16), the same arithmetic as the phone engine. Parameters are stacked per layer for lax.scan."""
import jax, jax.numpy as jnp, numpy as np
from jax import lax
B16 = jnp.bfloat16

def load(path):
    import torch
    from safetensors import safe_open
    f = safe_open(path, 'pt'); g = lambda n: f.get_tensor(n).float().numpy()
    def w(n):
        p = f.get_tensor(n + '.weight'); return torch.cat([((p >> (2 * i)) & 3).to(torch.int8) - 1 for i in range(4)]), f.get_tensor(n + '.weight_scale').float().item()
    P = {k: [] for k in ('qkv', 'sc', 'o', 'so', 'gu', 'down', 'sd', 'n1', 'n2', 'n3', 'n4')}
    for l in range(30):
        b = f'model.layers.{l}.'; a, m = b + 'self_attn.', b + 'mlp.'
        (q, sq), (k, sk), (v, sv) = [w(a + c + '_proj') for c in 'qkv']; o, so = w(a + 'o_proj'); gt, _ = w(m + 'gate_proj'); up, _ = w(m + 'up_proj'); d, sd = w(m + 'down_proj')
        for k_, v_ in dict(qkv=torch.cat([q, k, v]).numpy(), sc=np.concatenate([np.full(2560, sq), np.full(640, sk), np.full(640, sv)]).astype(np.float32), o=o.numpy(), so=np.float32(so), gu=torch.cat([gt, up]).numpy(), down=d.numpy(), sd=np.float32(sd),
                n1=g(b + 'input_layernorm.weight'), n2=g(a + 'attn_sub_norm.weight'), n3=g(b + 'post_attention_layernorm.weight'), n4=g(m + 'ffn_sub_norm.weight')).items(): P[k_].append(v_)
    P = {k: np.stack(v) for k, v in P.items()}
    return dict(lay=P, E=g('model.embed_tokens.weight'), norm=g('model.norm.weight'))

def to_device(P):
    return dict(lay={k: jnp.asarray(v, B16 if v.dtype == np.int8 else jnp.float32) for k, v in P['lay'].items()}, E=jnp.asarray(P['E'], B16), norm=jnp.asarray(P['norm']))

def rms(x, w=None):
    x = x.astype(jnp.float32); y = x * lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-5); return y if w is None else y * w
def a8(x):
    s = jnp.maximum(jnp.abs(x).max(-1, keepdims=True), 1e-5); return jnp.round(x / s * 127).astype(B16), s / 127  # whole numbers up to 127 are exact in bf16
def fc(h, W):  # bf16 in, 32-bit sums
    return jnp.einsum('...k,nk->...n', h, W, preferred_element_type=jnp.float32)
INV = 1 / (500000.0 ** (np.arange(0, 128, 2) / 128))
def rope(x, pos):  # [B,h,T,128], pos [B,T]
    t = pos[:, None, :, None].astype(jnp.float32) * INV; c, n = jnp.cos(t), jnp.sin(t); a, b = x[..., :64], x[..., 64:]
    return jnp.concatenate([a * c - b * n, b * c + a * n], -1)

def layer(x, p, pos, mask, kv=None, start=None):
    """mask [B,T,S]. kv=(K,V) [B,5,S,128] with the new rows written at start [B]. Returns x and only the new rows (k,v): the caller writes them, so the cache never exists twice."""
    B, T, _ = x.shape; h, sc = a8(rms(x, p['n1'])); y = fc(h, p['qkv']) * sc * p['sc']
    q = rope(y[..., :2560].reshape(B, T, 20, 128).transpose(0, 2, 1, 3), pos).astype(B16)
    k = rope(y[..., 2560:3200].reshape(B, T, 5, 128).transpose(0, 2, 1, 3), pos).astype(B16); v = y[..., 3200:].reshape(B, T, 5, 128).transpose(0, 2, 1, 3).astype(B16)
    K, V = k, v
    if kv is not None:
        up = jax.vmap(lambda c, n, s: lax.dynamic_update_slice(c, n, (0, s, 0))); K, V = up(kv[0], k, start), up(kv[1], v, start)
    s = jnp.einsum('bhgtd,bhsd->bhgts', q.reshape(B, 5, 4, T, 128), K, preferred_element_type=jnp.float32) / 128 ** .5
    s = jax.nn.softmax(jnp.where(mask[:, None, None], s, -1e30), -1).astype(B16)
    a = jnp.einsum('bhgts,bhsd->bhgtd', s, V, preferred_element_type=jnp.float32).reshape(B, 20, T, 128).transpose(0, 2, 1, 3).reshape(B, T, 2560)
    h, sc = a8(rms(a, p['n2'])); x = x + fc(h, p['o']) * sc * p['so']
    h, sc = a8(rms(x, p['n3'])); u = fc(h, p['gu']) * .01; u = jnp.square(jax.nn.relu(u[..., :6912])) * u[..., 6912:]
    h, sc = a8(rms(u, p['n4'])); return x + fc(h, p['down']) * sc * p['sd'], (k.astype(B16), v)
