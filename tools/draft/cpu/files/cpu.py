import ctypes, os, subprocess, numpy as np, torch
from safetensors import safe_open
HERE = os.path.dirname(os.path.abspath(__file__))
class Net:
    def __init__(s, path, slots, S, tmp='/tmp'):
        so = tmp + '/bn.so'; subprocess.check_call(['gcc', '-O3', '-ffast-math', '-mavx2', '-mfma', '-mf16c', '-fopenmp', '-shared', '-fPIC', '-o', so, HERE + '/bn.c', '-lm'])
        s.c = ctypes.CDLL(so); f = safe_open(path, 'pt'); s.keep = []; P = ctypes.c_void_p; F = ctypes.c_float
        def ptr(a): s.keep.append(a); return P(a.ctypes.data)
        def w(names):
            r = []
            for n in names:
                p = f.get_tensor(n + '.weight'); r.append(torch.cat([(p >> (2 * i)) & 3 for i in range(4)]))
            return ptr(torch.cat(r).contiguous().numpy())
        sc = lambda n: F(f.get_tensor(n + '.weight_scale').float().item()); g = lambda n: ptr(f.get_tensor(n).float().numpy())
        for l in range(30):
            a, m, b = f'model.layers.{l}.self_attn.', f'model.layers.{l}.mlp.', f'model.layers.{l}.'
            s.c.set_layer(l, w([a + 'q_proj', a + 'k_proj', a + 'v_proj']), w([a + 'o_proj']), w([m + 'gate_proj', m + 'up_proj']), w([m + 'down_proj']), g(b + 'input_layernorm.weight'), g(a + 'attn_sub_norm.weight'),
                g(b + 'post_attention_layernorm.weight'), g(m + 'ffn_sub_norm.weight'), sc(a + 'q_proj'), sc(a + 'k_proj'), sc(a + 'v_proj'), sc(a + 'o_proj'), sc(m + 'down_proj'))
        E = f.get_tensor('model.embed_tokens.weight'); hs = torch.empty(128256); hw = torch.empty(128256, 2560, dtype=torch.int8)
        for i in range(0, 128256, 8192): e = E[i:i + 8192].float(); q = e.abs().amax(1).clamp(min=1e-9) / 127; hs[i:i + 8192] = q; hw[i:i + 8192] = (e / q[:, None]).round().to(torch.int8)
        s.c.init(ptr(hw.numpy()), ptr(hs.numpy()), g('model.norm.weight'), ptr(E.view(torch.uint16).numpy() if hasattr(torch, 'uint16') else E.view(torch.int16).numpy()), slots, S)
    def step(s, ids, slot, pos, want):
        I = lambda a: np.asarray(a, np.int32); a, b, c, d = I(ids), I(slot), I(pos), I(want); out = np.empty((len(d), 128256), np.float32); P = ctypes.c_void_p
        s.c.step(len(a), P(a.ctypes.data), P(b.ctypes.data), P(c.ctypes.data), len(d), P(d.ctypes.data), P(out.ctypes.data)); return out
