"""Distils the draft model on a TPU. Same model and loss as ../train (see files/draft.py there), scored per use case on the exams."""
import os, sys, time, json, math, glob, random
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from functools import partial
from bn_jax import *
J = json.load(open(FILES + '/job.json')); OUT = os.environ.get('KJOB_OUT', '.'); T0 = time.time(); TEST = 'MODEL' in os.environ
K = 7; WIN = 256; TAPS = (11, 23, 28); HD_ = 64; NK_ = 4; CFG = J.get('cfg', [[1024, 1], [1280, 2]]); VD = J.get('vd', 16384); LR = J.get('lr', 5e-4); NP = J.get('np', 1024)
BUCK = J.get('buckets', [[384, 32], [768, 16], [1152, 10]]); HOURS = J['hours']; N = jax.local_device_count(); EOT = 128009

def read(pat):
    S = []
    for p in sorted(glob.glob(FILES + '/' + pat)):
        z = np.load(p); o = 0
        for i, L in enumerate(z['lens']):
            t = z['toks'][o:o + L]
            if 'mask' in z: m = z['mask'][o:o + L].astype(bool)
            else: m = np.zeros(L, bool); m[z['plen'][i]:] = True
            o += L
            if L <= BUCK[-1][0] and m.sum() > 1: S.append((t, m, float(z['temp'][i]), str(z['cat'][i]) if 'cat' in z else 'general'))
    return S

# ---- the draft model: parameters are (out, in) float32
def nrm(x): x = x.astype(jnp.float32); return x * lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
def li(w, x): return jnp.einsum('...k,nk->...n', x.astype(B16), w.astype(B16), preferred_element_type=jnp.float32)
def init(d, layers, sub, E, rs):
    _, V = np.linalg.eigh(sub.T @ sub); P = V[:, -d:].astype(np.float32); u = lambda o, i: rs.uniform(-1, 1, (o, i)).astype(np.float32) * (1 / i) ** .5
    hw = sub @ P; hw *= 3 / np.linalg.norm(hw, axis=1).mean(); f = u(d, 7680) * .5; f[:, -2560:] += P.T * .7
    p = {'f.weight': f, 'e.weight': P.T / np.sqrt((E ** 2).mean()) * .5, 'a.weight': np.eye(d, dtype=np.float32) * .7, 'nf': np.ones(d, np.float32), 'head.weight': hw}
    for l in range(layers): p |= {f'lay.{l}.q.weight': u(d, d), f'lay.{l}.kv.weight': u(2 * NK_ * HD_, d), f'lay.{l}.o.weight': np.zeros((d, d), np.float32), f'lay.{l}.gu.weight': u(6 * d, d), f'lay.{l}.dn.weight': np.zeros((d, 3 * d), np.float32), f'lay.{l}.n1': np.ones(d, np.float32), f'lay.{l}.n2': np.ones(d, np.float32)}
    return p
DINV = 1 / (10000. ** (np.arange(0, 64, 2) / 64))
def drot(x, pos):
    t = pos[:, None] * DINV; c, n = jnp.cos(t), jnp.sin(t); a, b = x[..., :32], x[..., 32:]; return jnp.concatenate([a * c - b * n, b * c + a * n], -1)
def unroll(p, d, layers, feats, emb, pad):
    """feats [B,T,7680] normed; emb [B,T+K,2560]: embedding of token i+1. Yields K outputs [B,T,d]."""
    B, T = feats.shape[:2]; ar = jnp.arange(T); m0 = ((ar[:, None] >= ar) & (ar[:, None] - ar < WIN))[None] & pad[:, None] | jnp.eye(T, dtype=bool); nh = d // HD_; g = nh // NK_
    def one(p, x, j, ctx):
        new = []
        for l in range(layers):
            L = f'lay.{l}.'; h = nrm(x) * p[L + 'n1']; q = drot(li(p[L + 'q.weight'], h).reshape(B, T, nh, HD_).transpose(0, 2, 1, 3), ar + j).reshape(B, NK_, g, T, HD_)
            kv = li(p[L + 'kv.weight'], h).reshape(B, T, 2, NK_, HD_).transpose(2, 0, 3, 1, 4); k, v = drot(kv[0], ar + j), kv[1]; new.append((k, v))
            if j == 0: k0, v0, old = k, v, []
            else: k0, v0 = ctx[0][l]; old = [c[l] for c in ctx[1:]] + [(k, v)]
            s = jnp.where(m0[:, None, None], jnp.einsum('bngtd,bnsd->bngts', q, k0), -1e30)
            if old: KS, VS = jnp.stack([o[0] for o in old], 3), jnp.stack([o[1] for o in old], 3); s = jnp.concatenate([s, jnp.einsum('bngtd,bntjd->bngtj', q, KS)], -1)
            w = jax.nn.softmax(s / HD_ ** .5, -1); a = jnp.einsum('bngts,bnsd->bngtd', w[..., :T], v0)
            if old: a = a + jnp.einsum('bngtj,bntjd->bngtd', w[..., T:], VS)
            x = x + li(p[L + 'o.weight'], a.reshape(B, nh, T, HD_).transpose(0, 2, 1, 3).reshape(B, T, d)); gu = li(p[L + 'gu.weight'], nrm(x) * p[L + 'n2'])
            x = x + li(p[L + 'dn.weight'], jax.nn.silu(gu[..., :3 * d]) * gu[..., 3 * d:])
        return nrm(x) * p['nf'], new
    one = jax.checkpoint(one, static_argnums=(2,)); x = li(p['f.weight'], feats) + li(p['e.weight'], emb[:, :T]); ctx, outs = [], []
    for j in range(K):
        if j: x = li(p['a.weight'], outs[-1]) + li(p['e.weight'], emb[:, j:j + T])
        o, c = one(p, x, j, ctx); outs.append(o); ctx.append(c)
    return outs
def teacher(W, ids):
    B, T = ids.shape; m = jnp.broadcast_to(jnp.tril(jnp.ones((T, T), bool)), (B, T, T)); pos = jnp.broadcast_to(jnp.arange(T), (B, T)); NL = W['lay']['so'].shape[0]; tp = [min(t, NL - 1) for t in TAPS]
    x = W['E'][ids].astype(jnp.float32); out = []; a = 0
    for t in tp + [NL - 1]:  # scan between the taps, so that only three residuals are kept
        if t + 1 > a: x, _ = lax.scan(lambda x, p: (layer(x, p, pos, m)[0], None), x, jax.tree.map(lambda v: v[a:t + 1], W['lay'])); a = t + 1
        out.append(x)
    return rms(x, W['norm']), lax.stop_gradient(jnp.concatenate([nrm(o) for o in out[:3]], -1)).astype(B16)
def embs(W, ids): return W['E'][jnp.pad(ids[:, 1:], ((0, 0), (0, K + 1)))]

def loss_fn(p, d, l, W, Es, h, feats, emb, pad, res, key):
    B, T = pad.shape; tot = 0.; outs = unroll(p, d, l, feats, emb, pad); hp = jnp.pad(h, ((0, 0), (0, K + 1), (0, 0))); rp = jnp.pad(res, ((0, 0), (0, K + 2)))
    for j, o in enumerate(outs):
        key, k = jax.random.split(key); ok = (rp[:, j + 2:j + 2 + T] & pad).reshape(-1); v, ix = lax.top_k(jnp.where(ok, jax.random.uniform(k, ok.shape), -1.), NP); w = (v >= 0).astype(jnp.float32)
        tl = lax.stop_gradient(li(Es, hp[:, j + 1:j + 1 + T].reshape(B * T, -1)[ix])); q = .5 * jax.nn.softmax(tl, -1) + .5 * jax.nn.one_hot(tl.argmax(-1), tl.shape[-1])
        tot = tot - .9 ** j * ((q * jax.nn.log_softmax(li(p['head.weight'], o.reshape(B * T, -1)[ix]), -1)).sum(-1) * w).sum() / jnp.maximum(w.sum(), 1)
    return tot / sum(.9 ** j for j in range(K))
def adam(p, g, m, v, t, lr):
    gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g))); s = jnp.minimum(1, 1 / (gn + 1e-6)); g = jax.tree.map(lambda x: x * s, g)
    m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g); v = jax.tree.map(lambda a, b: .95 * a + .05 * b * b, v, g); a, b = 1 - .9 ** t, 1 - .95 ** t
    return jax.tree.map(lambda p, m, v: p - lr * (m / a / (jnp.sqrt(v / b) + 1e-8) + .01 * p * (p.ndim > 1)), p, m, v), m, v
@partial(jax.pmap, axis_name='i', donate_argnums=(0,))
def step(st, W, Es, ids, pad, res, key, lr, dec):
    h, feats = teacher(W, ids); emb = embs(W, ids); out = []; ls = []
    for (d, l), (p, m, v, e, t) in zip(CFG, st):
        L, g = jax.value_and_grad(loss_fn)(p, d, l, W, Es, h, feats, emb, pad, res, key); g = lax.pmean(g, 'i'); ok = jnp.isfinite(L) & jnp.isfinite(sum(jnp.sum(x) for x in jax.tree.leaves(g)))
        q, m2, v2 = adam(p, g, m, v, t + 1, lr); pick = lambda a, b: jax.tree.map(lambda x, y: jnp.where(ok, x, y), a, b); p, m, v = pick(q, p), pick(m2, m), pick(v2, v)
        e = jax.tree.map(lambda a, b: a * dec + b * (1 - dec), e, p); out.append((p, m, v, e, t + 1)); ls.append(lax.pmean(L, 'i'))
    return out, jnp.stack(ls)
@jax.pmap
def accept(es, W, vocab, ids, pad):
    """For each start position: how many drafts in a row are what BitNet wrote."""
    h, feats = teacher(W, ids); emb = embs(W, ids); T = ids.shape[1]; pi = jnp.pad(ids, ((0, 0), (0, K + 2)), constant_values=-1); r = []
    for (d, l), p in zip(CFG, es): r.append(jnp.cumsum(jnp.cumprod(jnp.stack([(vocab[li(p['head.weight'], o).argmax(-1)] == pi[:, j + 2:j + 2 + T]) for j, o in enumerate(unroll(p, d, l, feats, emb, pad))], -1).astype(jnp.int32), -1), -1))
    return jnp.stack(r)

def pack(c, T, B):
    ids, pad, res = np.zeros((B, T), np.int32), np.zeros((B, T), bool), np.zeros((B, T), bool)
    for i, (t, m, *_) in enumerate(c): L = len(t); ids[i, :L] = t; pad[i, :L] = True; res[i, :L] = m
    return ids, pad, res
def bucket(s): return next(i for i, (T, _) in enumerate(BUCK) if len(s[0]) <= T)
def evaluate(es, W, vocab, exam):
    st = [{} for _ in CFG]
    for bi, (T, B) in enumerate(BUCK):
        c = [s for s in exam if bucket(s) == bi]
        for a in range(0, len(c), B * N):
            g = c[a:a + B * N]; x = [pack(g[i * B:(i + 1) * B], T, B) for i in range(N)]; A = np.array(accept(es, W, vocab, np.stack([y[0] for y in x]), np.stack([y[1] for y in x])))  # [N,model,B,T,K]
            for n, (t, m, tmp, cat) in enumerate(g):
                L = len(t); edge = np.flatnonzero(m & ~np.concatenate([[False], m[:-1]])); ends = np.flatnonzero(m & ~np.concatenate([m[1:], [False]]))
                for mi in range(len(CFG)):
                    acc = A[n // B, mi, n % B]
                    for s0, e0 in zip(edge, ends):  # each answer: walk from pass to pass
                        for k in (1, 2, 3, 4, 5, 7):
                            i = s0 - 1
                            while i + 2 <= e0:
                                w = min(1 + int(acc[i, k - 1]), e0 - 1 - i); i += 1 + int(acc[i, k - 1])
                                for key in ('ALL', cat, 'greedy' if tmp == 0 else f't{tmp:.1f}'): q = st[mi].setdefault(key, {}).setdefault(k, [0, 0]); q[0] += max(w, 1); q[1] += 1
    return st
def main():
    global CFG
    S, exam = read('conv*.npz') + read('gen*.npz'), read('exam*.npz'); rnd = random.Random(1); rnd.shuffle(S)
    if not exam: exam, S = S[:200], S[200:]
    exam = exam[:J.get('exam', 1500)]; cnt = np.zeros(128256, np.int64)
    for t, m, *_ in S: np.add.at(cnt, t[m], 1)
    for i in range(256): cnt[i] += 1
    o = np.argsort(-cnt, kind='stable'); vocab = np.sort(o[:VD]).astype(np.int32); cv = np.cumsum(cnt[o]) / cnt.sum(); ex = np.concatenate([t[m] for t, m, *_ in exam])
    print(len(S), 'conversations', f'{cnt.sum() / 1e6:.2f}M written tokens; exam {len(exam)}, {len(ex)} tokens; vocab coverage', {v: round(float(cv[v - 1]), 4) for v in (8192, 16384, 32768)}, 'of the exam', round(float(np.isin(ex, vocab).mean()), 4), flush=True)
    path = os.environ.get('MODEL')
    if not path: from huggingface_hub import hf_hub_download; path = hf_hub_download('microsoft/bitnet-b1.58-2B-4T', 'model.safetensors')
    P = load(path)
    if TEST: P['lay'] = {k: v[:2] for k, v in P['lay'].items()}
    E = P['E']; sub = E[vocab]; rs = np.random.default_rng(0); rep = lambda t: jax.pmap(lambda i, q: q, in_axes=(0, None))(jnp.arange(N), t); st = []
    for d, l in CFG: p = init(d, l, sub, E, rs); z = jax.tree.map(np.zeros_like, p); st.append((p, z, z, p, np.int32(0)))
    st = rep(st); W = rep(to_device(P)); Es = rep(jnp.asarray(sub, B16)); voc = rep(jnp.asarray(vocab)); del P; print('ready', round(time.time() - T0), 's on', N, jax.devices()[0].platform, flush=True)
    by = [[s for s in S if bucket(s) == i] for i in range(len(BUCK))]; w = [len(b) / (B * N) for b, (_, B) in zip(by, BUCK)]; ptr = [0] * len(BUCK); key = jax.random.PRNGKey(0); t0 = time.time(); n = 0; nx = 0.; logs = []
    print('steps per epoch', sum(w), flush=True)
    def save():
        from safetensors.numpy import save_file
        for (d, l), s in zip(CFG, st): save_file({k: np.array(v[0]).astype(np.float16) for k, v in s[3].items()} | {'vocab': vocab}, f'{OUT}/draft_d{d}_l{l}.safetensors')
    while True:
        fr = (time.time() - t0) / (HOURS * 3600)
        if fr >= nx or fr >= 1:
            nx = fr + J.get('every', .05); r = evaluate([s[3] for s in st], W, voc, exam); save()
            for (d, l), q in zip(CFG, r): print(f'EVAL {fr:.2f} step {n} d{d} l{l}: ' + '; '.join(f"{c} " + ' '.join(f'{v[0] / max(1, v[1]):.2f}' for k, v in sorted(x.items())) for c, x in sorted(q.items())), flush=True)
            if fr >= 1: break
        b = rnd.choices(range(len(BUCK)), w)[0]; T, B = BUCK[b]; c = []
        while len(c) < B * N:
            if ptr[b] >= len(by[b]): rnd.shuffle(by[b]); ptr[b] = 0
            c.append(by[b][ptr[b]]); ptr[b] += 1
        x = [pack(c[i * B:(i + 1) * B], T, B) for i in range(N)]; key, k = jax.random.split(key); lr = LR * min(1, (n + 1) / 300) * (.5 + .5 * math.cos(math.pi * min(1, fr))) + 1e-6
        st, L = step(st, W, Es, *[np.stack([y[i] for y in x]) for i in range(3)], jax.random.split(k, N), np.full(N, lr, np.float32), np.full(N, min(.9995, n / (n + 30)), np.float32)); n += 1; logs.append(L[0])
        if n % 100 == 0 or n in (1, 10): print(f'step {n} {fr:.3f} loss', np.round(np.mean([np.array(q) for q in logs], 0), 3), f'{(time.time() - t0) / n:.3f} s/step', flush=True); logs = []
    print('done', n, flush=True)
main()
