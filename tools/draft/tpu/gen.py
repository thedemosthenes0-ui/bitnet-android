"""Targeted conversations (scen.py) on a TPU: continuous batching, SL slots per chip. Output conv*.npz (toks, lens, mask, temp, cat)."""
import os, sys, time, json, random
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, jax, jax.numpy as jnp, scen
from jax import lax
from functools import partial
from bn_jax import *
J = json.load(open(FILES + '/job.json')) if os.path.exists(FILES + '/job.json') else {}
OUT = os.environ.get('KJOB_OUT', '.'); EOT = 128009; T0 = time.time(); N = jax.local_device_count(); TEST = 'MODEL' in os.environ
SL, S, NEW, G, PR, PT = (4, 640, 48, 8, 2, 128) if TEST else (72, 1408, 640, 32, 12, 256); HEAD = S - PT
if TEST:
    path = os.environ['MODEL']; tk = os.path.dirname(path) + '/tokenizer.json'
    D = dict(topic=['mitochondria'], mmlu=[], math=['Tom has 3 apples and eats 1. How many are left?'], sci=['What is a gas?'], ctx=['Water is a liquid. ' * 40], human=['Give me a tip.'], marco=[dict(query='what is rba', passages=dict(url=['http://a.b/c'] * 3, passage_text=['Results-Based Accountability is a way of thinking. ' * 5] * 3))])
else:
    from huggingface_hub import hf_hub_download
    R = 'microsoft/bitnet-b1.58-2B-4T'; path = hf_hub_download(R, 'model.safetensors'); tk = hf_hub_download(R, 'tokenizer.json'); D = scen.split(scen.load(), False)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(tk); tok = tok if hasattr(tok, 'encode') else tok.compile()
P = load(path)
if TEST: P['lay'] = {k: v[:int(os.environ.get('LAY', 30))] for k, v in P['lay'].items()}
NL = len(P['lay']['so']); print('loaded', round(time.time() - T0), jax.devices()[:1], N, flush=True)
DEV = jax.local_devices(); W = jax.pmap(lambda i, p: p, in_axes=(0, None))(jnp.arange(N), to_device(P)) if N > 1 else jax.tree.map(lambda a: a[None], to_device(P))
def sample(lo, t, key):
    v, ix = lax.top_k(lo, 40); g = ix[:, 0]; p = jax.nn.softmax(v / jnp.maximum(t, .1)[:, None], -1); c = jnp.cumsum(p, -1) - p
    return jnp.where(t == 0, g, jnp.take_along_axis(ix, jax.random.categorical(key, jnp.where(c > jnp.where(t < .8, .9, .95)[:, None], -1e9, jnp.log(p + 1e-12)))[:, None], 1)[:, 0])
def run(W, x, pos, mask, K, V, start):
    def f(x, a): x, kv = layer(x, a[0], pos, mask, (a[1], a[2]), start); return x, kv
    x, (K, V) = lax.scan(f, x, (W['lay'], K, V)); return x, K, V
def put(C, slot, pos, new):  # new [layers,B,5,T,128] into C [layers,slots,5,S,128], in place
    return C.at[:, slot[:, None], :, pos].set(new.transpose(1, 3, 0, 2, 4), mode='drop')
@partial(jax.pmap, donate_argnums=(1, 2))
def prefill(W, K, V, slot, ids, start, n, t, key):  # PR rows of PT tokens, written into their slots
    pos = start[:, None] + jnp.arange(PT); k0, v0 = K[:, slot], V[:, slot]
    x, k, v = run(W, W['E'][ids].astype(jnp.float32), pos, jnp.arange(S) <= pos[..., None], k0, v0, start)
    h = rms(x[jnp.arange(PR), jnp.maximum(n - 1, 0)], W['norm']).astype(B16); ok = (n > 0)
    slot = jnp.where(ok, slot, SL + 7)  # unused rows are dropped
    return put(K, slot, pos, k), put(V, slot, pos, v), sample(fc(h, W['E']), t, key)
@partial(jax.pmap, donate_argnums=(1, 2))
def decode(W, K, V, ids, pos, live, t, key):  # G tokens for every live slot
    def f(c, key):
        K, V, ids, pos, live = c
        x, k, v = run(W, W['E'][ids][:, None].astype(jnp.float32), pos[:, None], (jnp.arange(S) <= pos[:, None])[:, None], K, V, pos)
        K, V = put(K, jnp.arange(SL), pos[:, None], k), put(V, jnp.arange(SL), pos[:, None], v)
        y = sample(fc(rms(x[:, 0], W['norm']).astype(B16), W['E']), t, key); nl = live & (y != EOT) & (y != 128001) & (pos + 2 < HEAD)
        return (K, V, jnp.where(live, y, ids), jnp.where(live, pos + 1, pos), nl), jnp.where(live, y, -1)
    (K, V, *_), y = lax.scan(f, (K, V, ids, pos, live), jax.random.split(key, G)); return K, V, y
K = jnp.zeros((N, NL, SL, 5, S, 128), B16); V = jnp.zeros_like(K)
if N > 1: K, V = jax.pmap(lambda a: a)(K), jax.pmap(lambda a: a)(V)
r = random.Random(J.get('seed', 1)); cats = list(scen.CATS); w = list(scen.CATS.values()); key = jax.random.PRNGKey(J.get('seed', 1)); fin = []; part = total = 0
def new():
    while True:
        c = scen.Conv(r.choices(cats, w)[0], r, D); ids = [128000] + scen.encode(tok, c.turns)
        if len(ids) < HEAD - 200: return dict(c=c, ids=ids, mask=[0] * len(ids), done=0, start=len(ids))
slots = [[new() for _ in range(SL)] for _ in range(N)]
def add(d, i, x):
    """One new token of slot i; returns False when the slot has to wait for a prefill."""
    global total
    s = slots[d][i]; s['ids'].append(x); s['mask'].append(1); total += 1; e = None
    if x not in (EOT, 128001) and len(s['ids']) - s['start'] < NEW and len(s['ids']) < HEAD: return True
    if x == EOT: e = s['c'].more(tok.decode(s['ids'][s['start']:-1], skip_special_tokens=True))
    if e: e = scen.encode(tok, e)
    if e and len(s['ids']) + len(e) < HEAD - 200: s['ids'] += e; s['mask'] += [0] * len(e); s['start'] = len(s['ids'])
    else: fin.append(s); slots[d][i] = new()
    return False
def save():
    global fin, part
    if fin: np.savez_compressed(f"{OUT}/conv{J.get('seed', 1)}_{part}.npz", toks=np.concatenate([np.array(f['ids'], np.int32) for f in fin]), mask=np.concatenate([np.array(f['mask'], np.uint8) for f in fin]), lens=np.array([len(f['ids']) for f in fin]), temp=np.array([f['c'].temp for f in fin], np.float32), cat=np.array([f['c'].cat for f in fin]))
    fin = []; part += 1
t0 = last = ls = time.time(); tp = td = 0; rounds = 0
if TEST:  # same numbers as the CPU reference (all 30 layers only)
    ref = json.load(open(os.path.dirname(path) + '/ref.json')); i = jnp.array(ref['ids'])[None]; T = i.shape[1]; W0 = jax.tree.map(lambda a: a[0], W)
    x = W0['E'][i].astype(jnp.float32); m = jnp.tril(jnp.ones((1, T, T), bool)); x, _ = lax.scan(lambda x, p: (layer(x, p, jnp.arange(T)[None], m)[0], 0.), x, W0['lay']); am = np.array(fc(rms(x, W0['norm']).astype(B16), W0['E']).argmax(-1))[0]; print('CHECK', (am == np.array(ref['argmax'])).sum(), '/', T, flush=True)
while time.time() - t0 < J.get('minutes', 0.5) * 60:
    a = time.time()
    while True:  # prefill everything that waits
        job = [sorted((i for i in range(SL) if slots[d][i]['done'] < len(slots[d][i]['ids']) - 1 or slots[d][i]['done'] == 0), key=lambda i: slots[d][i]['done'])[:PR] for d in range(N)]
        if max(map(len, job)) == 0 or (rounds and min(map(len, job)) < PR // 3 and sum(map(len, job)) < N * 2): break
        sl, ids, st, n, t = np.zeros((N, PR), np.int32), np.zeros((N, PR, PT), np.int32), np.zeros((N, PR), np.int32), np.zeros((N, PR), np.int32), np.zeros((N, PR), np.float32)
        for d in range(N):
            for j, i in enumerate(job[d]): s = slots[d][i]; c = s['ids'][s['done']:s['done'] + PT]; sl[d, j], st[d, j], n[d, j], t[d, j] = i, s['done'], len(c), s['c'].temp; ids[d, j, :len(c)] = c
        key, k = jax.random.split(key); K, V, y = prefill(W, K, V, sl, ids, st, n, t, jax.random.split(k, N)); y = np.array(y)
        for d in range(N):
            for j, i in enumerate(job[d]):
                s = slots[d][i]; s['done'] += int(n[d, j])
                if s['done'] == len(s['ids']): add(d, i, int(y[d, j]))
    b = time.time(); tp += b - a; rounds += 1
    live = np.array([[0 < s['done'] == len(s['ids']) - 1 for s in q] for q in slots]); ids = np.array([[s['ids'][-1] for s in q] for q in slots], np.int32); pos = np.array([[len(s['ids']) - 1 for s in q] for q in slots], np.int32); pos = np.where(live, pos, np.array([[s['done'] for s in q] for q in slots])).astype(np.int32)
    t = np.array([[s['c'].temp for s in q] for q in slots], np.float32); key, k = jax.random.split(key); K, V, y = decode(W, K, V, ids, pos, live, t, jax.random.split(k, N)); y = np.array(y)
    for d in range(N):
        for i in np.flatnonzero(live[d]):
            s = slots[d][i]
            for x in y[d, :, i]:
                if x < 0: break
                s['done'] += 1
                if not add(d, i, int(x)): break
    td += time.time() - b
    if time.time() - last > (60 if not TEST else 10): last = time.time(); print(f'{total / 1e6:.3f}M new tokens, {total / (last - t0):.0f} tok/s, prefill {tp:.0f} s, decode {td:.0f} s, live {live.mean():.2f}, {len(fin)} waiting to be saved', flush=True)
    if time.time() - ls > 600: ls = time.time(); save()
save(); print('done', total, flush=True)
