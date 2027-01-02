"""Targeted conversations (scen.py) on the GPUs of a session: continuous batching, SL slots per GPU. Output conv*.npz (toks, lens, mask, temp, cat)."""
import os, sys
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import time, json, random
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, torch, torch.nn.functional as F, torch.multiprocessing as mp, scen
from tokenizers import Tokenizer
from bitnet import BitNet
J = json.load(open(FILES + '/job.json')); OUT = os.environ.get('KJOB_OUT', '.'); EOT = 128009; TEST = 'MODEL' in os.environ
SL, S, NEW, G, PR, PT = (4, 640, 48, 8, 2, 128) if TEST else (80, 1280, 576, 32, 10, 256); HEAD = S - PT

def work(rank, path, tk, D):
    T0 = time.time(); dev = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'; seed = J['seed'] * 10 + rank; torch.manual_seed(seed); torch.set_grad_enabled(False)
    tok = Tokenizer.from_file(tk); tok = tok if hasattr(tok, 'encode') else tok.compile()
    if TEST: BitNet.L = int(os.environ.get('LAY', 2))
    m = BitNet(path, dev); C = [torch.zeros(m.L, SL, 5, S, 128, dtype=torch.half, device=dev) for _ in range(2)]; ar = torch.arange(S, device=dev); allsl = torch.arange(SL, device=dev)
    if not TEST:
        ref = json.load(open(FILES + '/ref.json')); i = torch.tensor(ref['ids'], device=dev)[None]; T = i.shape[1]; h, _ = m.forward(i, torch.arange(T, device=dev)[None], torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None, None])
        ok = (F.linear(h, m.E)[0].argmax(-1).cpu() == torch.tensor(ref['argmax'])).sum().item(); print('CHECK', rank, ok, '/', T, flush=True); assert ok > .95 * T
    def sample(h, t):
        v, ix = F.linear(h, m.E).float().topk(40, -1); p = (v / t.clamp(min=.1)[:, None]).softmax(-1); c = p.cumsum(-1) - p; p = p.masked_fill(c > torch.where(t < .8, .9, .95)[:, None], 0)
        return torch.where(t == 0, ix[:, 0], ix.gather(1, torch.multinomial(p, 1))[:, 0])
    g = lambda x: torch.as_tensor(x, device=dev)
    end = len(tok.encode("Assistant: ", add_special_tokens=False).ids); pre = []  # the long tool prompt is read once per date
    for d in scen.DATES:
        p = ([128000] + scen.encode(tok, [("System", scen.SYS.format(d) + scen.TOOLS)] + scen.EX))[:-end]; n = len(p); i = g([p]); kv = [torch.zeros(m.L, 1, 5, n, 128, dtype=torch.half, device=dev) for _ in range(2)]
        m.forward(i, ar[None, :n], (ar[:n] <= ar[:n, None])[None, None], kv); pre.append((p, kv))
    def prefill(sl, ids, st, n, t):
        sl, ids, st, n, t = map(g, (sl, ids, st, n, t)); pos = st[:, None] + ar[:ids.shape[1]]; lim = int(pos.max()) + 1
        h, _ = m.forward(ids, pos, (ar[:lim] <= pos[..., None])[:, None], C, slot=sl, lim=lim); return sample(h[torch.arange(len(sl), device=dev), n - 1], t).tolist()
    def decode(ids, pos, live, t):
        ids, pos, live, t = map(g, (ids, pos, live, t)); out = []; top = int(pos.max())
        for j in range(G):
            lim = min(S, top + j + 1); h, _ = m.forward(ids[:, None], pos[:, None], (ar[:lim] <= pos[:, None])[:, None, None], C, slot=allsl, lim=lim)
            y = sample(h[:, 0], t); out.append(torch.where(live, y, -1)); nl = live & (y != EOT) & (y != 128001) & (pos + 2 < HEAD); ids = torch.where(live, y, ids); pos = torch.where(live, pos + 1, pos); live = nl
        return torch.stack(out, 1).tolist()
    r = random.Random(seed); cats = list(scen.CATS); w = [J.get('cats', scen.CATS)[c] for c in cats]; fin = []; part = total = 0
    def new():
        while True:
            c = scen.Conv(r.choices(cats, w)[0], r, D); ids = [128000] + scen.encode(tok, c.turns)
            if len(ids) < HEAD - 200: return dict(c=c, ids=ids, mask=[0] * len(ids), done=0, start=len(ids))
    slots = [new() for _ in range(SL)]
    def add(i, x):
        """One new token of slot i; returns False when the slot has to wait for a prefill."""
        nonlocal total
        s = slots[i]; s['ids'].append(x); s['mask'].append(1); total += 1; e = None
        if x not in (EOT, 128001) and len(s['ids']) - s['start'] < NEW and len(s['ids']) < HEAD: return True
        if x == EOT:
            try: e = s['c'].more(tok.decode(s['ids'][s['start']:-1], skip_special_tokens=True))
            except Exception as ex: print('conversation ended by', repr(ex)[:200], flush=True)  # one odd reply must not stop the job
        if e: e = scen.encode(tok, e)
        if e and len(s['ids']) + len(e) < HEAD - 200: s['ids'] += e; s['mask'] += [0] * len(e); s['start'] = len(s['ids'])
        else: fin.append(s); slots[i] = new()
        return False
    def save():
        nonlocal fin, part
        if fin: np.savez_compressed(f"{OUT}/conv{seed}_{part}.npz", toks=np.concatenate([np.array(f['ids'], np.int32) for f in fin]), mask=np.concatenate([np.array(f['mask'], np.uint8) for f in fin]), lens=np.array([len(f['ids']) for f in fin]), temp=np.array([f['c'].temp for f in fin], np.float32), cat=np.array([f['c'].cat for f in fin]))
        fin = []; part += 1
    t0 = last = ls = time.time(); tp = td = 0
    while time.time() - t0 < J['minutes'] * 60:
        a = time.time()
        while True:  # read every prompt or user turn that waits
            wait = [i for i in range(SL) if slots[i]['done'] < len(slots[i]['ids']) - 1]
            if not wait: break
            for i in wait:
                s = slots[i]
                for p, kv in pre if s['done'] == 0 else ():
                    if s['ids'][:len(p)] == p:
                        for c, x in zip(C, kv): c[:, i, :, :len(p)] = x[:, 0]
                        s['done'] = len(p)
            todo = lambda i: min(PT, len(slots[i]['ids']) - slots[i]['done']); wait.sort(key=todo); job = wait[:1]
            for i in wait[1:]:  # similar lengths together, up to PR * PT positions
                if (len(job) + 1) * todo(i) > PR * PT: break
                job.append(i)
            n = [todo(i) for i in job]; ids = np.zeros((len(job), max(n)), np.int64)
            for j, i in enumerate(job): s = slots[i]; ids[j, :n[j]] = s['ids'][s['done']:s['done'] + n[j]]
            y = prefill(job, ids, [slots[i]['done'] for i in job], n, np.array([slots[i]['c'].temp for i in job], np.float32))
            for j, i in enumerate(job):
                s = slots[i]; s['done'] += n[j]
                if s['done'] == len(s['ids']): add(i, y[j])
        b = time.time(); tp += b - a; n = [len(s['ids']) for s in slots]
        y = decode([s['ids'][-1] for s in slots], [k - 1 for k in n], [True] * SL, np.array([s['c'].temp for s in slots], np.float32))
        for i in range(SL):
            for x in y[i]:
                if x < 0: break
                slots[i]['done'] += 1
                if not add(i, x): break
        td += time.time() - b
        if time.time() - last > (120 if not TEST else 10): last = time.time(); print(f'gpu{rank} {total / 1e6:.3f}M new tokens, {total / (last - t0):.0f} tok/s, prefill {tp:.0f} s, decode {td:.0f} s', flush=True)
        if time.time() - ls > 600: ls = time.time(); save()
    save(); print('done', rank, total, flush=True)

if __name__ == '__main__':
    if TEST:
        path = os.environ['MODEL']; tk = os.path.dirname(path) + '/tokenizer.json'
        D = dict(topic=['mitochondria'], mmlu=[], math=['Tom has 3 apples and eats 1. How many are left?'], sci=['What is a gas?'], ctx=['Water is a liquid. ' * 40], human=['Give me a tip.'], marco=[dict(query='what is rba', passages=dict(url=['http://a.b/c'] * 3, passage_text=['Results-Based Accountability is a way of thinking. ' * 5] * 3))])
    else:
        from huggingface_hub import hf_hub_download
        R = 'microsoft/bitnet-b1.58-2B-4T'; path = hf_hub_download(R, 'model.safetensors'); tk = hf_hub_download(R, 'tokenizer.json'); D = scen.split(scen.load(), False)
    n = max(1, torch.cuda.device_count()); print('gpus', n, flush=True); mp.spawn(work, (path, tk, D), nprocs=n)
