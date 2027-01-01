"""Writes the held-out exams: whole conversations per use case that training never sees. Continuous batching on a CPU session.
Output exam<part>.npz: toks, lens, mask (1 = written by BitNet), temp, cat."""
import os, sys, time, json, random
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, scen
from cpu import Net
from tokenizers import Tokenizer
J = json.load(open(FILES + '/job.json')); OUT = os.environ.get('KJOB_OUT', '.'); EOT = 128009; SL, S, NEW, ROWS = 32, 1280, 512, 64
if os.environ.get('MODEL'):
    path = os.environ['MODEL']; tk = os.path.dirname(path) + '/tokenizer.json'
    D = dict(topic=['mitochondria'], mmlu=[], math=['Tom has 3 apples and eats 1. How many are left?'], sci=['What is a gas?'], ctx=['Water is a liquid. ' * 40], human=['Give me a tip.'], marco=[dict(query='what is rba', passages=dict(url=['http://a.b/c'] * 3, passage_text=['Results-Based Accountability is a way of thinking. ' * 5] * 3))])
else:
    from huggingface_hub import hf_hub_download
    R = 'microsoft/bitnet-b1.58-2B-4T'; path = hf_hub_download(R, 'model.safetensors'); tk = hf_hub_download(R, 'tokenizer.json'); D = scen.split(scen.load(), True)
tok = Tokenizer.from_file(tk); tok = tok if hasattr(tok, 'encode') else tok.compile(); dec = tok
m = Net(path, SL + len(scen.DATES), S); r = random.Random(1000 + J['part']); rng = np.random.default_rng(J['part']); cats = list(scen.CATS)
pre = []
for i, d in enumerate(scen.DATES):  # the long tool prompt is computed once
    p = [128000] + scen.encode(tok, [("System", scen.SYS.format(d) + scen.TOOLS)] + scen.EX); p = p[:len(p) - len(tok.encode("Assistant: ", add_special_tokens=False).ids)]; pre.append(p)
    for a in range(0, len(p), ROWS): n = len(p[a:a + ROWS]); m.step(p[a:a + n], [SL + i] * n, range(a, a + n), [n - 1])
t0 = last = time.time(); total = 0; fin = []; slots = [None] * SL; made = 0
def new(i):
    global made
    c = scen.Conv(cats[made % len(cats)], r, D); made += 1; ids = [128000] + scen.encode(tok, c.turns); done = 0
    for k, p in enumerate(pre):
        if ids[:len(p)] == p: m.c.copy(SL + k, i, len(p)); done = len(p)
    return dict(c=c, ids=ids, mask=[0] * len(ids), done=done, start=len(ids)) if len(ids) < S - NEW - 8 else None
def save():
    if fin: np.savez(f"{OUT}/exam{J['part']}.npz", toks=np.concatenate([np.array(f['ids'], np.int32) for f in fin]), mask=np.concatenate([np.array(f['mask'], np.uint8) for f in fin]), lens=np.array([len(f['ids']) for f in fin]), temp=np.array([f['c'].temp for f in fin], np.float32), cat=np.array([f['c'].cat for f in fin]))
while True:
    late = time.time() - t0 > J['minutes'] * 60; ids, sl, pos, want, who = [], [], [], [], []
    for i in range(SL):
        while slots[i] is None and not late: slots[i] = new(i)
    for i in sorted((i for i in range(SL) if slots[i]), key=lambda i: len(slots[i]['ids']) - slots[i]['done']):
        s = slots[i]; n = min(len(s['ids']) - s['done'], ROWS - len(ids))
        if n <= 0: continue
        ids += s['ids'][s['done']:s['done'] + n]; sl += [i] * n; pos += range(s['done'], s['done'] + n); s['done'] += n
        if s['done'] == len(s['ids']): want.append(len(ids) - 1); who.append(i)
    if late or not ids: break
    for o, i in zip(m.step(ids, sl, pos, want), who):
        s = slots[i]; t = s['c'].temp
        if t == 0: x = int(o.argmax())
        else: k = np.argpartition(o, -40)[-40:]; k = k[np.argsort(-o[k])]; p = np.exp((o[k] - o[k[0]]) / t); p /= p.sum(); p[np.cumsum(p) - p > (.9 if t < .8 else .95)] = 0; x = int(rng.choice(k, p=p / p.sum()))
        s['ids'].append(x); s['mask'].append(1); total += 1
        if x in (EOT, 128001) or len(s['ids']) - s['start'] >= NEW:
            e = s['c'].more(dec.decode(s['ids'][s['start']:-1], skip_special_tokens=True)) if x == EOT else None
            if e: e = scen.encode(tok, e)
            if e and len(s['ids']) + len(e) < S - NEW - 8: s['ids'] += e; s['mask'] += [0] * len(e); s['start'] = len(s['ids'])
            else: fin.append(s); slots[i] = None
    if time.time() - last > 120: last = time.time(); save(); print(f'{total} tokens, {total / (time.time() - t0):.1f} tok/s, {len(fin)} conversations', flush=True)
save(); print('done', total, len(fin), flush=True)
