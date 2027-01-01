"""Same as gen/ on a CPU session: short prompts, continuous batching. Output: gen_cpu<part>.npz"""
import os, sys, time, json
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np
from genlib import prompts, encode
from cpu import Net
J = json.load(open(FILES + '/job.json')); OUT = os.environ.get('KJOB_OUT', '.'); EOT = 128009; SL, S, NEW, ROWS = 48, 512, 320, 64
from tokenizers import Tokenizer
if os.environ.get('MODEL'): path = os.environ['MODEL']; tok = Tokenizer.from_file(os.path.dirname(path) + '/tokenizer.json'); P = [[('user', f'Tell me fact number {i}.')] for i in range(200)]
else:
    from huggingface_hub import hf_hub_download
    R = 'microsoft/bitnet-b1.58-2B-4T'; path = hf_hub_download(R, 'model.safetensors'); tok = Tokenizer.from_file(hf_hub_download(R, 'tokenizer.json')); P = prompts()
if not hasattr(tok, 'encode'): tok = tok.compile()
pr = [p for p in encode(P, tok) if len(p) <= 120][::-1][J['part']::J['parts']]; print('prompts', len(pr), flush=True)
m = Net(path, SL, S); rng = np.random.default_rng(J['part']); t0 = last = time.time(); nx = 0; total = 0; fin = []
slots = [None] * SL  # [ids, prompt length, rows done, temperature]
def save():
    if fin: np.savez(f"{OUT}/gen_cpu{J['part']}.npz", toks=np.concatenate([np.array(f[0], np.int32) for f in fin]), lens=np.array([len(f[0]) for f in fin]), plen=np.array([f[1] for f in fin]), temp=np.array([f[3] for f in fin], np.float32))
while True:
    late = time.time() - t0 > J['minutes'] * 60; ids, sl, pos, want, who = [], [], [], [], []
    for i in range(SL):
        if slots[i] is None and not late and nx < len(pr): slots[i] = [list(pr[nx]), len(pr[nx]), 0, (0., 0., 0., .6, .9)[nx % 5]]; nx += 1
    for i in sorted((i for i in range(SL) if slots[i]), key=lambda i: len(slots[i][0]) - slots[i][2]):
        s = slots[i]; n = min(len(s[0]) - s[2], ROWS - len(ids))
        if n <= 0: continue
        ids += s[0][s[2]:s[2] + n]; sl += [i] * n; pos += range(s[2], s[2] + n); s[2] += n
        if s[2] == len(s[0]): want.append(len(ids) - 1); who.append(i)
    if late or not ids: break
    lo = m.step(ids, sl, pos, want)
    for o, i in zip(lo, who):
        s = slots[i]
        if s[3] == 0: x = int(o.argmax())
        else: k = np.argpartition(o, -40)[-40:]; p = np.exp((o[k] - o[k].max()) / s[3]); x = int(rng.choice(k, p=p / p.sum()))
        s[0].append(x); total += 1
        if x in (EOT, 128001) or len(s[0]) - s[1] >= NEW: fin.append(s); slots[i] = None
    if time.time() - last > 120: last = time.time(); save(); print(f'{total} new tokens, {total / (time.time() - t0):.1f} tok/s, {len(fin)} answers', flush=True)
fin += [s for s in slots if s and len(s[0]) - s[1] > 20]; save(); print('done', total, len(fin), flush=True)
