"""Writes answers of BitNet itself to many prompts (training text for the draft model). One process per GPU."""
import os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time, json, random, math
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, torch, torch.nn.functional as F
import torch.multiprocessing as mp
J = json.load(open(FILES + '/job.json')) if os.path.exists(FILES + '/job.json') else {}
MIN = float(J.get('minutes', 60)); OUT = os.environ.get('KJOB_OUT', '.'); EOT = 128009
SYS = ["You are BitNet, a helpful assistant on the user's phone. Today is Friday, 1 January 2027. Give clear, correct and concise answers.",
       "You are a helpful assistant.", "Answer briefly.", "You are an expert teacher. Explain step by step."]
TOOLS = '''
You have live web access through tools. To use one, reply with only the call:
<tool name="web_search">{"query": "..."}</tool> for news, prices, weather, sports, products and anything after 2023
<tool name="run_code">{"code": "print(...)"}</tool> to calculate with JavaScript
Otherwise answer directly.'''
EX = [("User", "bitcoin price"), ("Assistant", '<tool name="web_search">{"query": "bitcoin price today"}</tool>'), ("Tool", "1. Bitcoin price\nhttps://coin.example\nBTC 61,240 USD"),
      ("Assistant", "Bitcoin is at about 61,240 US dollars."), ("User", "python one-liner to reverse a string s"), ("Assistant", "```python\ns[::-1]\n```"), ("User", "873*49"),
      ("Assistant", '<tool name="run_code">{"code": "print(873*49)"}</tool>'), ("Tool", "42777"), ("Assistant", "873 × 49 = 42,777")]

def prompts():
    from datasets import load_dataset
    P = []
    def add(name, fn, n, **k):
        try:
            d = load_dataset(name, **k); d = d.shuffle(seed=1).select(range(min(n, len(d))))
            c = [fn(r) for r in d]; P.extend(c); print(name, len(c), flush=True)
        except Exception as e: print('skip', name, repr(e)[:200], flush=True)
    add('HuggingFaceH4/ultrachat_200k', lambda r: [(m['role'], m['content']) for m in r['messages']], 90000, split='train_sft')
    add('tatsu-lab/alpaca', lambda r: [('user', (r['instruction'] + '\n' + r['input']).strip())], 30000, split='train')
    add('databricks/databricks-dolly-15k', lambda r: [('user', (r['instruction'] + '\n' + r['context']).strip())], 10000, split='train')
    add('iamtarun/python_code_instructions_18k_alpaca', lambda r: [('user', r['instruction'])], 9000, split='train')

    random.Random(5).shuffle(P)
    return P

def encode(P, tok):
    rnd = random.Random(7); enc = lambda t: tok.encode(t, add_special_tokens=False).ids; out = []
    for c in P:
        ids = [128000]; r = rnd.random()
        turns = []
        if r < .15: turns = [("System", SYS[0] + TOOLS)] + EX
        elif r < .55: turns = [("System", SYS[0] if r < .4 else rnd.choice(SYS))]
        u = [m for m in c if m[0] in ('user', 'assistant')]
        if len(u) >= 3 and rnd.random() < .35: turns += [("User", u[0][1][:600]), ("Assistant", u[1][1][:900]), ("User", u[2][1][:600])]
        else: turns += [("User", u[0][1][:1200])]
        for a, t in turns: ids += enc(a + ": " + t) + [EOT]
        ids += enc("Assistant: ")
        if len(ids) <= 448: out.append(ids)
    return out

def work(rank, n, path, pr):
    torch.set_grad_enabled(False); torch.manual_seed(rank + J.get('seed', 0))
    from bitnet import BitNet
    dev = f'cuda:{rank}'; m = BitNet(path, dev); t0 = time.time()
    if rank == 0:  # same numbers as the CPU reference?
        try:
            ref = json.load(open(FILES + '/ref.json')); i = torch.tensor(ref['ids'], device=dev)[None]; T = i.shape[1]
            h, _ = m.forward(i, torch.arange(T, device=dev)[None], torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None, None])
            lo = F.linear(h, m.E).float()[0]; am = lo.argmax(-1).tolist()
            print('CHECK nll', -lo.log_softmax(-1)[:-1].gather(1, i[0, 1:, None]).mean().item(), 'argmax agree', sum(a == b for a, b in zip(am, ref['argmax'])), '/', T, flush=True)
        except Exception as e: print('check failed', repr(e), flush=True); raise
    B, NEW = 128, 320; pr = pr[J.get('part', 0) * n + rank::n * J.get('parts', 1)]; W = 40 * B; toks, lens, plen, temps = [], [], [], []; total = 0; step_t = 0; bi = 0
    order = []
    for a in range(0, len(pr) - W, W): c = sorted(pr[a:a + W], key=len); g = [c[i:i + B] for i in range(0, W, B)]; random.Random(a).shuffle(g); order += g
    BM = B
    while time.time() - t0 < MIN * 60 and bi < len(order):
        b = order[bi]; bi += 1; P = max(map(len, b)); S = P + NEW; B = min(BM, 60000 // S); b = b[:B]  # the KV cache has to fit
        ids = torch.zeros(B, S, dtype=torch.long, device=dev); ok = torch.zeros(B, S, dtype=torch.bool, device=dev)
        for i, x in enumerate(b): ids[i, P - len(x):P] = torch.tensor(x, device=dev); ok[i, P - len(x):] = True
        pos = (ok.long().cumsum(1) - 1).clamp(min=0)
        cache = h = lo = None; torch.cuda.empty_cache()
        cache = [torch.empty(30, B, 5, S, 128, dtype=torch.half, device=dev) for _ in range(2)]
        mask = (torch.ones(P, P, dtype=torch.bool, device=dev).tril()[None] & ok[:, None, :P]) | torch.eye(P, dtype=torch.bool, device=dev)[None]
        h = None
        for s in range(0, P, 128): e = min(P, s + 128); h, _ = m.forward(ids[:, s:e], pos[:, s:e], mask[:, None, s:e, :e], cache, s)
        T = torch.where(torch.arange(B, device=dev) % 5 < 3, 0., torch.where(torch.arange(B, device=dev) % 5 == 3, .6, .9))[:, None]
        done = torch.zeros(B, dtype=torch.bool, device=dev); n_ = torch.zeros(B, dtype=torch.long, device=dev); h = h[:, -1:]
        for s in range(NEW):
            lo = F.linear(h[:, 0], m.E).float(); g = lo.argmax(-1)
            v, ix = lo.topk(40, -1); sm = ix.gather(1, torch.multinomial((v / T.clamp(min=.1)).softmax(-1), 1))[:, 0]
            x = torch.where(T[:, 0] == 0, g, sm); ids[:, P + s] = torch.where(done, EOT, x); n_ += ~done; done |= (x == EOT) | (x == 128001)
            if s % 16 == 15 and done.float().mean() > .85: break
            if s == NEW - 1: break
            h, _ = m.forward(ids[:, P + s:P + s + 1], pos[:, P + s:P + s + 1], ok[:, None, None, :P + s + 1], cache, P + s)
        I = ids.cpu().numpy()
        for i, x in enumerate(b): L = len(x) + int(n_[i]); toks.append(I[i, P - len(x):P + int(n_[i])].astype(np.int32)); lens.append(L); plen.append(len(x)); temps.append(float(T[i, 0]))
        total += int(n_.sum())
        if bi % 5 == 1:
            print(f'gpu{rank} {bi} batches {total/1e6:.2f}M new tokens {total/(time.time()-t0):.0f} tok/s mem {torch.cuda.max_memory_allocated(dev)>>20}', flush=True)
        if bi % 40 == 0 or bi == 1: np.savez(f'{OUT}/gen{rank}.npz', toks=np.concatenate(toks), lens=np.array(lens), plen=np.array(plen), temp=np.array(temps, np.float32))
    np.savez(f'{OUT}/gen{rank}.npz', toks=np.concatenate(toks), lens=np.array(lens), plen=np.array(plen), temp=np.array(temps, np.float32)); print('gpu', rank, 'done', total, flush=True)

if __name__ == '__main__':
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    R = 'microsoft/bitnet-b1.58-2B-4T'; path = hf_hub_download(R, 'model.safetensors'); tok = Tokenizer.from_file(hf_hub_download(R, 'tokenizer.json'))
    if hasattr(tok, 'compile') and not hasattr(tok, 'encode'): tok = tok.compile()
    pr = encode(prompts(), tok); print('prompts', len(pr), 'mean len', sum(map(len, pr)) / len(pr), flush=True)
    n = torch.cuda.device_count(); print('gpus', n, [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
    mp.spawn(work, (n, path, pr), nprocs=n)
