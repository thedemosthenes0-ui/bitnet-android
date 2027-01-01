"""Distils the draft model from BitNet on the text that gen/ wrote. Two sizes share one teacher pass; one process per GPU."""
import os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time, json, math, glob, random
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, torch, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp
HOURS = float(os.environ.get('TRAIN_H', '5')); OUT = os.environ.get('KJOB_OUT', '.'); K = 7; TOK = int(os.environ.get('TOK', '7168')); NP = 768
CFG = json.loads(os.environ.get('CFG', '[[1024,1],[1280,2]]')); VD = int(os.environ.get('VD', '16384')); LR = 5e-4

def data():
    S = []
    for p in sorted(glob.glob(FILES + '/gen*.npz')):
        z = np.load(p); off = np.concatenate([[0], np.cumsum(z['lens'])])
        for i in range(len(z['lens'])):
            if z['lens'][i] - z['plen'][i] >= 2: S.append((z['toks'][off[i]:off[i + 1]], int(z['plen'][i]), float(z['temp'][i])))
    return S

def batch(c, dev):
    T = max(len(t) for t, _, _ in c); ids = torch.zeros(len(c), T, dtype=torch.long); pad = torch.zeros(len(c), T, dtype=torch.bool); res = pad.clone()
    for i, (t, p, _) in enumerate(c): ids[i, :len(t)] = torch.from_numpy(t.astype(np.int64)); pad[i, :len(t)] = True; res[i, p:len(t)] = True
    return ids.to(dev), pad.to(dev), res.to(dev)

def teacher(tm, ids, pad):
    from draft import TAPS
    B, T = ids.shape; dev = ids.device; m = torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None, None].expand(B, 1, T, T)
    with torch.no_grad(): return tm.forward(ids, torch.arange(T, device=dev)[None].expand(B, T), m, taps=TAPS)

def evaluate(tm, mods, vocab, inv, hold, dev):
    """Tokens per pass when writing greedily: walk through each answer, K drafts per pass."""
    out = []
    for name, sel in (('greedy', [h for h in hold if h[2] == 0]), ('sampled', [h for h in hold if h[2] > 0])):
        st = [[[0, 0] for _ in range(K + 1)] for _ in mods]
        for a in range(0, len(sel), 12):
            ids, pad, res = batch(sel[a:a + 12], dev); B, T = ids.shape; h, taps = teacher(tm, ids, pad)
            emb = F.embedding(F.pad(ids[:, 1:], (0, K + 1)), tm.E)
            for mi, m in enumerate(mods):
                with torch.no_grad(), torch.autocast(dev.split(':')[0], dtype=torch.float16, enabled=dev != 'cpu'): outs = m.unroll(taps, emb, K, pad)
                ok = []
                for j, o in enumerate(outs):
                    pr = vocab[m.head(o.to(m.head.weight.dtype)).argmax(-1)]; ok.append(pr == F.pad(ids, (0, K + 2))[:, j + 2:j + 2 + T])
                acc = torch.stack(ok, -1).long().cumprod(-1).cumsum(-1).cpu().numpy(); L = pad.sum(1).tolist(); R = res.long().argmax(1).tolist()
                for b in range(B):
                    for k in range(1, K + 1):
                        i = R[b] - 1  # token i+1 is known
                        while i + 2 < L[b]: n = 1 + int(acc[b, i, k - 1]); st[mi][k][0] += min(n, L[b] - 2 - i); st[mi][k][1] += 1; i += n
        out.append((name, [' '.join(f'{x / max(1, y):.2f}' for x, y in s[1:]) for s in st]))
    return out

def work(rank, n, path):
    from bitnet import BitNet
    from draft import Draft
    cuda = torch.cuda.is_available(); dev = f'cuda:{rank}' if cuda else 'cpu'; torch.manual_seed(1)
    dist.init_process_group('nccl' if cuda else 'gloo', init_method='tcp://127.0.0.1:29511', rank=rank, world_size=n)
    S = data(); random.Random(3).shuffle(S); NH = min(240, len(S) // 10); hold, S = S[:NH], S[NH:]
    cnt = np.zeros(128256, np.int64)
    for t, p, _ in S: np.add.at(cnt, t[p:], 1)
    order = np.argsort(-cnt, kind='stable'); vocab = np.sort(order[:VD]); c = np.cumsum(cnt[order]) / cnt.sum()
    if rank == 0: print('sequences', len(S), 'answer tokens %.2fM' % (cnt.sum() / 1e6), 'vocab coverage', {v: round(float(c[v - 1]), 4) for v in (4096, 8192, 16384, 24576, 32768)}, flush=True)
    vocab = torch.from_numpy(vocab).to(dev); inv = torch.full((128256,), -1, device=dev); inv[vocab] = torch.arange(len(vocab), device=dev)
    tm = BitNet(path, dev); Es = tm.E[vocab]
    mods = [Draft(d, l, vocab.cpu(), tm.E.cpu()).to(dev) for d, l in CFG]; ps = [p for m in mods for p in m.parameters()]
    ema = [[p.detach().clone() for p in m.parameters()] for m in mods]
    opt = torch.optim.AdamW(ps, lr=LR, betas=(.9, .95), weight_decay=.01, fused=cuda); sc = torch.amp.GradScaler(enabled=cuda, init_scale=1024.)
    rnd = random.Random(100 + rank); t0 = time.time(); step = 0; log = [0.] * len(mods); best = 0
    def save(tag):
        from safetensors.torch import save_file
        for m, e in zip(mods, ema):
            d = {k: v.half().cpu().contiguous() for k, v in zip([k for k, _ in m.named_parameters()], e)}; d['vocab'] = vocab.int().cpu()
            save_file(d, f"{OUT}/draft_d{m.cfg['d']}_l{m.cfg['layers']}.safetensors")
    def batches():
        while True:
            o = S[rank::n]; rnd.shuffle(o)
            for a in range(0, len(o), 2000):
                c = sorted(o[a:a + 2000], key=lambda x: len(x[0])); g = []; cur = []
                for x in c:
                    if cur and len(x[0]) * (len(cur) + 1) > TOK: g.append(cur); cur = []
                    cur.append(x)
                rnd.shuffle(g); yield from g
    it = batches(); next_eval = 0.
    while True:
        fr = (time.time() - t0) / (HOURS * 3600); t = torch.tensor([fr], device=dev); dist.broadcast(t, 0); fr = t.item()
        if fr >= next_eval or fr >= 1:
            next_eval = fr + .04
            if rank == 0:
                keep = [[p.detach().clone() for p in m.parameters()] for m in mods]
                with torch.no_grad():
                    for m, e in zip(mods, ema): [p.copy_(x) for p, x in zip(m.parameters(), e)]
                for nm, r in evaluate(tm, mods, vocab, inv, hold, dev): print(f'EVAL {fr:.2f} step {step} {nm} tokens/pass for k=1..{K}: ' + ' | '.join(f'd{d} l{l}: {x}' for (d, l), x in zip(CFG, r)), flush=True)
                with torch.no_grad():
                    for m, e in zip(mods, keep): [p.copy_(x) for p, x in zip(m.parameters(), e)]
                save('x')
            dist.barrier()
            if fr >= 1: break
        for g in opt.param_groups: g['lr'] = LR * min(1, (step + 1) / 200) * (.5 + .5 * math.cos(math.pi * min(1, fr))) + 1e-6
        ids, pad, res = batch(next(it), dev); B, T = ids.shape; h, taps = teacher(tm, ids, pad)
        emb = F.embedding(F.pad(ids[:, 1:], (0, K + 1)), tm.E); hp = F.pad(h, (0, 0, 0, K + 1)); rp = F.pad(res, (0, K + 2))
        for mi, m in enumerate(mods):
            with torch.autocast('cuda', dtype=torch.float16, enabled=cuda): outs = m.unroll(taps, emb, K, pad)
            loss = 0.
            for j, o in enumerate(outs):
                ix = (rp[:, j + 2:j + 2 + T] & rp[:, j + 1:j + 1 + T] | rp[:, j + 2:j + 2 + T]).flatten().nonzero()[:, 0]
                if len(ix) == 0: continue
                ix = ix[torch.randint(len(ix), (NP,), device=dev)]
                with torch.no_grad(): tl = F.linear(hp[:, j + 1:j + 1 + T].flatten(0, 1)[ix], Es).float(); tp = .5 * tl.softmax(-1); tp.scatter_add_(1, tl.argmax(-1, keepdim=True), torch.full((NP, 1), .5, device=dev))
                with torch.autocast('cuda', dtype=torch.float16, enabled=cuda): lg = m.head(o.flatten(0, 1)[ix])
                loss = loss - .9 ** j * (tp * lg.float().log_softmax(-1)).sum(-1).mean()
            loss = loss / sum(.9 ** j for j in range(K)); sc.scale(loss).backward(); log[mi] += loss.item(); del outs, loss
        for p in ps:
            if p.grad is None: p.grad = torch.zeros_like(p)
        fl = torch.cat([p.grad.flatten() for p in ps]); dist.all_reduce(fl); fl /= n; o = 0
        for p in ps: p.grad.copy_(fl[o:o + p.numel()].view_as(p)); o += p.numel()
        sc.unscale_(opt); o = 0
        for m in mods: torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); step += 1
        with torch.no_grad(): d = min(.999, step / (step + 20)); [x.lerp_(p, 1 - d) for m, e in zip(mods, ema) for x, p in zip(e, m.parameters())]
        if step % 50 == 0 or step == 1:
            if rank == 0: print(f'step {step} {fr:.3f} loss', [round(x / (50 if step > 1 else 1), 3) for x in log], f'{(time.time() - t0) / step:.2f} s/step', 'mem', torch.cuda.max_memory_allocated() >> 20 if cuda else 0, flush=True)
            log = [0.] * len(mods)
    if rank == 0: save('final'); print('done', step, flush=True)
    dist.barrier(); dist.destroy_process_group()

if __name__ == '__main__':
    from huggingface_hub import hf_hub_download
    path = os.environ.get('MODEL') or hf_hub_download('microsoft/bitnet-b1.58-2B-4T', 'model.safetensors')
    n = max(1, torch.cuda.device_count()); print('gpus', n, flush=True); mp.spawn(work, (n, path), nprocs=n)
