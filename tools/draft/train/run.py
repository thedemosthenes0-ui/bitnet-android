"""Distils the draft model from BitNet on the text that gen/ wrote. Two sizes share one teacher pass; one process per GPU."""
import os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time, json, math, glob, random
FILES = os.environ.get('KJOB_FILES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files')); sys.path.insert(0, FILES)
import numpy as np, torch, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint
J = json.load(open(FILES + '/job.json')) if os.path.exists(FILES + '/job.json') else {}
HOURS = J.get('hours', 5); OUT = os.environ.get('KJOB_OUT', '.'); K = 7; TOK = J.get('tok', 7168); NP = 1536; CFG = J.get('cfg', [[1024, 1], [1280, 2]]); VD = J.get('vd', 24576); LR = J.get('lr', 5e-4)
SHARE = J.get('share', .7)  # of the written tokens in a training batch that come from realistic conversations (conv*), the rest is general text (gen*)

def read(pat):
    """(tokens, written by BitNet?, temperature, use case) per conversation."""
    S = []
    for p in sorted(glob.glob(FILES + '/' + pat)):
        z = dict(np.load(p)); o = 0  # dict: every z['x'] on the file itself would read it again
        for i, L in enumerate(z['lens']):
            t = z['toks'][o:o + L].astype(np.int64)
            if 'mask' in z: m = z['mask'][o:o + L].astype(bool)
            else: m = np.zeros(L, bool); m[z['plen'][i]:] = True
            o += L
            if m.sum() > 1: S.append((t, m, float(z['temp'][i]), str(z['cat'][i]) if 'cat' in z else 'general'))
    return S

def batch(c, dev):
    T = max(len(x[0]) for x in c); ids = torch.zeros(len(c), T, dtype=torch.long); pad = torch.zeros(len(c), T, dtype=torch.bool); res = pad.clone()
    for i, (t, m, *_) in enumerate(c): ids[i, :len(t)] = torch.from_numpy(t); pad[i, :len(t)] = True; res[i, :len(t)] = torch.from_numpy(m)
    return ids.to(dev), pad.to(dev), res.to(dev)

def teacher(tm, ids, pad):
    from draft import TAPS
    B, T = ids.shape; dev = ids.device; m = torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None, None].expand(B, 1, T, T)
    with torch.no_grad(): return tm.forward(ids, torch.arange(T, device=dev)[None].expand(B, T), m, taps=TAPS)

def evaluate(tm, mods, vocab, hold, dev, rank=0, world=1):
    """Tokens per pass for every use case: walks through each answer from pass to pass with k drafts."""
    st = [{} for _ in mods]; hold = sorted(hold, key=lambda x: len(x[0]))[rank::world]; cuda = dev != 'cpu'
    while hold:
        c = [hold.pop(0)]
        while hold and len(hold[0][0]) * (len(c) + 1) <= 9000: c.append(hold.pop(0))
        ids, pad, _ = batch(c, dev); B, T = ids.shape; h, taps = teacher(tm, ids, pad); emb = F.embedding(F.pad(ids[:, 1:], (0, K + 1)), tm.E); del h
        for mi, m in enumerate(mods):
            with torch.no_grad(), torch.autocast(dev.split(':')[0], dtype=torch.float16, enabled=dev != 'cpu'): outs = m.unroll(taps, emb, K, pad)
            W = m.head.weight.half() if cuda else m.head.weight; ok = [vocab[F.linear(o.to(W.dtype), W).argmax(-1)] == F.pad(ids, (0, K + 2), value=-1)[:, j + 2:j + 2 + T] for j, o in enumerate(outs)]; acc = torch.stack(ok, -1).long().cumprod(-1).cumsum(-1).cpu().numpy(); del outs
            for b, (t, w, tmp, cat) in enumerate(c):
                for s0, e0 in zip(np.flatnonzero(w & ~np.concatenate([[False], w[:-1]])), np.flatnonzero(w & ~np.concatenate([w[1:], [False]]))):
                    for k in (1, 2, 3, 4, 5, 7):
                        i = s0 - 1; n = z = 0  # token i+1 is known
                        while i + 2 <= e0: a = 1 + int(acc[b, i, k - 1]); n += max(1, min(a, e0 - 1 - i)); z += 1; i += a
                        for key in ('ALL', cat, f't{tmp:.1f}'): q = st[mi].setdefault(key, {}).setdefault(k, [0, 0]); q[0] += n; q[1] += z
    if world > 1:
        al = [None] * world; dist.all_gather_object(al, st, group=GLOO); st = [{} for _ in mods]
        for q in al:
            for a, b in zip(st, q):
                for key, x in b.items():
                    for k, v in x.items(): z = a.setdefault(key, {}).setdefault(k, [0, 0]); z[0] += v[0]; z[1] += v[1]
    return ['; '.join(f'{c} ' + ' '.join(f'{v[0] / max(1, v[1]):.2f}' for _, v in sorted(x.items())) for c, x in sorted(q.items())) for q in st]

def work(rank, n, path):
    from bitnet import BitNet
    from draft import Draft
    if os.environ.get('LAY'): import draft; BitNet.L = int(os.environ['LAY']); draft.TAPS = (0, 1, 2)  # quick test
    cuda = torch.cuda.is_available(); dev = f'cuda:{rank}' if cuda else 'cpu'; torch.manual_seed(1)
    dist.init_process_group('nccl' if cuda else 'gloo', init_method='tcp://127.0.0.1:29511', rank=rank, world_size=n)
    global GLOO
    GLOO = dist.new_group(backend='gloo')  # scores are Python objects: over nccl they all land on GPU 0 and hang
    if cuda: torch.cuda.set_device(rank)
    conv, gen, hold = read('conv*.npz'), read('gen*.npz'), read('exam*.npz'); rnd0 = random.Random(3); rnd0.shuffle(conv); rnd0.shuffle(gen); rnd0.shuffle(hold)
    if not hold: q = conv or gen; hold = q[:200]; del q[:200]
    hold = hold[:J.get('exam', 1200)] + gen[:60]; gen = gen[60:]; cc, cg = np.zeros(128256), np.zeros(128256)
    for c, q in ((cc, conv), (cg, gen)):
        for t, m, *_ in q: np.add.at(c, t[m], 1)
    sh = SHARE if conv and gen else 1. if conv else 0.; cnt = sh * cc / max(1, cc.sum()) + (1 - sh) * cg / max(1, cg.sum())
    # draw from both piles so that the share of written tokens is as set, whatever their sizes
    mean = lambda q: sum(m.sum() for _, m, *_ in q) / max(1, len(q)); pc = sh / max(1, mean(conv)); pg = (1 - sh) / max(1, mean(gen)); pc /= pc + pg
    order = np.argsort(-cnt, kind='stable'); vocab = np.sort(order[:VD]); c = np.cumsum(cnt[order]) / cnt.sum(); ex = np.concatenate([t[m] for t, m, *_ in hold])
    if rank == 0: print('conversations', len(conv), '%.2fM written tokens; general' % (cc.sum() / 1e6), len(gen), '%.2fM; exam' % (cg.sum() / 1e6), len(hold), len(ex), 'tokens, vocab covers', round(float(np.isin(ex, vocab).mean()), 4), 'sizes', {v: round(float(c[v - 1]), 4) for v in (4096, 8192, 16384, 24576, 32768)}, flush=True)
    vocab = torch.from_numpy(vocab).to(dev)
    tm = BitNet(path, dev); Es = tm.E[vocab]
    mods = [Draft(d, l, vocab.cpu(), tm.E.cpu()).to(dev) for d, l in CFG]; ps = [p for m in mods for p in m.parameters()]
    for m in mods:  # go on from earlier weights
        w = f"{FILES}/draft_d{m.cfg['d']}_l{m.cfg['layers']}.safetensors"
        if os.path.exists(w):
            from safetensors.torch import load_file
            w = load_file(w); ov = w.pop('vocab').long(); hw = w.pop('head.weight').float(); m.load_state_dict({k: v.float() for k, v in w.items()}, strict=False)
            pos = torch.full((128256,), -1); pos[ov] = torch.arange(len(ov)); pos = pos[vocab.cpu()]; keep = pos >= 0
            with torch.no_grad(): m.head.weight[keep.to(dev)] = hw[pos[keep]].to(dev)
            if rank == 0: print('continuing', m.cfg, 'head rows kept', int(keep.sum()), flush=True)
    ema = [[p.detach().clone() for p in m.parameters()] for m in mods]
    opt = torch.optim.AdamW(ps, lr=LR, betas=(.9, .95), weight_decay=.01, fused=cuda); sc = torch.amp.GradScaler(enabled=cuda, init_scale=1024.)
    rnd = random.Random(100 + rank); t0 = time.time(); step = 0; log = [0.] * len(mods); best = 0
    def save(tag):
        from safetensors.torch import save_file
        for m, e in zip(mods, ema):
            d = {k: v.half().cpu().contiguous() for k, v in zip([k for k, _ in m.named_parameters()], e)}; d['vocab'] = vocab.int().cpu()
            save_file(d, f"{OUT}/draft_d{m.cfg['d']}_l{m.cfg['layers']}.safetensors")
    piles = [[conv[rank::n], []], [gen[rank::n], []]]
    def batches():
        while True:
            for q in piles:
                if not q[1]: q[1] = list(q[0]); rnd.shuffle(q[1])
            o = []
            while len(o) < 2000:
                q = piles[0 if rnd.random() < pc else 1]
                if not q[1]: q[1] = list(q[0]); rnd.shuffle(q[1])
                o.append(q[1].pop())
            c = sorted(o, key=lambda x: len(x[0])); g = []; cur = []
            for x in c:
                if cur and len(x[0]) * (len(cur) + 1) > tok: g.append(cur); cur = []
                cur.append(x)
            rnd.shuffle(g); yield from g
    def head_loss(m, o, t, w):  # o [N,d] outputs, t [N,2560] BitNet's hidden state for the same token
        with torch.no_grad(): tl = F.linear(t, Es).float(); q = .5 * tl.softmax(-1); q.scatter_add_(1, tl.argmax(-1, keepdim=True), torch.full((len(t), 1), .5, device=dev))
        return -((q * m.head(o).float().log_softmax(-1)).sum(-1) * w).sum() / w.sum().clamp(min=1)
    def losses(c):
        ids, pad, res = batch(c, dev); B, T = ids.shape; h, taps = teacher(tm, ids, pad); emb = F.embedding(F.pad(ids[:, 1:], (0, K + 1)), tm.E); hp = F.pad(h, (0, 0, 0, K + 1)); rp = F.pad(res, (0, K + 2)); out = []
        at = torch.where(rp[:, 2:T + 2], torch.rand(B, T, device=dev), -1.).topk(max(8, T // 2), 1)[1]; b = torch.arange(B, device=dev)[:, None]  # half of the positions start a draft
        for m in mods:
            with torch.autocast('cuda', dtype=torch.float16, enabled=cuda):
                loss = 0.
                for j, o in enumerate(m.unroll(taps, emb, K, pad, at)):
                    ok = rp[b, at + j + 2].flatten(); ix = torch.where(ok, torch.rand(ok.shape, device=dev), -1.).topk(min(NP, len(ok)))[1]
                    loss = loss + .9 ** j * checkpoint(head_loss, m, o.flatten(0, 1)[ix], hp[b, at + j + 1].flatten(0, 1)[ix], ok[ix].float(), use_reentrant=False)
            loss = loss / sum(.9 ** j for j in range(K)); sc.scale(loss).backward(); out.append(loss.item())
        return out
    # the largest batch first: shrink it until it fits
    def fit():
        nonlocal tok
        big = sorted(conv + gen, key=lambda x: -len(x[0])); mid = sorted(conv + gen, key=lambda x: abs(len(x[0]) - 420))
        while cuda:
            try:
                for q in (big, mid): losses(q[:max(1, tok // len(q[0][0]))]); opt.zero_grad(set_to_none=True)
                if torch.cuda.max_memory_allocated() < 13.2 * 2 ** 30: break
            except torch.OutOfMemoryError: pass
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); tok = int(tok * .85)
        t = torch.tensor([tok], device=dev); dist.all_reduce(t, op=dist.ReduceOp.MIN); tok = int(t)
        if rank == 0: print('batch', tok, 'tokens, peak', torch.cuda.max_memory_allocated() >> 20 if cuda else 0, 'MB', flush=True)
    tok = TOK; sc.scale(torch.zeros(1, device=dev)); fit(); t0 = time.time(); it = batches(); next_eval = 0.
    while True:
        fr = (time.time() - t0) / (HOURS * 3600); t = torch.tensor([fr], device=dev); dist.broadcast(t, 0); fr = t.item()
        if fr >= next_eval or fr >= 1:
            next_eval = fr + J.get('every', .05)
            te = time.time(); keep = [[p.detach().clone() for p in m.parameters()] for m in mods]
            with torch.no_grad():
                for m, e in zip(mods, ema): [p.copy_(x) for p, x in zip(m.parameters(), e)]
            r = evaluate(tm, mods, vocab, list(hold) if fr >= 1 else hold[:J.get('quick', 240)], dev, rank, n)  # the whole exam only at the end
            with torch.no_grad():
                for m, e in zip(mods, keep): [p.copy_(x) for p, x in zip(m.parameters(), e)]
            if rank == 0:
                for (d, l), x in zip(CFG, r): print(f'EVAL {fr:.2f} step {step} d{d} l{l} ({time.time() - te:.0f} s) k=1,2,3,4,5,7: ' + x, flush=True)
                save('x')
            dist.barrier()
            if fr >= 1: break
        for g in opt.param_groups: g['lr'] = LR * min(1, (step + 1) / 200) * (.5 + .5 * math.cos(math.pi * min(1, fr))) + 1e-6
        for mi, x in enumerate(losses(next(it))): log[mi] += x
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
    n = max(int(os.environ.get('NPROC', 1)), torch.cuda.device_count()); print('gpus', n, flush=True); mp.spawn(work, (n, path), nprocs=n)
