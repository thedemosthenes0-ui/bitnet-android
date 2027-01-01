"""draft_*.safetensors -> the file the app loads (8 bit rows): python export.py in.safetensors out.bin"""
import sys, struct, numpy as np
from safetensors.numpy import load_file
def main(src, dst):
    p = load_file(src); d = p['nf'].shape[0]; n = sum(k.endswith('.q.weight') for k in p); v = p['vocab']
    with open(dst, 'wb') as f:
        def mat(k): w = p[k].astype(np.float32); s = np.maximum(np.abs(w).max(1), 1e-9) / 127; f.write(s.astype('<f4').tobytes()); f.write(np.rint(w / s[:, None]).astype(np.int8).tobytes())
        vec = lambda k: f.write(p[k].astype('<f4').tobytes())
        f.write(struct.pack('<4i', 0x31445242, d, n, len(v))); f.write(v.astype('<i4').tobytes()); [mat(k + '.weight') for k in 'fea']; vec('nf')
        for l in range(n): [mat(f'lay.{l}.{k}.weight') for k in ('q', 'kv', 'o', 'gu', 'dn')]; vec(f'lay.{l}.n1'); vec(f'lay.{l}.n2')
        mat('head.weight')
if __name__ == '__main__': main(*sys.argv[1:])
