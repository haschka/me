#!/usr/bin/env python3
"""me against the reference engine, position by position, from two full log-softmax dumps
(bin/llama-dump and me-bench-nc --dump):

    python3 tools/cmp_dump.py REF.bin ME.bin

Reports the mean nll of both, top-1 agreement with the reference, and KL(ref || me) -
the number that says whether two engines are the same model, which a mean nll alone can
hide behind cancelling errors."""
import sys
import numpy as np

def load(p):
    with open(p, 'rb') as f:
        n, V = np.frombuffer(f.read(8), np.int32)
        rec = np.dtype([('want', '<i4'), ('nll', '<f4'), ('top', '<i4'), ('nt', '<f4'), ('lp', '<f2', (V,))])
        return np.frombuffer(f.read(), rec, count=n)

a, b = load(sys.argv[1]), load(sys.argv[2])
n = min(len(a), len(b))
a, b = a[:n], b[:n]
assert (a['want'] == b['want']).all(), "the two dumps are not of the same tokens"
kl = np.empty(n)
for i in range(n):
    p = a['lp'][i].astype(np.float64)
    q = b['lp'][i].astype(np.float64)
    pe = np.exp(p)
    kl[i] = float((pe * (p - q)).sum())
same_top = (a['top'] == b['top']).mean()
print("positions %d" % n)
print("mean nll   ref %.5f   me %.5f   delta %+.5f" % (a['nll'].mean(), b['nll'].mean(), b['nll'].mean() - a['nll'].mean()))
print("ppl        ref %.4f   me %.4f" % (np.exp(a['nll'].mean()), np.exp(b['nll'].mean())))
print("top-1 same as reference: %.2f%%" % (100 * same_top))
print("KL(ref||me) mean %.5f  median %.5f  p99 %.5f  max %.4f (at %d)" % (kl.mean(), np.median(kl), np.percentile(kl, 99), kl.max(), kl.argmax()))
for lo in range(0, n, max(1, n // 8)):
    hi = min(n, lo + max(1, n // 8))
    print("  rows %5d-%5d  dnll %+.4f  KL %.5f  top1 %.1f%%" % (lo, hi, (b['nll'][lo:hi] - a['nll'][lo:hi]).mean(), kl[lo:hi].mean(), 100 * (a['top'][lo:hi] == b['top'][lo:hi]).mean()))
