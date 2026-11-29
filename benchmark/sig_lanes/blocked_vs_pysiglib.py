"""chen vs pySigLib sig timing, each library timed in its own block (A B B A).

Interleaving single calls penalises whichever library runs second: both thread
pools spin for a while after finishing and compete for the cores. Here each
block runs one library only, and the best block per library is reported.
"""
import os, sys, time, numpy as np
TH = int(sys.argv[1]) if len(sys.argv) > 1 else 1
os.environ["CHEN_JULIA_THREADS"] = str(TH)
import chen, pysiglib
rng = np.random.default_rng(1)
shapes = [(32, 512, 8, 4), (32, 512, 4, 6), (128, 256, 3, 5), (32, 1024, 2, 8), (64, 128, 16, 3),
          (1024, 64, 3, 4), (256, 256, 4, 4)]
def block(f, n=30):
    f(); ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)
for dt in (np.float64, np.float32):
    for B, N, d, m in shapes:
        Xb = (0.1 * np.cumsum(rng.standard_normal((B, N, d)), axis=1)).astype(dt)
        Xc = np.asfortranarray(np.transpose(Xb, (1, 2, 0)))
        fc = lambda: chen.sig(Xc, m, threaded=TH > 1)
        fp = lambda: pysiglib.sig(Xb, m, n_jobs=TH)
        tc1 = block(fc); tp1 = block(fp); tp2 = block(fp); tc2 = block(fc)
        tc, tp = min(tc1, tc2), min(tp1, tp2)
        err = np.abs(fc().T - fp()).max() / np.abs(fp()).max()
        print(f"{np.dtype(dt).name} B={B:4d} N={N:4d} d={d:2d} m={m}  chen {tc*1e3:7.3f}  pysiglib {tp*1e3:7.3f}  speedup {tp/tc:5.2f}x  err {err:.0e}", flush=True)
