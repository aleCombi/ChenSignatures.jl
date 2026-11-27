"""Interleaved chen vs pySigLib sig timing: min and median over rounds."""
import os, sys, time, numpy as np
TH = int(sys.argv[1]) if len(sys.argv) > 1 else 1
os.environ["CHEN_JULIA_THREADS"] = str(TH)
import chen, pysiglib
rng = np.random.default_rng(1)
shapes = [(32, 512, 8, 4), (32, 512, 4, 6), (128, 256, 3, 5), (32, 1024, 2, 8), (64, 128, 16, 3)]
for dt in (np.float64, np.float32):
    for B, N, d, m in shapes:
        Xb = (0.1 * np.cumsum(rng.standard_normal((B, N, d)), axis=1)).astype(dt)
        Xc = np.asfortranarray(np.transpose(Xb, (1, 2, 0)))
        fc = lambda: chen.sig(Xc, m, threaded=TH > 1)
        fp = lambda: pysiglib.sig(Xb, m, n_jobs=TH)
        fc(); fp()
        tc, tp = [], []
        for _ in range(25):
            t = time.perf_counter(); fc(); tc.append(time.perf_counter() - t)
            t = time.perf_counter(); fp(); tp.append(time.perf_counter() - t)
        tc.sort(); tp.sort()
        err = np.abs(fc().T - fp()).max() / np.abs(fp()).max()
        print(f"{np.dtype(dt).name} B={B:3d} N={N:4d} d={d:2d} m={m}  chen {tc[0]*1e3:7.2f}/{tc[12]*1e3:7.2f}  pysiglib {tp[0]*1e3:7.2f}/{tp[12]*1e3:7.2f}  ratio(min) {tp[0]/tc[0]:.2f}  err {err:.0e}", flush=True)
