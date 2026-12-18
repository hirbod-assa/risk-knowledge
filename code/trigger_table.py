#!/usr/bin/env python3
"""Trigger-frequency table: with n years of record and a trigger priced at frequency p0, from which true
frequency is 'the trigger is underpriced' known, under VaR_0.2 (power 0.8) and TVaR_0.2, alpha = 0.05.
Exact one-sided binomial test; certificate of {freq > p0} is 1 - P_{p0}(Bin(n,p0) >= x)."""
import numpy as np
from scipy import stats
A, B = 0.05, 0.2
def rho(n, p0, r, kind):
    xs = np.arange(n + 1); cert = 1 - stats.binom.sf(xs - 1, n, p0); pmf = stats.binom.pmf(xs, n, r)
    o = np.argsort(cert); c, w = cert[o], pmf[o]; cw = np.cumsum(w)
    if kind == "var": return c[min(np.searchsorted(cw, B - 1e-15), n)]
    lo = np.concatenate([[0], cw[:-1]]); seg = np.clip(np.minimum(cw, B) - lo, 0, None); return float(np.sum(seg * c) / B)
def thr(n, p0, kind):
    rs = np.linspace(p0 * 1.001, 0.95, 6000); v = np.array([rho(n, p0, r, kind) for r in rs])
    return rs[np.argmax(v >= 1 - A)] if np.any(v >= 1 - A) else np.nan
rows = []
for n, p0 in [(43, 0.10), (20, 0.10), (43, 0.05), (43, 0.01)]:
    xs = np.arange(n + 1); size = stats.binom.pmf(xs, n, p0)[(1 - stats.binom.sf(xs - 1, n, p0)) >= 1 - A].sum()
    tv, te = thr(n, p0, "var"), thr(n, p0, "es"); rows.append((n, p0, size, tv, te))
    print("n=%d  priced 1-in-%d  size %.3f  VaR-known from %.3f (1-in-%.1f)  TVaR-known from %.3f (1-in-%.1f)" % (n, round(1 / p0), size, tv, 1 / tv, te, 1 / te))
