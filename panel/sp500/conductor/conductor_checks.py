"""Conductor's re-runs of the findings that carry a verdict (independent of the reviewers' scripts)."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, integrate
df = pd.read_csv(Path(__file__).resolve().parents[3] / "data" / "sp500_daily.csv"); df["Date"] = pd.to_datetime(df["Date"]); df = df.sort_values("Date").reset_index(drop=True)
px = df["Adj Close"].to_numpy(float); loss = -100*np.diff(np.log(px)); ld = df["Date"].iloc[1:].reset_index(drop=True)
def window(yrs, end):
    end = pd.Timestamp(end); m = (ld >= end - pd.DateOffset(years=yrs)) & (ld <= end); return loss[m.to_numpy()]
def t_es(x):
    nu, lo, sc = stats.t.fit(x); q = stats.t.ppf(0.99, nu)
    return lo + sc*(stats.t.pdf(q, nu)/0.01)*(nu + q*q)/(nu - 1)          # closed form
def kup(n, x, p=0.01):
    ph = x/n; lr = -2*((n-x)*np.log(1-p) + x*np.log(p) - (n-x)*np.log(1-ph) - x*np.log(ph)); return 1 - stats.chi2.cdf(lr, 1)
print("1. Student-t 5y ES by end date:")
for e in ["2018-12-21", "2018-12-20", "2018-12-14", "2018-11-30"]:
    print("   end", e, "ES = %.3f" % t_es(window(5, e)))
D1 = window(5, "2018-12-21"); D2 = window(20, "2018-12-21")
top = np.argsort(D1)[-6:]
print("   drop one of the six largest losses: ES =", ["%.3f" % t_es(np.delete(D1, i)) for i in top])
rng = np.random.default_rng(1); bs = np.array([t_es(rng.choice(D1, len(D1))) for _ in range(300)])
print("   bootstrap (300): sd = %.2f, share with ES <= 4.0 = %.2f" % (bs.std(), (bs <= 4.0).mean()))
print("2. EVT 5y exceedances of its own 99% VaR by threshold:")
for tq in [0.80, 0.85, 0.90, 0.925, 0.95]:
    u = np.quantile(D1, tq); ex = D1[D1 > u] - u; c, _, sc = stats.genpareto.fit(ex, floc=0); pe = len(ex)/len(D1)
    var = u + (sc/c)*((0.01/pe)**(-c) - 1); es = var/(1-c) + (sc - c*u)/(1-c); x = int((D1 > var).sum())
    print("   threshold %.3f: ES = %.2f, exceedances = %d, Kupiec p = %.3f, rho(w7) = %.3f" % (tq, es, x, kup(len(D1), x), 1 - kup(len(D1), x)))
print("3. Mass of the spliced EVT 'density' used for the AIC:")
for nm, X in [("D1", D1), ("D2", D2)]:
    u = np.quantile(X, 0.90); body = X[X <= u]; kde = stats.gaussian_kde(body)
    print("   %s: body mass below the threshold = %.4f (x0.9), total = %.4f" % (nm, kde.integrate_box_1d(-np.inf, u), 0.9*kde.integrate_box_1d(-np.inf, u) + 0.1))
