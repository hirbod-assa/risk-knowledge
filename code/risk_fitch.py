#!/usr/bin/env python3
"""Numbers and figures for the note 'Knowing with a risk measure'.
K^{rho,alpha} q(theta) = 1{ rho( law of K_X q under theta ) >= 1-alpha }."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize
z = stats.norm; A, B = 0.05, 0.20
BLUE, RED, GREEN, AMBER, GREY = "#1F4E79", "#C0504D", "#3B8E5A", "#E0A030", "#8A8A8A"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})

# ---------- functionals on a law given by its quantile function Q(u), u in (0,1)
def var_low(Q, b=B): return Q(b)
def es_low(Q, b=B):  return integrate.quad(Q, 0, b, limit=200)[0] / b
def mean(Q):         return integrate.quad(Q, 0, 1, limit=200)[0]
def es_up(Q, b=B):   return integrate.quad(Q, 1 - b, 1, limit=200)[0] / b
def ess_inf(Q):      return Q(1e-12)
def ess_sup(Q):      return Q(1 - 1e-12)
FUN = [("VaR$_{0.2}$ (lower quantile)", var_low), ("TVaR$_{0.2}$ (worst 20\\%)", es_low), ("mean", mean),
       ("upper TVaR$_{0.2}$ (best 20\\%)", lambda Q: es_up(Q, 0.2)), ("upper TVaR$_{0.05}$ (best 5\\%)", lambda Q: es_up(Q, 0.05)),
       ("essential infimum", ess_inf), ("essential supremum", ess_sup)]
U = lambda u: u
print("rho(Uniform):")
for nm, f in FUN: print("  %-34s %.3f   factive at alpha=0.05: %s" % (nm, f(U), f(U) < 1 - A))

# ---------- Gaussian: certificate of q={mu>0} is Y = Phi(sqrt(n) xbar); Q_mu(u) = Phi(sqrt(n) mu + z_u)
def Qg(mu, n=1): return lambda u: z.cdf(np.sqrt(n) * mu + z.ppf(np.clip(u, 1e-12, 1 - 1e-12)))
print("\nGaussian, q = {mu > 0}, alpha = 0.05: known for mu >= threshold (n = 1; n = 25 divides by 5)")
gauss = []
for nm, f in FUN:
    if f(U) >= 1 - A:
        print("  %-34s not factive: at mu = 0 (claim false) rho = %.3f >= 0.95" % (nm, f(Qg(0)))); gauss.append((nm, None)); continue
    if nm.startswith("essential infimum"): print("  %-34s known nowhere (rho = 0 for every mu)" % nm); gauss.append((nm, np.inf)); continue
    t = optimize.brentq(lambda m: f(Qg(m)) - (1 - A), -2, 12); gauss.append((nm, t)); print("  %-34s %.3f" % (nm, t))

# ---------- VaR backtest: exact one-sided binomial test of rate <= 1%; certificate of {rate > 1%} is 1 - P_{0.01}(Bin >= x)
def bt_law(n, r):
    xs = np.arange(n + 1); cert = 1 - stats.binom.sf(xs - 1, n, 0.01); pmf = stats.binom.pmf(xs, n, r)
    o = np.argsort(cert); return cert[o], pmf[o]
def q_disc(c, w, u):
    cw = np.cumsum(w); return c[min(np.searchsorted(cw, u - 1e-15), len(c) - 1)]
def rho_disc(name, c, w, b=B):
    cw = np.cumsum(w)
    if name == "var": return q_disc(c, w, b)
    if name == "es":                              # (1/b) * integral_0^b Q(u) du
        lo = np.concatenate([[0], cw[:-1]]); seg = np.clip(np.minimum(cw, b) - lo, 0, None); return float(np.sum(seg * c) / b)
    if name == "mean": return float(np.sum(w * c))
size = {}
print("\nVaR backtest (99% VaR, exact binomial test, alpha = 0.05): real size at rate 1%, and breach rate from which 'miscalibrated' is known")
bt = []
for n in [250, 1259, 5034]:
    c, w = bt_law(n, 0.01); sz = float(np.sum(w[c >= 1 - A]))
    row = [n, sz]
    for nm in ["var", "es", "mean"]:
        rs = np.linspace(0.0101, 0.08, 1400); vals = np.array([rho_disc(nm, *bt_law(n, r)) for r in rs])
        row.append(rs[np.argmax(vals >= 1 - A)] if np.any(vals >= 1 - A) else np.nan)
    bt.append(row); print("  n = %5d  size %.3f   VaR-known from %.2f%%   TVaR-known from %.2f%%   mean-known from %.2f%%" % (row[0], row[1], 100 * row[2], 100 * row[3], 100 * row[4]))
# chi-square Kupiec size at n = 250 for comparison
def kup_p(n, x, p=0.01):
    ph = x / n; a = (n - x) * np.log(1 - p) + (x * np.log(p) if x > 0 else 0); b = ((n - x) * np.log(1 - ph) if x < n else 0) + (x * np.log(ph) if x > 0 else 0)
    return 1 - stats.chi2.cdf(-2 * (a - b), 1)
xs = np.arange(251); print("  (chi-square Kupiec two-sided at n = 250 rejects a correct model with probability %.3f at nominal 0.05)" % stats.binom.pmf(xs, 250, 0.01)[[kup_p(250, x) <= 0.05 for x in xs]].sum())

# ---------- figure 1: Gaussian, rho of the certificate against mu
mus = np.linspace(-1, 5, 241); fig, ax = plt.subplots(figsize=(6.2, 3.1))
for (nm, f), col, ls in zip(FUN[:5], [BLUE, RED, GREEN, AMBER, GREY], ["-", "-", "--", ":", "-."]):
    ax.plot(mus, [f(Qg(m)) for m in mus], color=col, ls=ls, lw=1.6, label=nm)
ax.axhline(1 - A, color="k", lw=0.8); ax.text(-0.95, 0.965, r"$1-\alpha$", fontsize=8)
ax.axvspan(-1, 0, color=RED, alpha=0.06); ax.text(-0.5, 0.05, "claim false", ha="center", fontsize=8, color=RED)
ax.set_xlabel(r"true $\mu$"); ax.set_ylabel(r"$\rho$ of the certificate"); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=7, loc="lower right"); fig.savefig("fig_rho_gauss.pdf"); plt.close(fig)
# ---------- figure 2: backtest, rho of the certificate against true breach rate, n = 1259
fig, ax = plt.subplots(figsize=(6.2, 3.0)); rs = np.linspace(0.005, 0.035, 200)
for nm, lab, col in [("var", r"VaR$_{0.2}$ (power $\geq 0.8$)", BLUE), ("es", r"TVaR$_{0.2}$", RED), ("mean", "mean", GREEN)]:
    ax.plot(100 * rs, [rho_disc(nm, *bt_law(1259, r)) for r in rs], color=col, lw=1.6, label=lab)
ax.axhline(1 - A, color="k", lw=0.8); ax.axvline(1.0, color=GREY, ls=":", lw=1); ax.text(1.03, 0.05, "correct model", fontsize=8, color=GREY)
ax.set_xlabel("true breach rate of the 99% VaR (%)"); ax.set_ylabel(r"$\rho$ of the certificate"); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=7, loc="lower right"); fig.savefig("fig_rho_backtest.pdf"); plt.close(fig)

# ---------- checks
ok = []
# (1) validity => certificate of a false claim is stochastically below Uniform (Gaussian, mu <= 0)
uu = np.linspace(0.001, 0.999, 300); ok.append(all(np.all(Qg(m)(uu) <= uu + 1e-12) for m in [-1, -0.3, 0]))
# (2) ordering: TVaR <= VaR pointwise => TVaR-known region inside VaR-known region
ok.append(all(es_low(Qg(m)) <= var_low(Qg(m)) + 1e-12 for m in np.linspace(-1, 6, 30)))
# (3) VaR version recovers K^{alpha,beta}: threshold z_{0.95}+z_{0.8}
ok.append(abs(gauss[0][1] - (z.ppf(0.95) + z.ppf(0.8))) < 1e-3)
# (4) non-factive example: best-5% upper TVaR certifies the false claim at mu = 0
ok.append(es_up(Qg(0), 0.05) >= 0.95)
# (5) Moorean set U = {0 < mu < t}: K_x of U is 0 on every sample (contour 1 - Phi(x - mu) -> 1 as mu -> inf), so rho = 0 < 0.95 for every rho with rho(0)=0
grid = np.linspace(3.244, 80, 3000); ok.append(max(1 - np.max(1 - z.cdf(x - grid)) for x in np.linspace(-4, 8, 121)) < 1e-6)
# (6) exact binomial backtest is valid: size <= 0.05
ok.append(all(r[1] <= 0.05 + 1e-12 for r in bt))
print("\nchecks: %d/%d pass" % (sum(ok), len(ok)))
