#!/usr/bin/env python3
"""Graded risk significance on the eight-world S&P 500 example.

Reads backtest_results.csv (produced by backtest_orig.py) and the raw price
series, and produces every number and figure of the worked example:
  * graded evidence relation gamma (AIC-based nesting challenges, window challenges)
  * Lukasiewicz endorsement K p, risk p-value r, blocking strengths
  * statistical coordinate: Kupiec / Christoffersen p-values, and the
    binomial p-value function of the exceedance rate as a possibility contour
  * joint (two-coordinate) classification
  * model-averaging (Akaike-weight) threshold rule: relational or not
  * significance curves K_c p(w) as the capital line c varies
Figures go to ../fig, numbers to outputs.txt.
"""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import *   # colours, rc

out = open("outputs.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")

res = pd.read_csv("backtest_results.csv")
res["world"] = ["w%d" % (i + 1) for i in range(len(res))]
res = res.set_index("world")
fam = res["fam"].to_dict(); win = res["win"].to_dict()
ES = res["ES"].to_dict(); AIC = res["AIC"].to_dict()
W = list(res.index)
C = 4.0                                   # capital line, % daily loss
DELTA_CRISP = 10.0                        # AIC margin of the crisp standard

# ---------------------------------------------------------------- evidence relation
nest_rank = {"Normal": 0, "Student-t": 1, "GH": 2, "EVT": None}   # Normal < t < GH ; EVT outside
TEN = res["kupiec_p"].to_dict()           # statistical tenability of a world's own coverage
def admissible(w, v):
    """Structural admissibility a(w,v) in [0,1]: nesting (AIC-discounted) or window challenge."""
    if v == w: return 1.0
    if fam[v] == fam[w] and win[v] != win[w]: return 1.0          # data-robustness challenge
    if win[v] != win[w]: return 0.0
    rw, rv = nest_rank[fam[w]], nest_rank[fam[v]]
    if rw is None or rv is None or rv <= rw: return 0.0             # only a nesting generalisation challenges
    d = AIC[v] - AIC[w]                                              # positive = challenger fits worse
    return float(min(1.0, np.exp(-max(d, 0.0) / 2.0)))               # Akaike-type relative evidence
def gamma(w, v):
    """Graded challenge strength: admissibility times the challenger's own statistical tenability.
    A challenger whose VaR the data reject (Kupiec) is a weak challenger. gamma(w,w)=1 (reflexive)."""
    if v == w: return 1.0
    return admissible(w, v) * TEN[v]
A = np.array([[admissible(w, v) for v in W] for w in W])
say("Structural admissibility a(w,v):"); say(pd.DataFrame(A, index=W, columns=W).round(4).to_string())
say("Tenability tau(v) = Kupiec p-value of v:", {w: round(TEN[w], 4) for w in W})
G = np.array([[gamma(w, v) for v in W] for w in W])
say("Graded evidence relation gamma(w,v) (rows w, cols v):")
say(pd.DataFrame(G, index=W, columns=W).round(4).to_string())
crisp = A >= np.exp(-DELTA_CRISP / 2) - 1e-12
say("\nCrisp cut a(w,v) >= e^{-5} reproduces the companion paper's evidence sets:")
for i, w in enumerate(W): say(" ", w, "->", [W[j] for j in range(len(W)) if crisp[i, j]])

# ---------------------------------------------------------------- operators
def luk_box(G, p): return np.min(np.minimum(1.0, 1.0 - G + p[None, :]), axis=1)
def luk_dia(G, p): return np.max(np.maximum(0.0, G + p[None, :] - 1.0), axis=1)
def god_box(G, p): return np.min(np.where(G <= p[None, :], 1.0, p[None, :]), axis=1)

p_crisp = np.array([1.0 if ES[w] > C else 0.0 for w in W])
Kp = luk_box(G, p_crisp); Dp = luk_dia(G, p_crisp); r = 1 - Kp
# strongest denying challenger
block = []
for i, w in enumerate(W):
    den = [(G[i, j], W[j]) for j in range(len(W)) if p_crisp[j] == 0 and G[i, j] > 0]
    block.append(max(den) if den else (0.0, "-"))
tab = pd.DataFrame({"family": [fam[w] for w in W], "window": [win[w] for w in W],
                    "ES": [ES[w] for w in W], "p": p_crisp, "K_p": Kp, "r_p": r,
                    "blocker": [b[1] for b in block], "gamma_block": [b[0] for b in block],
                    "Dia_p": Dp, "kupiec_p": res["kupiec_p"].values, "cc_p": res["cc_p"].values}, index=W)
say("\nGraded risk verdict at c=4.0 (Lukasiewicz):")
say(tab.round(4).to_string())

piv = {W[j]: float(sum(p_crisp[i] * G[i, j] * (1 - p_crisp[j]) for i in range(len(W)) if i != j)) for j in range(len(W))}
say("\nGraded pivotality varpi(v) = sum_{w != v} p(w) gamma(w,v)(1-p(v)) (strength with which v overturns breaching worlds):", {k: round(v, 4) for k, v in piv.items()})

# sensitivity: tenability from the conditional-coverage (Christoffersen) p-value instead of Kupiec
TEN_CC = res["cc_p"].to_dict()
Gcc = np.array([[1.0 if v == w else admissible(w, v) * TEN_CC[v] for v in W] for w in W])
Kcc = luk_box(Gcc, p_crisp)
say("\nSensitivity: K p with tau = Christoffersen CC p-value:", dict(zip(W, Kcc.round(4))))
say("  active pivotality under CC tenability:", {W[j]: round(float(sum(p_crisp[i]*Gcc[i,j]*(1-p_crisp[j]) for i in range(len(W)) if i!=j)),4) for j in range(len(W))})

# graded breach by distance past the line (companion paper's reading) under Luk and Godel
p_tilde = np.array([min(1.0, max(0.0, (ES[w] - C) / C)) for w in W])
say("\nGraded breach p~ = clip((ES-c)/c):", dict(zip(W, p_tilde.round(4))))
say("Luk   K p~:", dict(zip(W, luk_box(G, p_tilde).round(4))))
say("Godel K p~:", dict(zip(W, god_box(G, p_tilde).round(4))))

# ---------------------------------------------------------------- statistical coordinate as a contour
# p-value function of the exceedance probability pi0 for world w: two-sided binomial LR (Kupiec) p-value
# at hypothesised pi0; validity holds asymptotically (chi2_1).
def kupiec_pfun(n, x, pi0):
    pi0 = np.asarray(pi0, float); pih = x / n
    ll0 = (n - x) * np.log(1 - pi0) + x * np.log(pi0)
    ll1 = (n - x) * np.log(1 - pih) + x * np.log(pih)
    return 1 - stats.chi2.cdf(2 * (ll1 - ll0), 1)
grid = np.unique(np.concatenate([np.linspace(0.002, 0.035, 600), res["exc"].values / res["n"].values]))
say("\nStatistical coordinate: s = K_x('coverage is not 1%') = 1 - Kupiec p, and the contour at pi0=1%:")
for w in W:
    n, x = int(res.loc[w, "n"]), int(res.loc[w, "exc"])
    pf = kupiec_pfun(n, x, grid)
    say(f"  {w} {fam[w]:10s} {win[w]}  exc={x}/{n}  pi0=1%: p={kupiec_pfun(n,x,0.01):.4f}  s={1-kupiec_pfun(n,x,0.01):.4f}"
        f"  Dia('rate>1.5%')={pf[grid>0.015].max():.3f}  K('rate<=1.5%')={1-pf[grid>0.015].max():.3f}")

# ---------------------------------------------------------------- joint classification
S = 1 - res["kupiec_p"].values            # endorsement of 'the model's coverage is wrong'
Scc = 1 - res["cc_p"].values
say("\nTwo coordinates (s_Kupiec, s_CC ; rho = K p) and joint = min(s, rho) for the breach-and-misfit conjunction:")
for i, w in enumerate(W):
    say(f"  {w} {fam[w]:10s} {win[w]}  s_K={S[i]:.3f} s_CC={Scc[i]:.3f}  rho={Kp[i]:.4f}  min(s_CC,rho)={min(Scc[i],Kp[i]):.4f}")

# ---------------------------------------------------------------- model averaging / threshold rule
say("\nAkaike weights within each window and the threshold rule 'P(breach) >= t':")
for wl in ("D1", "D2"):
    idx = [w for w in W if win[w] == wl]
    a = np.array([AIC[w] for w in idx]); wts = np.exp(-(a - a.min()) / 2); wts /= wts.sum()
    pb = float(sum(wts[k] for k, w in enumerate(idx) if ES[w] > C))
    say(f"  {wl}: weights", dict(zip(idx, wts.round(4))), f" P(breach)={pb:.4f}")
    for t in (0.25, 0.44, 0.5, 0.9, 0.95):
        mass_heavy = wts[wts > 1 - t].sum()
        say(f"     t={t}: verdict={'accept' if pb>=t else 'reject'};  P(w:P(w)>1-t)={mass_heavy:.4f} -> rule {'IS' if mass_heavy>=t else 'is NOT'} an endorsement over any challenger set")

say("\nEqual-weight ensemble of the four families (per window): quota rules")
for wl in ("D1", "D2"):
    idx = [w for w in W if win[w] == wl]; wts = np.full(4, 0.25)
    nb = sum(ES[w] > C for w in idx)
    for t, lab in ((0.5, "majority (2 of 4)"), (0.75, "3 of 4"), (1.0, "unanimity")):
        heavy = wts[wts > 1 - t + 1e-12].sum()
        say(f"  {wl}: breaching={nb}/4; rule '{lab}' (t={t}): verdict={'accept' if nb/4>=t-1e-12 else 'reject'}; "
            f"P(w:P(w)>1-t)={heavy:.2f} -> {'IS' if heavy>=t-1e-12 else 'is NOT'} relational")

# ---------------------------------------------------------------- significance curves in c
cs = np.linspace(2.0, 6.0, 401)
Kc = np.array([luk_box(G, np.array([1.0 if ES[w] > c else 0.0 for w in W])) for c in cs])   # (len(cs), 8)
say("\nLargest capital line certified (K p = 1) and largest with K p >= 0.5, per world:")
for i, w in enumerate(W):
    c1 = cs[Kc[:, i] >= 1 - 1e-9]; c5 = cs[Kc[:, i] >= 0.5]
    say(f"  {w} {fam[w]:10s} {win[w]}: ES={ES[w]:.2f}  c*(kappa=1)={c1.max() if len(c1) else float('nan'):.2f}  c*(kappa=0.5)={c5.max() if len(c5) else float('nan'):.2f}")

# ================================================================ figures
# Fig 1: exceedances (Normal vs Student-t, long window) -- recomputed from the raw series
df = pd.read_csv("../data/sp500_daily.csv"); df["Date"] = pd.to_datetime(df["Date"]); df = df.sort_values("Date")
px = df["Adj Close"].to_numpy(float); loss = -100 * np.diff(np.log(px)); ld = df["Date"].iloc[1:].reset_index(drop=True)
end = pd.Timestamp("2018-12-21"); start = end - pd.DateOffset(years=20); m = ((ld >= start) & (ld <= end)).to_numpy()
L, D = loss[m], ld[m]
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
for ax, w, col in ((axes[0], "w5", C_ACCENT), (axes[1], "w6", C_MAIN)):
    v = res.loc[w, "VaR"]; hit = L > v
    ax.plot(D, L, color="0.75", lw=0.4); ax.axhline(v, color=col, ls="--", lw=1)
    ax.plot(D[hit], L[hit], ".", color=col, ms=3)
    ax.set_ylabel("daily loss (%)"); ax.set_ylim(-6, 12)
    ax.text(0.01, 0.9, f"{fam[w]}, 20y window: VaR$_{{0.99}}$={v:.2f}%, {int(res.loc[w,'exc'])} exceedances / {int(res.loc[w,'n'])} days",
            transform=ax.transAxes, fontsize=8, va="top")
fig.tight_layout(); fig.savefig("../fig/fig_exceedances.pdf"); plt.close(fig)

# Fig 2: p-value functions as possibility contours (long window, four families)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
cols = {"Normal": C_ACCENT, "Student-t": C_MAIN, "EVT": C_GREY, "GH": C_SOFT}
for w in ("w5", "w6", "w7", "w8"):
    n, x = int(res.loc[w, "n"]), int(res.loc[w, "exc"])
    ax.plot(100 * grid, kupiec_pfun(n, x, grid), color=cols[fam[w]], lw=1.4, label=f"{fam[w]} ({x}/{n})")
ax.axvline(1.0, color="k", lw=0.8, ls=":"); ax.text(1.02, 0.95, "null: 1% coverage", fontsize=8, va="top")
ax.set_xlabel("hypothesised exceedance rate $\\pi_0$ (%)"); ax.set_ylabel("$\\pi_x(\\pi_0)$ = p-value function")
ax.set_xlim(0.2, 3.0); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig("../fig/fig_contours.pdf"); plt.close(fig)

# Fig 3: the two-coordinate plane
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.axhline(0.5, color="0.8", lw=0.8); ax.axvline(0.95, color="0.8", lw=0.8)
OFF = {"w1": (-0.03, 0.12, "right"), "w5": (-0.03, 0.06, "right"), "w2": (0.02, 0.03, "left"), "w4": (-0.03, 0.19, "right"),
       "w3": (-0.03, 0.26, "right"), "w6": (-0.03, -0.04, "right"), "w7": (-0.03, 0.03, "right"), "w8": (-0.03, -0.08, "right")}
for i, w in enumerate(W):
    x, y = Scc[i], Kp[i]
    ax.plot(x, y, "o", color=C_MAIN if win[w] == "D2" else C_ACCENT, ms=7, mfc="none" if win[w] == "D1" else None)
    dx, dy, ha = OFF[w]
    ax.annotate(f"{w} {fam[w]} {win[w]}", (x, y), xytext=(x + dx, y + dy), fontsize=7, ha=ha,
                arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5))
ax.set_xlabel("statistical coordinate $s = 1 - p_{\\mathrm{CC}}$ (model misfit endorsed)")
ax.set_ylabel("risk coordinate $\\rho = \\mathsf{K}p(w)$ (breach endorsed)")
ax.set_xlim(-0.02, 1.05); ax.set_ylim(-0.05, 1.08)
ax.text(0.02, 1.02, "robust-but-quiet", fontsize=8, color="0.4"); ax.text(0.96, 1.02, "certified", fontsize=8, color="0.4", ha="right")
ax.text(0.02, -0.03, "excluded / no breach", fontsize=8, color="0.4"); ax.text(0.96, -0.03, "fragile-significant", fontsize=8, color="0.4", ha="right")
fig.tight_layout(); fig.savefig("../fig/fig_plane.pdf"); plt.close(fig)

# Fig 4: significance curves K_c p(w) versus c
fig, ax = plt.subplots(figsize=(6.4, 3.4))
styles = {"D1": "--", "D2": "-"}
for i, w in enumerate(W):
    ax.plot(cs, Kc[:, i], ls=styles[win[w]], color=cols[fam[w]], lw=1.3, label=f"{w} {fam[w]} {win[w]}")
ax.axvline(C, color="k", lw=0.8, ls=":")
ax.set_xlabel("capital line $c$ (% daily loss)"); ax.set_ylabel("$\\mathsf{K}\\,p_c\\,(w)$")
ax.set_ylim(-0.03, 1.05); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig("../fig/fig_curves.pdf"); plt.close(fig)

# Fig 5: the risk p-value against the statistical p-value per world (log scale), i.e. hesitation view
tab.to_csv("graded_results.csv")
out.close()
print("\nfigures written to ../fig, numbers to outputs.txt and graded_results.csv")
