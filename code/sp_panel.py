#!/usr/bin/env python3
"""Layer 3 on the S&P 500 example: panel standing from the reviewers' findings (panel/sp500/findings/R*.json),
the pre-committed scale (panel/sp500/PRECOMMIT.md), and the three coordinates of each breach conclusion."""
import json, glob, collections, numpy as np, pandas as pd
F = []
for f in sorted(glob.glob("../panel/sp500/findings/R?.json")): F += json.load(open(f))
ids = {x["id"] for x in F}
cnt = collections.Counter(x["strength"] for x in F)
print("finding-target entries: %d (distinct finding ids: %d); by strength: %s" % (len(F), len(ids), dict(sorted(cnt.items(), reverse=True))))
byrev = collections.Counter(x["reviewer"] for x in F); print("entries by reviewer:", dict(sorted(byrev.items())))
delta = collections.defaultdict(float); who = {}
for x in F:
    if x["strength"] > delta[x["target"]]: delta[x["target"]] = x["strength"]; who[x["target"]] = x["reviewer"]
W = ["w%d" % i for i in range(1, 9)]; C = ["C%d" % i for i in range(1, 15)]
sigma = {t: round(1 - delta[t], 3) for t in W + C + ["C-other"]}
print("standing of models:    ", {w: sigma[w] for w in W})
print("standing of statements:", {c: sigma[c] for c in C + ["C-other"]})
print("statements at full standing:", [c for c in C if sigma[c] == 1.0])

g = pd.read_csv("graded_results.csv", index_col=0)
A = np.array([[1,1,0,1,1,0,0,0],[0,1,0,1,0,1,0,0],[0,0,1,0,0,0,1,0],[0,0,0,1,0,0,0,1],[1,0,0,0,1,1,0,1],[0,1,0,0,0,1,0,1],[0,0,1,0,0,0,1,0],[0,0,0,1,0,0,0,1]], float)
tau = g.kupiec_p.values; p = g.p.values; sig = np.array([sigma[w] for w in W])
def K(gam): return np.array([np.min(np.minimum(1, 1 - gam[i] + p)) for i in range(8)])
G2 = A * tau[None, :]; np.fill_diagonal(G2, 1); G3 = A * (tau * sig)[None, :]; np.fill_diagonal(G3, 1)
rho2, rho3 = K(G2), K(G3)
stmt = {"w6": "C3", "w7": "C4", "w2": "C5", "w8": "C5"}
print("\nbreach conclusions (kappa = 0.5):")
print("world  s_K    s_CC   rho(layer 2)  rho(with standing)  statement  pi     min(rho,pi)")
rows = []
for w in ["w6", "w7", "w8", "w2"]:
    i = W.index(w); pi = min(sigma[stmt[w]], sigma[w])
    rows.append(dict(world=w, family=g.family.iloc[i], window=g.window.iloc[i], s_K=1 - tau[i], s_CC=1 - g.cc_p.iloc[i], rho=rho2[i], rho_standing=rho3[i], statement=stmt[w], pi=pi, cert=min(rho2[i], pi)))
    print("%-5s  %.3f  %.3f  %.3f         %.3f               %-9s  %.2f   %.3f" % (w, 1 - tau[i], 1 - g.cc_p.iloc[i], rho2[i], rho3[i], stmt[w], pi, min(rho2[i], pi)))
pd.DataFrame(rows).to_csv("sp_panel_results.csv", index=False)
print("\nexecution variants as worlds (reviewers' re-runs): rho(w7) = 0.553 stored; 0.355 at the 85% EVT threshold or a window ending 14 Dec;")
print("  0.09 to 0.55 out of sample (R3); 0.77 with a simulation-calibrated p-value (R3). Minimum over variants < kappa.")
print("  rho(w6) = 1 stored; 0.092 if Student-t 5y does not breach (window ending 14 Dec, or one extreme day removed).")
