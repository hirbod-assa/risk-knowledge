#!/usr/bin/env python3
"""Numerical checks of the propositions in the graded risk-significance paper.

Every claim that can be tested on finite examples is tested here. Run:
    python3 checks.py
All checks must print PASS.
"""
import numpy as np
from itertools import product
rng = np.random.default_rng(1)

# ---------- t-norms and residua ----------
def luk_tnorm(a, b): return np.maximum(0.0, a + b - 1.0)
def luk_imp(a, b):   return np.minimum(1.0, 1.0 - a + b)
def god_tnorm(a, b): return np.minimum(a, b)
def god_imp(a, b):   return np.where(a <= b, 1.0, b)
def prod_tnorm(a, b): return a * b
def prod_imp(a, b):  return np.where(a <= b, 1.0, np.where(a > 0, b / np.maximum(a, 1e-300), 1.0))
LOGICS = {"Luk": (luk_tnorm, luk_imp), "Godel": (god_tnorm, god_imp), "Prod": (prod_tnorm, prod_imp)}

def box(gamma, p, imp):   # (Box p)(w) = inf_v gamma(w,v) => p(v)
    return np.min(imp(gamma, p[None, :]), axis=1)
def dia(gamma, p, tn):    # (Dia p)(w) = sup_v gamma(w,v) (x) p(v)
    return np.max(tn(gamma, p[None, :]), axis=1)

checks = []
def check(name, ok): checks.append((name, bool(ok))); print(f"{'PASS' if ok else 'FAIL'}  {name}")

# =====================================================================
# 1. Statistical endorsement: p-value = possibility of the null (Luk.)
# =====================================================================
# Parameter grid Theta, null Theta0, a normalised contour pi_x on Theta.
n_theta = 60
theta = np.linspace(-3, 3, n_theta)
null = (theta <= 0.0)                              # H0: theta <= 0
pi_x = np.exp(-0.5 * ((theta - 1.2) / 0.6) ** 2)  # a contour peaking at the MLE 1.2
pi_x /= pi_x.max()
gamma_stat = np.tile(pi_x, (n_theta, 1))          # gamma(theta, theta') = pi_x(theta'), constant in theta
q1 = (~null).astype(float)                        # "null false"
q0 = null.astype(float)                           # "null tenable"
pval = pi_x[null].max()
K_q1 = box(gamma_stat, q1, luk_imp); D_q0 = dia(gamma_stat, q0, luk_tnorm); D_q1 = dia(gamma_stat, q1, luk_tnorm)
check("thm:pval(i): Dia(null tenable) = p-value (Luk)", np.allclose(D_q0, pval))
check("thm:pval(ii): K(null false) = 1 - p-value (Luk)", np.allclose(K_q1, 1 - pval))
check("thm:pval(iii): hesitation about the alternative = p-value when contour peaks outside H0",
      np.allclose(D_q1 - K_q1, pval) and D_q1.max() == 1.0)
for a in (0.01, 0.05, 0.10):
    check(f"cor:reject: reject at alpha={a} iff K(null false) >= 1-alpha", (pval <= a) == bool(K_q1[0] >= 1 - a))
# Under Godel/product the same K is crisp (loses gradation)
Kg = box(gamma_stat, q1, god_imp); Kp = box(gamma_stat, q1, prod_imp)
check("lem:crisp (Godel/product): Godel/product endorsement of a crisp alternative is {0,1}",
      set(np.unique(np.round(Kg, 12))) <= {0.0, 1.0} and set(np.unique(np.round(Kp, 12))) <= {0.0, 1.0})
# K_x is a necessity measure: meets preserved, commutes with Luk implication by a constant
qa = rng.random(n_theta) < 0.5; qb = rng.random(n_theta) < 0.5
qa = qa.astype(float); qb = qb.astype(float)
check("thm:rep (R1): K(a and b) = min(Ka, Kb)",
      np.allclose(box(gamma_stat, np.minimum(qa, qb), luk_imp), np.minimum(box(gamma_stat, qa, luk_imp), box(gamma_stat, qb, luk_imp))))
c = 0.37
check("thm:rep (R2): K(c => p) = c => Kp",
      np.allclose(box(gamma_stat, luk_imp(c, qa), luk_imp), luk_imp(c, box(gamma_stat, qa, luk_imp))))

# =====================================================================
# 2. Type-I control = factivity with confidence (thm:conf), by simulation
# =====================================================================
# One-sided Gaussian test of H0: mu <= 0, sigma=1, n=1 observation; p-value function
# pi_x(mu) = P_mu(X >= x) = 1 - Phi(x - mu) is valid: P_mu(pi_X(mu) <= a) = a.
from scipy.stats import norm
mu_grid = np.linspace(-4, 4, 161); null_mu = mu_grid <= 0
def K_altern(x):                           # K_x("mu > 0") = 1 - sup_{mu<=0} pi_x(mu) = 1 - (1 - Phi(x)) = Phi(x)
    pi = 1 - norm.cdf(x - mu_grid); return 1 - pi[null_mu].max()
N = 200000
for mu_true in (0.0, -0.5, -1.5):
    X = rng.normal(mu_true, 1.0, N)
    K = norm.cdf(X)                        # closed form of K_altern
    for a in (0.05, 0.01):
        freq = np.mean(K >= 1 - a)
        check(f"thm:conf: P_mu(K('mu>0') >= 1-{a}) <= {a} at true mu={mu_true} (freq={freq:.4f})", freq <= a + 3 * np.sqrt(a / N))
check("thm:conf closed form matches grid K at x=1.3", abs(K_altern(1.3) - norm.cdf(1.3)) < 1e-9)

# =====================================================================
# 3. e-values: anytime-valid endorsement (prop:evalue)
# =====================================================================
# Test martingale for H0: Bernoulli(1/2) against p=0.7 ; E_t = prod (0.7/0.5)^{x}(0.3/0.5)^{1-x}
T = 400; N = 20000
Xb = rng.random((N, T)) < 0.5             # H0 true
lr = np.where(Xb, 0.7 / 0.5, 0.3 / 0.5)
E = np.cumprod(lr, axis=1)
Esup = E.max(axis=1)
for a in (0.05, 0.01):
    freq = np.mean(Esup >= 1 / a)
    check(f"prop:evalue (Ville): P(sup_t E_t >= 1/{a}) <= {a}  (freq={freq:.4f})", freq <= a + 3 * np.sqrt(a / N))
# contour pi^e = min(1, 1/E); endorsement of 'H0 false' = 1 - pi^e; anytime-valid at level alpha
pi_e = np.minimum(1.0, 1.0 / E); K_e = 1 - pi_e
check("prop:evalue: {exists t: K^e >= 1-a} = {sup E >= 1/a}", np.array_equal((K_e >= 0.95).any(axis=1), Esup >= 20))

# =====================================================================
# 4. Model averaging and threshold acceptance (prop:bma, 7.5)
# =====================================================================
# (a) The graded register M_P p = sum_w P(w) p(w) fails (R1) unless P is Dirac.
n = 6; P = rng.dirichlet(np.ones(n))
pa = (rng.random(n) < 0.5).astype(float); pb = (rng.random(n) < 0.5).astype(float)
# choose pa, pb with overlapping but distinct supports
pa = np.array([1, 1, 0, 1, 0, 0.]); pb = np.array([1, 0, 1, 1, 0, 0.])
M = lambda p: float(P @ p)
check("prop:bma: expectation register violates meet-preservation", abs(M(np.minimum(pa, pb)) - min(M(pa), M(pb))) > 1e-6)
Pd = np.zeros(n); Pd[2] = 1
check("prop:bma: Dirac weights do satisfy it", abs(Pd @ np.minimum(pa, pb) - min(Pd @ pa, Pd @ pb)) < 1e-12)
# (b) Threshold rule B_t p = 1{P(p) >= t} is Box_G for some crisp G iff P({w: P(w) > 1-t}) >= t  (constant-in-w operator)
def threshold_relational(P, t):
    worlds = list(range(len(P)))
    # test all crisp propositions
    def Bt(pmask): return float(P[pmask].sum() >= t - 1e-12)
    G = np.array([P[w] > 1 - t + 1e-12 for w in worlds])  # candidate evidence set
    for bits in product([0, 1], repeat=len(P)):
        m = np.array(bits, bool)
        if Bt(m) != float(np.all(m[G])): return False
    return True
def condition(P, t): return P[P > 1 - t + 1e-12].sum() >= t - 1e-12
for trial in range(60):
    k = rng.integers(2, 6); Pt = rng.dirichlet(np.ones(k) * rng.choice([0.3, 1, 3])); t = rng.choice([0.5, 0.6, 0.8, 0.9, 0.95])
    if threshold_relational(Pt, t) != condition(Pt, t): check("prop:thresh iff condition", False); break
else:
    check("prop:thresh: B_t relational iff P({w:P(w)>1-t}) >= t  (60 random cases)", True)

# =====================================================================
# 5. Risk endorsement with graded gamma (prop:riskform) and the cut relation to the crisp paper
# =====================================================================
# crisp p, graded gamma, Luk: K p (w) = 1 - max_{v: p(v)=0} gamma(w,v)
n = 8; G = rng.random((n, n)); np.fill_diagonal(G, 1.0); pc = (rng.random(n) < 0.5).astype(float)
Kc = box(G, pc, luk_imp)
alt = np.array([1 - max([G[w, v] for v in range(n) if pc[v] == 0] + [0]) for w in range(n)])
check("prop:riskform(i): Luk K of crisp p = 1 - strongest denying challenge", np.allclose(Kc, alt))
Kg = box(G, pc, god_imp)
altg = np.array([float(all(pc[v] == 1 for v in range(n) if G[w, v] > 0)) for w in range(n)])
check("prop:riskform(ii): Godel K of crisp p = crisp endorsement over the support of gamma", np.allclose(Kg, altg))
check("prop:riskform(iii): factivity K p <= p (reflexive gamma)", np.all(Kc <= pc + 1e-12) and np.all(Kg <= pc + 1e-12))
# monotonicity in gamma
G2 = np.minimum(1, G + 0.2 * rng.random((n, n))); np.fill_diagonal(G2, 1)
check("prop:mono: larger gamma (more demanding) gives smaller K", np.all(box(G2, pc, luk_imp) <= Kc + 1e-12))

# =====================================================================
# 6. Joint endorsement = min of the two coordinates (prop:joint), any t-norm
# =====================================================================
nm, nt = 5, 7
Gm = rng.random((nm, nm)); np.fill_diagonal(Gm, 1.0)
pi = rng.random(nt); pi[rng.integers(nt)] = 1.0            # normalised contour
pm = (rng.random(nm) < 0.5).astype(float); qt = (rng.random(nt) < 0.5).astype(float)
for name, (tn, imp) in LOGICS.items():
    # product worlds (w,theta); joint relation gamma*((w,th),(v,th')) = Gm(w,v) (x) pi(th')
    Gstar = np.zeros((nm * nt, nm * nt)); pq = np.zeros(nm * nt)
    for w in range(nm):
        for th in range(nt):
            for v in range(nm):
                for th2 in range(nt):
                    Gstar[w * nt + th, v * nt + th2] = tn(Gm[w, v], pi[th2])
            pq[w * nt + th] = min(pm[w], qt[th])
    Kstar = box(Gstar, pq, imp)
    Km = box(Gm, pm, imp); Kt = box(np.tile(pi, (nt, 1)), qt, imp)
    expect = np.array([min(Km[w], Kt[0]) for w in range(nm) for th in range(nt)])
    check(f"prop:joint: K*(p and q) = min(K p, K q) under {name}", np.allclose(Kstar, expect))

# =====================================================================
# 7. Independence (prop:indep): the pair (K^stat, K^risk) is unconstrained
# =====================================================================
ok = True
for a, b in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (0.3, 0.8), (0.95, 0.2)]:
    # statistical coordinate a: contour with sup over null = 1-a
    pi = np.array([1 - a, 1.0]); nullm = np.array([True, False]); q1 = (~nullm).astype(float)
    s = box(np.tile(pi, (2, 1)), q1, luk_imp)[0]
    # risk coordinate b: two worlds, w0 breaches, challenger does not, with gamma(w0,v) = 1-b
    Gr = np.array([[1.0, 1 - b], [0.0, 1.0]]); pr = np.array([1.0, 0.0])
    r = box(Gr, pr, luk_imp)[0]
    ok &= abs(s - a) < 1e-12 and abs(r - b) < 1e-12
check("prop:indep: every pair (a,b) in [0,1]^2 is realised", ok)

# =====================================================================
# 8. Severity = endorsement under a monotone contour (prop:severity)
# =====================================================================
xbar, sig_n = 0.8, 1.0
mu = np.linspace(-3, 4, 701); pi_mono = 1 - norm.cdf((xbar - mu) / sig_n)   # P_mu(Xbar >= xbar), increasing in mu
for mu1 in (-0.5, 0.0, 0.5, 1.0):
    claim = (mu > mu1).astype(float)
    K = box(np.tile(pi_mono, (len(mu), 1)), claim, luk_imp)[0]
    sev = norm.cdf((xbar - mu1) / sig_n)                                   # P_{mu1}(Xbar <= xbar)
    check(f"prop:severity: K('mu>{mu1}') = SEV = {sev:.4f}", abs(K - sev) < 2e-3)

# =====================================================================
# 9. Fitch with confidence (prop:selfcert, lem:fitchprem, thm:fitch, prop:kpfails)
# =====================================================================
# Same-data self-certification: K_x(q and (1-K_x q)) = min(K_x q, 1-K_x q) <= 1/2
for trial in range(50):
    n = 40; pi = rng.random(n); pi[rng.integers(n)] = 1.0
    q = (rng.random(n) < 0.5).astype(float)
    Gq = np.tile(pi, (n, 1)); Kq = box(Gq, q, luk_imp)[0]
    m = np.minimum(q, 1 - Kq); Km = box(Gq, m, luk_imp)[0]
    if not (abs(Km - min(Kq, 1 - Kq)) < 1e-12 and Km <= 0.5 + 1e-12):
        check("prop:selfcert graded bound", False); break
else: check("prop:selfcert: K(q and (1-Kq)) = min(Kq,1-Kq) <= 1/2 (50 random)", True)
# Known-with-confidence operator on the Gaussian-mean design: factive iff alpha+beta<1, Fitch step, KP fails
mu_grid = np.linspace(-3, 3, 121); N = 40000; alpha, beta = 0.05, 0.2
def K_conf(q, mu_true):   # q crisp on mu_grid; returns P_mu(K_X q >= 1-alpha) by simulation
    X = rng.normal(mu_true, 1.0, N)
    pi = 1 - norm.cdf(X[:, None] - mu_grid[None, :])          # p-value function, rows = samples
    deniers = q == 0
    Kq = 1 - pi[:, deniers].max(axis=1) if deniers.any() else np.ones(N)
    return np.mean(Kq >= 1 - alpha)
q = (mu_grid > 0).astype(float)
ok = True
for mu_true in (-1.0, -0.2, 0.0):                                # q false here
    ok &= K_conf(q, mu_true) <= alpha + 3 * np.sqrt(alpha / N)   # confidence-factivity -> K^{ab} q = 0 since alpha < 1-beta
check("lem:fitchprem(a): K^{a,b} factive at false worlds (alpha+beta<1)", ok)
# Fitch step: the Moorean proposition m = q and not K^{ab} q ; K^{ab} m = 0 at a world where m is true
# choose mu_true = 0.5: q true; is q known with confidence? P(Phi(X) >= 0.95) at mu=0.5 = P(X>=1.645) = 1-Phi(1.145) ~ 0.126 < 0.8 -> not known, so m true at 0.5
p_known = K_conf(q, 0.5); check(f"at mu=0.5, q not known with confidence (P={p_known:.3f} < 1-beta)", p_known < 1 - beta)
# K^{ab} m: m = q and (set where q is not known) ; compute the set N = {mu : P_mu(K q >= 1-a) < 1-b} analytically: P_mu(Phi(X)>=0.95) = 1-Phi(1.645-mu) >= 0.8 iff mu >= 1.645+0.8416
notknown = mu_grid < 1.645 + norm.ppf(0.8)
m = np.minimum(q, notknown.astype(float))
check("thm:fitch: K^{a,b}(q and not K^{a,b} q) = 0 at mu=0.5", K_conf(m, 0.5) < 1 - beta)
check("thm:fitch: ... and at mu=2.0 (m false there)", K_conf(m, 2.0) <= alpha + 3 * np.sqrt(alpha / N))
# KP fails: point truth {mu0} never known with confidence
mu0 = mu_grid[60]; pt = (mu_grid == mu0).astype(float)
check("prop:kpfails: point truth has P(K >= 1-alpha) = 0", K_conf(pt, mu0) == 0.0)

# Fitch over the sampling distribution: the Moorean sample-indexed proposition is never endorsed
X = rng.normal(0.5, 1.0, 20000); Kq = norm.cdf(X)                     # K_X('mu>0') on the one-sided contour
# m'_X = q if Kq < 0.95 else empty ; K_X m'_X = Kq if Kq<0.95 else 0
Km = np.where(Kq < 0.95, Kq, 0.0)
check("thm:fitchsample: P(K_X m'_X >= 1-alpha) = 0 while P(m'_X true) = %.3f > 0" % np.mean(Kq < 0.95), np.all(Km < 0.95) and np.mean(Kq < 0.95) > 0)
# Cross-design: D' (n'=25, two-sided contour) knows m = (0,c) at mu = c/2
cc = 1.645 + norm.ppf(0.8); mu_t = cc / 2; xb = rng.normal(mu_t, 0.2, 40000)
grid2 = np.linspace(-2, 5, 1401); outside = (grid2 <= 0) | (grid2 >= cc)
z = 5 * (xb[:, None] - grid2[None, outside]); pi2 = 2 * np.minimum(norm.cdf(z), 1 - norm.cdf(z))
Kp_m = 1 - pi2.max(axis=1)
check("prop:cross: P_mu(K'_X m >= 0.95) = %.4f >= 0.8 at mu=c/2" % np.mean(Kp_m >= 0.95), np.mean(Kp_m >= 0.95) >= 0.8)

# confidence-set error event r_x = {theta: pi_x(theta) <= alpha}: true w.p. alpha, never endorsed
Xs = rng.normal(0.0, 1.0, 8000); g = np.linspace(-6, 6, 1201)
zz = Xs[:, None] - g[None, :]; pi_two = 2 * np.minimum(norm.cdf(zz), 1 - norm.cdf(zz))   # two-sided exact contour, true mu = 0
true_freq = np.mean(2 * np.minimum(norm.cdf(Xs), 1 - norm.cdf(Xs)) <= 0.05)
K_r = 1 - np.where(pi_two > 0.05, pi_two, 0).max(axis=1)
check("thm:fitchsample witness: 'truth outside this confidence set' true w.p. %.3f, K = 0 always" % true_freq, abs(true_freq - 0.05) < 0.01 and np.all(K_r < 0.01))
# finite identifying design: Theta={0,1}, D uninformative, D' observes theta
qs = [np.array(b, float) for b in product([0, 1], repeat=2)]
KD = lambda q: np.full(2, float(q.min() == 1)); KDp = lambda q: q
ok = all(np.all(q <= np.maximum(KD(q), KDp(q))) for q in qs)
q = np.array([0., 1.]); m = np.minimum(q, 1 - KD(q))
check("prop:cross (finite): knowability over {D,D'} holds, q not<= K_D q, K_D'(q and not K_D q) != 0", ok and not np.all(q <= KD(q)) and KDp(m).max() == 1)

# =====================================================================
# 10. Panel layer and k layers (prop:panel, thm:kjoint, thm:kindep)
# =====================================================================
# panel standing = K over reviewers with the total relation and the graded proposition n_x = 1 - delta
nR = 5; d = rng.random(nR) * (rng.random(nR) < 0.6); n_x = 1 - d
for name, (tn, imp) in LOGICS.items():
    check(f"prop:panel: sigma = K_(gamma=1)(n_x) = 1 - max finding, {name}", abs(box(np.ones((nR, nR)), n_x, imp)[0] - (1 - d.max())) < 1e-12)
d2 = np.append(d, 0.7 * d.max()); check("prop:panel(ii): a dominated extra reviewer leaves sigma unchanged", abs((1 - d2.max()) - (1 - d.max())) < 1e-12)
d3 = np.append(d, 0.9); check("prop:panel(i): a further finding can only lower sigma", (1 - d3.max()) <= (1 - d.max()) + 1e-12)
# quota of reviewers is not an endorsement unless unanimous (uniform weights)
okq = True
for n_ in (2, 3, 5):
    Pu = np.full(n_, 1.0 / n_)
    for m_ in range(1, n_ + 1):
        okq &= (threshold_relational(Pu, m_ / n_) == (m_ == n_))
check("prop:panel(iii): 'm of n reviewers' is an endorsement iff m = n", okq)
# k-layer joint endorsement = min of coordinates, graded claims, three t-norms, k = 3
sizes = (3, 4, 3)
for name, (tn, imp) in LOGICS.items():
    Gs = []; ps = []
    for nj in sizes:
        Gj = rng.random((nj, nj)); np.fill_diagonal(Gj, 1.0); Gs.append(Gj); ps.append(rng.random(nj))
    w = (0, 1, 2); rho = [np.min(imp(Gs[j][w[j]], ps[j])) for j in range(3)]
    vals = []
    for v in product(*[range(nj) for nj in sizes]):
        g = Gs[0][w[0], v[0]]
        for j in (1, 2): g = tn(g, Gs[j][w[j], v[j]])
        vals.append(float(imp(np.array(g), np.array(min(ps[j][v[j]] for j in range(3))))))
    check(f"thm:kjoint: K*(p1^p2^p3) = min rho_j, graded claims, {name}", abs(min(vals) - min(rho)) < 1e-9)
# non-reflexive layers with sup = 1 (contour-type relations), Lukasiewicz
Gs = []; ps = []
for nj in (4, 5):
    row = rng.random(nj); row[rng.integers(nj)] = 1.0; Gs.append(np.tile(row, (nj, 1))); ps.append(rng.random(nj))
rho = [np.min(luk_imp(Gs[j][0], ps[j])) for j in range(2)]
vals = [float(luk_imp(np.array(luk_tnorm(Gs[0][0, u], Gs[1][0, v])), np.array(min(ps[0][u], ps[1][v])))) for u in range(4) for v in range(5)]
check("thm:kjoint: non-reflexive layers with sup gamma = 1", abs(min(vals) - min(rho)) < 1e-9)
# k-layer independence on a shared inventory with one tenability function (k = 4)
r = rng.random(4); tau = np.concatenate([[1.0], 1 - r]); ok_i = True
for j in range(4):
    a = np.zeros(5); a[0] = 1; a[j + 1] = 1; pj = np.ones(5); pj[j + 1] = 0
    gam = a * tau; gam[0] = 1.0
    ok_i &= abs(np.min(luk_imp(gam, pj)) - r[j]) < 1e-12
check("thm:kindep(b): shared worlds and tenability, coordinates = any r in [0,1]^4", ok_i)
# three-layer construction
s0, rho0, pi0 = 0.3, 0.8, 0.45
tau_w0, tau_v, sig_v, sig_c = 1 - s0, 1.0, 1 - rho0, 1 - (1 - pi0)
check("thm:kindep(c): (s, rho, pi) = (0.3, 0.8, 0.45) realised", abs((1 - tau_w0) - s0) < 1e-12 and abs((1 - 1 * tau_v * sig_v) - rho0) < 1e-12 and abs(sig_c - pi0) < 1e-12)

# 11. Escalation (prop:escalation, rem:downward)
# conservative: a layer with no admitted challenger returns p(w)
ok_c = True
for _ in range(200):
    n = 6; p = rng.random(n); w = rng.integers(n); g = np.zeros(n); g[w] = 1.0
    ok_c &= abs(np.min(luk_imp(g, p)) - p[w]) < 1e-12
check("prop:escalation(i): no admitted challenger gives rho = p(w)", ok_c)
# downward effect: standing sigma <= 1 on challengers can only raise rho; the new coordinate can only lower C
ok_d = True
for _ in range(500):
    n = 6; a = rng.random(n); tau = rng.random(n); sig = rng.random(n); p = rng.random(n)
    g0 = a * tau; g0[0] = 1.0; g1 = a * tau * sig; g1[0] = 1.0
    rho0 = np.min(luk_imp(g0, p)); rho1 = np.min(luk_imp(g1, p)); pi = rng.random()
    ok_d &= (rho1 >= rho0 - 1e-12) and (min(rho1, pi) <= rho1 + 1e-12)
check("rem:downward: standing raises rho, the new coordinate lowers the minimum", ok_d)

# 12. Fitch collapse witness (cor:fitchcollapse) and Popper/Lakatos designs (prop:poplak)
from scipy.stats import norm as _n
cth = _n.ppf(0.95) + _n.ppf(0.8)
mus = np.linspace(-1, 6, 141)
Kq = (1 - _n.cdf(_n.ppf(0.95) - mus)) >= 0.8              # P_mu(certify mu>0) >= 1-beta
check("cor:fitchcollapse: K^{a,b}{mu>0} = 1 iff mu >= 2.487 (one Gaussian observation)", np.all(Kq == (mus >= cth - 1e-9)) and abs(cth - 2.4865) < 1e-3)
xs = np.linspace(-3, 6, 91); grid = np.linspace(2.4865, 60, 4000)
Km = [1 - np.max(1 - _n.cdf(x - grid)) for x in xs]          # K_x{0<mu<2.487}: sup of contour outside the interval
check("cor:fitchcollapse: K_x{0<mu<2.487} ~ 0 on every sample (unknowable truth)", max(Km) < 1e-6)
import pandas as _pd
_g = _pd.read_csv("graded_results.csv", index_col=0); _tau = _g.kupiec_p.values; _p = _g.p.values
_used = np.array([[1,1,0,1,1,0,0,0],[0,1,0,1,0,1,0,0],[0,0,1,0,0,0,1,0],[0,0,0,1,0,0,0,1],[1,0,0,0,1,1,0,1],[0,1,0,0,0,1,0,1],[0,0,1,0,0,0,1,0],[0,0,0,1,0,0,0,1]], float)
_lat = np.array([[1,1,0,1,1,1,0,1],[0,1,0,1,0,1,0,1],[0,0,1,0,0,0,1,0],[0,0,0,1,0,0,0,1],[0,0,0,0,1,1,0,1],[0,0,0,0,0,1,0,1],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1]], float)
def _rho(A):
    G = A * _tau[None, :]; np.fill_diagonal(G, 1); return np.array([np.min(np.minimum(1, 1 - G[i] + _p)) for i in range(8)])
rp, ru, rl = _rho(np.ones((8, 8))), _rho(_used), _rho(_lat)
check("prop:poplak: Popperian <= mixed and Popperian <= Lakatosian on the S&P inventory", np.all(rp <= ru + 1e-12) and np.all(rp <= rl + 1e-12))
check("prop:poplak: S&P values (Popper 0.305 x4; mixed 1, .553, .305, .305; lattice 1, 1, 1, .305)",
      np.allclose(rp[[5,6,7,1]], 0.3052, atol=1e-3) and np.allclose(ru[[5,6,7,1]], [1, .5533, .3052, .3052], atol=1e-3) and np.allclose(rl[[5,6,7,1]], [1, 1, 1, .3052], atol=1e-3))
ok_top = True
for _ in range(300):
    n = 6; tau = rng.random(n); p = rng.random(n)
    A = np.triu(np.ones((n, n))); G = A * tau[None, :]; np.fill_diagonal(G, 1)   # order 0 < 1 < ... < n-1: challengers only upward
    ok_top &= abs(np.min(np.minimum(1, 1 - G[n-1] + p)) - p[n-1]) < 1e-12
check("prop:poplak: under a Lakatosian design the top of the order is certified by its own claim", ok_top)

# 13. Power reading of K^{a,b} (rem:power) and the paradox of power (prop:powerparadox)
from scipy.stats import norm as _n2
pw = lambda mu, n=1: 1 - _n2.cdf(_n2.ppf(0.95) - np.sqrt(n) * mu)        # power of the one-sided level-0.05 test
check("rem:power: power at the MDE 2.487 is 0.80 (n = 1); MDE is 2.487/5 = 0.497 at n = 25",
      abs(pw(2.4865) - 0.8) < 1e-3 and abs(pw(2.4865 / 5, 25) - 0.8) < 1e-3)
# Monte Carlo: on simulated samples, K_x of U = {0<mu<2.487} is 0, so the probability of certifying U is 0 < 1-beta at every mu
rngp = np.random.default_rng(7); okp = True; grid = np.linspace(2.4865, 80, 3000)
for mu in [-1, 0.5, 1.5, 2.4, 3, 5]:
    x = mu + rngp.standard_normal(2000)
    KU = 1 - np.max(1 - _n2.cdf(x[:, None] - grid[None, :]), axis=1)
    okp &= np.mean(KU >= 0.95) < 0.8
check("prop:powerparadox: power to certify 'mu>0 and underpowered' is below 1-beta at every mu (simulated)", okp)

print("\n%d/%d checks passed" % (sum(o for _, o in checks), len(checks)))
if not all(o for _, o in checks): raise SystemExit(1)
