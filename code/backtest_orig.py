#!/usr/bin/env python3
"""
Fit 4 tail families on 2 windows of real S&P 500 daily losses.
For each world: VaR_0.99, ES_0.99, AIC, and backtests of the 99% VaR
(Kupiec POF unconditional coverage + Christoffersen independence &
conditional coverage) counting exceedances in-window.

We report p-values so every 'significant / not significant' claim in the
deck is backed by a real number.
"""
import numpy as np, pandas as pd
from scipy import stats, optimize
np.random.seed(0)

df = pd.read_csv("../data/sp500_daily.csv")
df["Date"] = pd.to_datetime(df["Date"]); df = df.sort_values("Date").reset_index(drop=True)
px = df["Adj Close"].to_numpy(float)
loss = -100.0*np.diff(np.log(px))                      # percent daily loss
ld = df["Date"].iloc[1:].reset_index(drop=True)

def window(yrs, end="2018-12-21"):
    end=pd.Timestamp(end); start=end-pd.DateOffset(years=yrs)
    m=(ld>=start)&(ld<=end); return loss[m.to_numpy()]
D1, D2 = window(5), window(20)
ALPHA = 0.99            # VaR/ES level
PV = 1-ALPHA            # 0.01 target exceedance rate

# ---------- fitted VaR, ES, AIC per family ----------
def fit_normal(x):
    mu,sg=x.mean(),x.std(ddof=0)
    var=mu+sg*stats.norm.ppf(ALPHA)
    es =mu+sg*stats.norm.pdf(stats.norm.ppf(ALPHA))/PV
    aic=2*2-2*np.sum(stats.norm.logpdf(x,mu,sg))
    return var,es,aic
def fit_t(x):
    nu,lo,sc=stats.t.fit(x)
    var=stats.t.ppf(ALPHA,nu,lo,sc)
    es =np.mean(stats.t.ppf(np.linspace(ALPHA,1-1e-7,400000),nu,lo,sc))
    aic=2*3-2*np.sum(stats.t.logpdf(x,nu,lo,sc))
    return var,es,aic
def fit_evt(x,tq=0.90):
    u=np.quantile(x,tq); ex=x[x>u]-u; n=len(x); nu=len(ex)
    c,lo,sc=stats.genpareto.fit(ex,floc=0)
    pe=nu/n; var=u+(sc/c)*((PV/pe)**(-c)-1); es=var/(1-c)+(sc-c*u)/(1-c)
    body=x[x<=u]; kde=stats.gaussian_kde(body)
    fb=kde(body)*tq; ft=stats.genpareto.pdf(ex,c,0,sc)*(1-tq)
    aic=2*2-2*(np.sum(np.log(fb[fb>0]))+np.sum(np.log(ft[ft>0])))
    return var,es,aic
def fit_gh(x):
    def nll(t):
        p,a,b,lo,sc=t
        if sc<=0 or a<=abs(b): return 1e12
        v=stats.genhyperbolic.logpdf(x,p,a,b,loc=lo,scale=sc)
        return 1e12 if not np.all(np.isfinite(v)) else -np.sum(v)
    best=None
    for p0 in(-1,-.5,.5,1):
        for a0 in(.5,1,2):
            r=optimize.minimize(nll,[p0,a0,-.05,x.mean(),max(x.std(),.3)],
                method="Nelder-Mead",options=dict(maxiter=8000,xatol=1e-6,fatol=1e-6))
            if best is None or r.fun<best.fun: best=r
    p,a,b,lo,sc=best.x
    s=stats.genhyperbolic.rvs(p,a,b,loc=lo,scale=sc,size=1_500_000)
    var=np.quantile(s,ALPHA); es=s[s>=var].mean()
    aic=2*5+2*best.fun
    return var,es,aic

FAMS=[("Normal",fit_normal),("Student-t",fit_t),("EVT",fit_evt),("GH",fit_gh)]

# ---------- backtests of a fixed VaR number against the realised losses ----------
def kupiec(n, x_exc, p=PV):
    """Kupiec POF unconditional-coverage LR test."""
    if n==0: return np.nan, np.nan
    pi=x_exc/n
    if x_exc==0:
        lr=-2*(n*np.log(1-p))               # limit of the formula
    else:
        lr=-2*((n-x_exc)*np.log(1-p)+x_exc*np.log(p)
               -((n-x_exc)*np.log(1-pi)+x_exc*np.log(pi)))
    return lr, 1-stats.chi2.cdf(lr,1)

def christoffersen(hits):
    """Independence (Markov) LR + conditional coverage (CC = POF + ind)."""
    hits=np.asarray(hits).astype(int)
    n=len(hits); x=hits.sum()
    # transition counts
    n00=n01=n10=n11=0
    for i in range(1,n):
        a,b=hits[i-1],hits[i]
        if a==0 and b==0: n00+=1
        elif a==0 and b==1: n01+=1
        elif a==1 and b==0: n10+=1
        else: n11+=1
    # independence LR
    pi01 = n01/(n00+n01) if (n00+n01)>0 else 0
    pi11 = n11/(n10+n11) if (n10+n11)>0 else 0
    pi   = (n01+n11)/(n00+n01+n10+n11) if (n00+n01+n10+n11)>0 else 0
    def saf(a): return a if a>0 else 1.0   # 0*log0 -> 0
    ll_ind = ( (n00+n10)*np.log(saf(1-pi)) + (n01+n11)*np.log(saf(pi)) )
    ll_alt = ( n00*np.log(saf(1-pi01)) + n01*np.log(saf(pi01))
             + n10*np.log(saf(1-pi11)) + n11*np.log(saf(pi11)) )
    lr_ind = -2*(ll_ind-ll_alt)
    p_ind  = 1-stats.chi2.cdf(lr_ind,1)
    lr_uc,_ = kupiec(n,x)
    lr_cc = lr_uc+lr_ind
    p_cc  = 1-stats.chi2.cdf(lr_cc,2)
    return lr_ind,p_ind,lr_cc,p_cc

rows=[]
for wl,X in [("D1",D1),("D2",D2)]:
    for fam,fn in FAMS:
        var,es,aic=fn(X)
        hits=(X>var).astype(int); n=len(X); x=int(hits.sum())
        lr_uc,p_uc=kupiec(n,x)
        lr_ind,p_ind,lr_cc,p_cc=christoffersen(hits)
        rows.append(dict(win=wl,fam=fam,n=n,VaR=var,ES=es,AIC=aic,
                         exc=x,rate=x/n,
                         kupiec_LR=lr_uc,kupiec_p=p_uc,
                         ind_p=p_ind,cc_LR=lr_cc,cc_p=p_cc))
res=pd.DataFrame(rows)
pd.set_option("display.width",200,"display.max_columns",20)
print(res[["win","fam","n","VaR","ES","AIC","exc","rate","kupiec_LR","kupiec_p","cc_p"]].to_string(index=False,float_format=lambda v:f"{v:.3f}"))
res.to_csv("backtest_results.csv",index=False)
print("\nsaved backtest_results.csv")
