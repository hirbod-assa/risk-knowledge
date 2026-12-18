# S&P 500 example: panel summary (18 Nov 2026)

Subject: the worked example "Layers 1 and 2 on real data" as it stood. Pre-commitment: PRECOMMIT.md (written before any reviewer ran).
Reviewers: five AI reviewers (R1 data, R2 inference, R3 backtest, R4 replication, R5 claims), independent, read-only.
They are instances of the language model that assisted the author: independent in context, not in training.
Dispositions below are the conductor's and are for the author to confirm.

## Counts
61 findings: 5 blockers (1.0), 21 major (0.6), 25 minor (0.3), 10 notes. By reviewer: R1 17, R2 17, R3 13, R4 6, R5 8.
Replication (R4): 431 of 436 stored quantities reproduced (76/80 inventory; 355/356 graded layer).
Claims (R5): 84 checkable claims, 75 correct as written.

## The three findings that carry a verdict (each re-run by the conductor: conductor/conductor_checks.py)
1. Student-t 5y breach is a knife-edge: ES 4.06 vs line 4.0; 3.98 if the window ends 14 Dec instead of 21 Dec 2018;
   3.97-3.99 with any one of the six largest losses removed; bootstrap sd 0.41, 47% of resamples below the line.
   Consequence: rho(Student-t 20y) = 1 falls to 0.092 if Student-t 5y does not breach. (R1, R2)
2. EVT 5y has 10 exceedances at the 90% threshold, 11 at 85%: tau 0.447 -> 0.645, rho(EVT 20y) 0.553 -> 0.355.
   Out of sample rho(EVT 20y) is 0.09 to 0.55; with a simulation-calibrated p-value 0.77. (R1, R2, R3)
3. The spliced EVT function behind its AIC integrates to 0.9885 (D1) and 0.9921 (D2), not 1. Renormalised, the Akaike
   weights are EVT 1.00 on both windows (reported 0.44/0.56 on D1, GH 1.00 on D2). Threshold-rule decisions unchanged. (R2, R4)

Also: the in-window Kupiec test is most conservative for EVT, not GH (R3), contrary to the section's caution;
its rejection rates are at or below nominal for all eight models (C12 holds). GH VaR/ES are seeded Monte Carlo
(exact ES 3.06 and 4.71 vs 3.05 and 4.72). "4.78%" in C11 is a grid artefact (4.79). One cell assignment in the
text conflicts with the plane figure (R5-1).

## Standing (sigma = 1 - max accepted delta)
Models: w1 1.0, w2 0.0, w3 0.4, w4 0.7, w5 1.0, w6 0.7, w7 0.7, w8 0.7.
Statements: C1 0.4, C2 1.0, C3 0.0, C4 0.0, C5 0.4, C6 0.4, C7 0.4, C8 0.4, C9 0.0, C10 1.0, C11 0.0, C12 0.7, C13 1.0, C14 0.7.

## Three coordinates of the breach conclusions (kappa = 0.5); code/sp_panel.py
world            s_K    s_CC   rho    eta   min(rho, eta)
Student-t 20y    0.467  0.974  1.000  0.00  0.000
EVT 20y          0.368  0.969  0.553  0.00  0.000
GH 20y           0.906  0.997  0.305  0.40  0.305
Student-t 5y     0.092  0.701  0.305  0.00  0.000
Before the panel two breach conclusions are certified at kappa = 0.5; with the panel none is certified as stated.

## A limit of the standing rule
Mechanical coupling gamma = a * tau * sigma would raise rho(EVT 20y) to 0.821 and rho(GH 20y) = rho(Student-t 5y) to 0.514,
by lowering the blockers' standing. Not adopted: the findings show the blockers' tenability is unstable, not that they
are discredited. Rule learnt: only findings that discredit a challenger enter gamma; findings of instability go to eta.

## Open for the author
- Confirm or change the dispositions (in particular whether the window end and the EVT threshold count as "equally defensible").
- Section 10 of the paper is left as reviewed; the corrections above are not applied to it.
