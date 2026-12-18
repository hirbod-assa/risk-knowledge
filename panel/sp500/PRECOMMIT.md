# S&P 500 example: panel layer, pre-commitment (written before any reviewer ran)

Date: 18 Nov 2026. Subject of review: the worked example of Section "Layers 1 and 2 on real data"
(code/backtest_orig.py, code/analysis.py, data/sp500_daily.csv, code/outputs.txt,
code/backtest_results.csv, code/graded_results.csv, and the section text in section_worked.tex).

## Reviewers (worlds of layer 3) and lenses
R1 data | R2 inference (fits, ES, AIC) | R3 backtest (Kupiec, Christoffersen, validity) |
R4 replication (independent re-implementation) | R5 claims (statements against stored outputs).
Read-only on the subject; each works in its own scratch directory; no reviewer sees another's findings.

## Targets
Models: w1 Normal 5y, w2 Student-t 5y, w3 EVT 5y, w4 GH 5y, w5 Normal 20y, w6 Student-t 20y,
w7 EVT 20y, w8 GH 20y. A finding against a model is a finding against its fitted ES_0.99, its fit, or
its backtest as used in the inventory.
Statements:
C1  Four of eight worlds breach c = 4.0%: w2 (4.06), w6 (5.69), w7 (4.79), w8 (4.72).
C2  Both Normal fits are rejected by both backtests (p < 0.001).
C3  w6 is certified: rho = 1, no admissible credible challenger denies the breach.
C4  rho(w7) = 0.553, blocked only by w3 with tenability 0.447.
C5  rho(w2) = rho(w8) = 0.305, blocked by w4 with tenability 0.695.
C6  w4 is the audit target (pivotality 1.39), w3 second (0.45), no other world overturns a breach.
C7  With Christoffersen tenability: rho(w7) = 0.863, rho(w2) = rho(w8) = 0.682, w6 stays 1.
C8  The coordinates come apart: w8 has s_K = 0.906, rho = 0.305; w6 has s_K = 0.467, rho = 1; w1 has s = 1, rho = 0.
C9  Akaike weights: D1 EVT 0.44, GH 0.56 (AIC gap 0.49); D2 GH 1.00; the threshold rule is an endorsement for t > 0.439 on D1.
C10 Majority and three-of-four quotas accept on D2 and reject on D1; unanimity rejects on both.
C11 Certified capital lines: at kappa = 1, up to 4.06% for w6 and 3.18% for w7; at kappa = 0.5 EVT 20y certifies up to 4.78%.
C12 The Kupiec p-value used as tenability is a valid p-value at the levels used (in-window, chi-square reference).
C13 The long-window Normal VaR is pierced 93 times against about 50 expected, clustered in 2008.
C14 The EVT AIC's limited comparability affects the Akaike weights and nothing else.

## Scale of strengths delta (fixed in advance)
1.0 blocker: the target cannot be relied on as it stands (wrong, irreproducible, or its verdict flips under an equally defensible execution choice).
0.6 major: a material defect that moves a reported number beyond rounding, or weakens the guarantee the target rests on, without overturning it.
0.3 minor: a defect of precision or presentation with no effect on any verdict.
0.0 note.
Standing sigma(x) = 1 - max accepted delta against x. A finding is accepted if the reviewer gives evidence the
conductor can re-run, or a second reviewer finds the same independently. Dispositions are the author's to confirm.

## Stringencies
kappa = 0.5 for rho and for pi (as in the section). alpha = 0.05.
