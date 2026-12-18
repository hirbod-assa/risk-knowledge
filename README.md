# Risk Knowledge in the Era of AI

**Statistics, models and agents in one graded Kripke semantics**

Hirbod Assa, School of Mathematics and Statistics, University College Dublin. Working paper, draft of November 2026.

**[Read the paper (PDF)](paper/risk_knowledge.pdf)**

When does an institution *know* a risk? The paper treats a risk claim as certified in three layers: statistics
(could it be noise?), models (would it survive a rival model?) and agents (does it survive review, by people or by
AI?). All three are written in one fuzzy extension of Kripke semantics, where a claim is certified to the degree
that it holds at every alternative the evidence leaves live.

Main results:

- Joint certification is the degree of the weakest layer, and no layer can be read off the others.
- A valid test is knowledge that is factive with a stated error rate.
- A Fitch-type paradox: no design can certify a truth it is too weak to detect. The same holds when "knowing" is
  defined by a sufficiently cautious risk measure, from Value-at-Risk to Tail Value-at-Risk.
- On S&P 500 tail risk, a panel of AI reviewers withdrew two certificates that statistics and modelling had granted.

## Earlier papers

The paper above was built from two earlier working papers, so they overlap with it. Both are dated November 2026.

- **Statistics, Risk, Review: Escalating Layers of Endorsement for Quantitative Claims**
  ([PDF](statistics-risk-review/rsg_paper.pdf)). The three layers developed in full, including a history of the
  evidence and decision views of testing.
- **Knowing with a Risk Measure: Fitch's Paradox and the Paradox of Power for VaR-, TVaR- and Other Risk-Measure
  Knowledge** ([PDF](risk-measure-note/risk_note.pdf)). A short note on replacing power by a general risk measure.

## Contents

| Folder | Content |
|---|---|
| `paper/` | *Risk Knowledge in the Era of AI*: PDF, LaTeX source and bibliography |
| `statistics-risk-review/` | *Statistics, Risk, Review*: PDF, LaTeX source and bibliography |
| `risk-measure-note/` | *Knowing with a Risk Measure*: PDF, LaTeX source, bibliography and figures |
| `fig/` | Figures shared by the first two papers |
| `code/` | Analysis scripts and their stored outputs |
| `panel/sp500/` | AI review panel: pre-commitment, findings, summary and re-runs |
| `data/` | Description of the price file (not included) |

## Reproduce

Python 3 with `pip install -r requirements.txt`. Run the scripts from `code/`.

| Script | Produces | Needs the price file |
|---|---|---|
| `checks.py` | 65 numerical checks of the results | no |
| `risk_fitch.py` | Risk-measure knowledge and backtest tables | no |
| `trigger_table.py` | Parametric-trigger table | no |
| `sp_panel.py` | Panel standing and the three coordinates | no |
| `backtest_orig.py` | Model fits and backtests | yes |
| `analysis.py` | Graded relation, verdicts and figures | yes |

`panel/sp500/conductor/conductor_checks.py` also needs the price file. The reviewers' findings quote paths under
`/home/claude/work/RSG`, the workspace of the original run; their scratch scripts are not included.

To build the PDF: `cd paper && pdflatex risk_knowledge && bibtex risk_knowledge && pdflatex risk_knowledge && pdflatex risk_knowledge`.
The other two build the same way from their own folders (`rsg_paper`, `risk_note`).

## Licence

MIT, for everything in this repository: see [LICENSE](LICENSE). The S&P 500 price series is not included and stays under
its provider's terms.
