# Data

The daily S&P 500 price series is not included, because it belongs to its provider. To rerun the
analysis, save your own copy here as `sp500_daily.csv`.

- Columns: `id, Date, Open, High, Low, Close, Adj Close, Volume`. The scripts use `Date` and `Adj Close`.
- Coverage: daily, 3 January 1950 to 21 December 2018 (17,356 rows).
- SHA-256 of the file used in the paper: `17a9a3e178ce24cd578a8f97aa3b5298f44ae6f156bb6ea8a120eecbdf8cc168`

The fitted quantities derived from it are in `code/backtest_results.csv` and `code/graded_results.csv`.
