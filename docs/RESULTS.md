# Results: backtest on data Timestral never saw (hard rule #4)

Medicaid State Drug Utilization Data, prescriptions per quarter for each state × drug (`rx:<STATE>:<DRUG>`),
34 quarters (Q1 2018 → Q2 2026). The latest quarters were published in Nov–Dec 2026, after the Timestral
checkpoint was trained, so the final holdout window is data the model **cannot** have seen.

Reproduce in about 10 s: `uv run --with matplotlib python scripts/backtest_report.py` (add `--n 25000` for all
series; that run takes about 3 min). Each run is traced in Langfuse as `backtest.report`.

## Headline

| Sample | Series | MASE Timestral (median) | MASE seasonal naive (median) | Timestral wins | 80% band coverage |
|---|---:|---:|---:|---:|---:|
| **All rx series** | 20,704 | **0.55** | 0.86 | **86%** | 0.83 |
| High-volume sample (seed 42) | 200 | 0.56 | 0.81 | 84% | 0.85 |
| Insulin (top 40 by volume) | 40 | **0.44** | 0.61 | **85%** | 0.82 |
| Flu antivirals (oseltamivir) | 14 | 0.76 | **0.64** | 43% | 0.90 |

Lower MASE is better; 1.0 equals the in-sample error of "same quarter last year". Mean MASE gives the same
ranking (all series: 0.66 vs 1.00; insulin: 0.54 vs 1.09). Taken over all series, Timestral's error is
**about 35% lower than the naive baseline's**, and its q10–q90 band holds about 80% of the actuals, as an
80% band should. Flu is the exception (see below).

Files are in `docs/results/`: `summary.csv` (200-series sample), `summary_all_20704.csv`,
`backtest_series.csv` / `backtest_windows.csv` (per series and per window), `mase_scatter.png`,
`hero_{1,2,3}.png`, `miss_{1,2}.png`.

## Method

- **Rolling origin:** we cut each series at 4 origins (Q3 2024, Q1 2025, Q3 2025, Q1 2026). From each cut,
  Timestral forecasts the next **2 quarters** using only the history before the cut (no covariates). The
  4 × 2 = 8 quarters it forecasts are never in its context.
- **Score:** MASE scaled by the in-sample seasonal-naive error (season = 4 quarters). Baseline: **seasonal
  naive** (forecast = same quarter last year). "Timestral wins" means its MASE, averaged over the 4 windows,
  is below the baseline's.
- **Coverage:** the share of held-out actuals that fall inside Timestral's q10–q90 band. The target is 0.80.
- **Sample:** the default run draws 200 series at random (seed 42) from the 1,000 with the most
  prescriptions over the last 4 quarters. It also always includes the 40 highest-volume insulin series and
  all 14 oseltamivir series. The script batches every series into one Timestral call per window.
  `src/ahead_of_time/backtest.py::backtest()` (the function the app uses) re-runs each plotted series and
  gives identical scores.

## Heroes (Timestral clearly wins, band covers the actuals)

| series_id | Drug | MASE Timestral / naive | Coverage | Rx last 4Q | Chart |
|---|---|---:|---:|---:|---|
| `rx:MI:LANTUS SOL` | Insulin glargine, Michigan | 0.14 / 0.21 | 0.75 | 122k | `results/hero_1.png` |
| `rx:TX:POLYETHYLE` | Polyethylene glycol, Texas | 0.25 / 0.76 | 1.00 | 169k | `results/hero_2.png` |
| `rx:NY:ALBUTEROL` | Albuterol, New York | 0.26 / 0.75 | 1.00 | 1.5M | `results/hero_3.png` |

Other strong cases: `rx:TX:AMOXICILLI` (0.29 / 0.50, 914k Rx) and `rx:NY:LANTUS SOL` (0.36 / 1.51, a
volume that tripled after 2023). No Texas insulin series cleared the hero bar on the last window:
`rx:TX:LANTUS SOL` wins on average (0.59 / 0.90) but misses the Q1 2026 drop.

## The honest miss: flu (`rx:CA:OSELTAMIVI`, `results/miss_1.png`)

Oseltamivir (Tamiflu) in California: MASE 1.44 against naive 0.89. In the last window Timestral forecast
about 20k prescriptions for Q1 2026, and the flu peak came in at about 130k. Seasonal naive predicted
182k, closer but also wrong. Why:

- With only 8 years of quarterly history, a single annual spike looks like noise. The 2020–2022 COVID
  seasons had no flu peak at all, so the model sees a broken seasonal pattern.
- Seasonal naive is the right tool when "same as last winter" is the best guess. Across all 14 flu
  series Timestral wins only 43%, although its band still covers 90% of actuals (wide but honest).
- **Implication for the product:** for flu antivirals we budget from the q90 (or the max of
  Timestral and seasonal naive). We don't trust the median, and the agent should say so.

A second, milder miss, `rx:CA:METOPROLOL` (0.87 / 0.59, `results/miss_2.png`): a slow, steady decline
after a 2022 step down. Naive's "last year's level" lands closer on these choppy quarters.

## Caveats

- MASE is computed per series and then aggregated. Medians are robust; means are pulled by a few volatile
  low-volume series.
- 8 held-out quarters per series is short. The 4 windows overlap in time across series, so they are not
  independent trials (a bad quarter such as a national flu season affects many series at once).
- The flu subset is small (n = 14; oseltamivir is the only flu antiviral with a series in the data).
- Drug names are truncated to 10 characters by SDUD (`LANTUS SOL`, `POLYETHYLE`), so one series may pool
  several package sizes.
- Results vary slightly between runs (for example, the 200-sample median ranged 0.556–0.562 across runs),
  so we quote two decimals.
- No covariates (price, flu surveillance) were used. Adding a known-ahead flu signal is the obvious next
  step for the miss.
