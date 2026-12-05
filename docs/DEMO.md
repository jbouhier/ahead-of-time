# Demo

Saturday 5 Dec 2026 · Albert School, 18 Rue de Paradis, 75010 Paris · https://luma.com/clickh-mistral-hack-paris

## Topic & pitch

**Pharmacast keeps Medicaid drug budgets ahead of flu season and price spikes.**

- **Data:** real US government data, updated to Nov–Dec 2026, so Timestral never saw it.
  Quarterly prescriptions and spend per state × drug (SDUD, 2016–2026) and weekly drug prices (NADAC).
- **Forecast:** Timestral → next 1–2 quarters of prescriptions per state × drug, with q10/q50/q90.
- **Prescribe:** agents turn volume × latest price into a budget per state and flag drugs whose
  price just jumped (buy-ahead). Risky calls stop for a human.
- **Pitch line:** *"Texas, Lantus, next two quarters: budget $2.7M, plus a $489K reserve up to the q90. California Tamiflu: Timestral lost to last year's pattern there, so the agent budgets at the q90, $3.0M, and says why. Approve."*
- **Honest about misses:** prices are step-like, so we don't forecast them; we show where the
  model loses to the naive baseline.

## Hard rules (from the event page)

1. Build on **Timestral**, **Mistral Large 4**, **ClickHouse** and **Langfuse**.
2. Timestral forecasts; the **agents decide** what to do with it.
3. **Every agent run is traced in Langfuse.**
4. **Show one backtest on data the model never saw.**
5. **Nothing touches the real world without a human saying yes.**

## Architecture

```
data source ──► ClickHouse ──► Timestral forecast (quantiles)
                                      │
                                      ▼
                          Mistral Large 4 agent (tools)
                                      │ proposes actions (risk: low / medium / high)
                                      ▼
                          Critic (Mistral Small + rule checks)
                                      │ flags go back once
                                      ▼
                          Reviser (Large 4) ──► critic again
                                      │
                                      ▼
                          Human approve / reject (UI) ──► ClickHouse `decisions`
                                      │ approved only
                                      ▼
                             Executor (mocked)
        ── every step traced in Langfuse ──
backtest: rolling held-out windows → MASE vs seasonal naive, 80% band coverage
```

## Day-of timeline

| Time | Goal |
|---|---|
| 09:00 | Doors open — ask organisers: own dataset OK? prepared scaffold OK? |
| 09:45 | Team matching — 30s pitch |
| 10:30 | Kickoff — starter kit, datasets, credits |
| 12:00 | Data in ClickHouse, first Timestral forecast |
| 15:00 | Full loop end-to-end (forecast → agent → approval → trace) |
| 16:30 | **Feature freeze** — backtest numbers, slides, rehearsal |
| 17:30 | Finalist demos · 18:30 awards |

## Demo script (3 min)

1. Problem + cost of getting it wrong (20s)
2. Live forecast with uncertainty band (40s)
3. Agent recommendation, reasoning on quantiles (40s)
4. Human approves in the UI (20s)
5. Langfuse trace of that run, then the Observability tab: cost per run, scores, fallbacks (20s).
   One line on evals: prompt v2 raised `cites_range` from 0.33 to 0.61, and effort `low` costs
   about $0.013 a run instead of $0.06 (docs/OBSERVABILITY.md).
6. Backtest: our error vs naive baseline on unseen data (40s)

## Fallbacks

- Screen recording of the full loop, made before 16:30.
- Venue wifi down → `docker compose up -d` + local ClickHouse; Timestral runs offline once weights are cached.

## Results

Backtest on unseen quarters (rule #4), details in [RESULTS.md](RESULTS.md) and charts in `docs/results/`.
Rolling origin, 4 windows × 2 quarters, MASE vs seasonal naive, all 20,704 state × drug series:

- **Timestral median MASE 0.55 vs 0.86 for seasonal naive, about 35% lower error; it wins on 86% of series.**
- **The 80% band covers 83% of actuals**, so the band is honest.
- **Insulin: 0.44 vs 0.61, wins on 85%.** Honest miss: **flu** (oseltamivir), where naive wins (0.64 vs
  0.76), so the agent budgets flu from q90, not the median. Show `results/miss_1.png`.
- Hero charts: `rx:MI:LANTUS SOL`, `rx:TX:POLYETHYLE`, `rx:NY:ALBUTEROL` (`results/hero_{1,2,3}.png`).
