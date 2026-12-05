"""Backtest report (hard rule #4): Timestral vs seasonal naive on Medicaid quarterly Rx series.

Rolling origin, `windows` × `horizon` quarters held out at the end of each series; the model only
ever sees history before each cut. Scores: MASE vs seasonal naive (season=4), q10–q90 coverage.

    uv run --with matplotlib python scripts/backtest_report.py [--n 200] [--seed 42]

Writes docs/results/{backtest_series.csv, summary.csv, mase_scatter.png, hero_*.png, miss_*.png}.
Batches all series into one Timestral call per window (every rx: series shares the same 34 quarters).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from langfuse import get_client, observe

from ahead_of_time.backtest import backtest, mase, seasonal_naive
from ahead_of_time.db import client, load_series
from ahead_of_time.forecast import model

OUT = Path(__file__).resolve().parents[1] / "docs" / "results"
HORIZON, SEASON, WINDOWS = 2, 4, 4
FLU = ("OSELTAMIVI", "TAMIFLU", "XOFLUZA", "RELENZA")
INSULIN = ("LANTUS", "HUMALOG", "NOVOLOG", "BASAGLAR", "INSULIN", "TRESIBA", "TOUJEO", "LEVEMIR", "ADMELOG")
BATCH = 128


def load_matrix() -> pd.DataFrame:
    """All rx: series as a wide frame (index ts, columns series_id)."""
    # pivot server-side: query_df on 700k string rows is very slow through pyarrow on py3.15
    r = (
        client()
        .query(
            "SELECT series_id, arraySort(x -> x.1, groupArray((ts, value))) FROM series"
            " WHERE startsWith(series_id, 'rx:') GROUP BY series_id"
        )
        .result_rows
    )
    idx = pd.DatetimeIndex([t for t, _ in r[0][1]])
    return pd.DataFrame({sid: [v for _, v in pts] for sid, pts in r if len(pts) == len(idx)}, index=idx)


def subset(cols: pd.Index, names: tuple[str, ...]) -> list[str]:
    return [c for c in cols.tolist() if any(c.split(":", 2)[2].startswith(n) for n in names)]


def pick(wide: pd.DataFrame, n: int, seed: int) -> tuple[list[str], dict[str, list[str]]]:
    """Main sample: n random series drawn from the 5n highest recent-volume ones (fixed seed).
    Plus the top-40 flu and top-40 insulin series by volume, always included."""
    ok = wide.columns[wide.notna().all() & (wide.diff(SEASON).abs().sum() > 0)]
    vol = wide[ok].tail(4).sum().sort_values(ascending=False)
    rng = np.random.default_rng(seed)
    main = sorted(rng.choice(vol.index[: 5 * n], size=min(n, len(vol)), replace=False))
    subs = {
        "flu": subset(vol.index, FLU)[:40],  # vol is sorted, so these are the top-40 by volume
        "insulin": subset(vol.index, INSULIN)[:40],
    }
    subs["main"] = list(main)
    return sorted(set(main) | set(subs["flu"]) | set(subs["insulin"])), subs


@observe(name="backtest.batch_window")
def forecast_batch(train: np.ndarray) -> np.ndarray:
    """train (B, T) → quantiles (B, H, 3) for q10/q50/q90."""
    outs = []
    for i in range(0, len(train), BATCH):
        fc = model().forecast(train[i : i + BATCH, None, :].astype(np.float32), prediction_length=HORIZON)
        outs.append(np.stack([np.asarray(fc.quantile(q))[:, 0, :] for q in (0.1, 0.5, 0.9)], axis=-1))
    return np.concatenate(outs)


@observe(name="backtest.report")
def run(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    wide = load_matrix()
    ids, subs = pick(wide, n, seed)
    v = wide[ids].to_numpy(dtype=float).T  # (B, T)
    T = v.shape[1]
    rows = []
    for k in range(WINDOWS, 0, -1):
        end = T - k * HORIZON
        train, test = v[:, :end], v[:, end : end + HORIZON]
        q = forecast_batch(train)
        for b, sid in enumerate(ids):
            rows.append(
                {
                    "series_id": sid,
                    "origin": wide.index[end],
                    "timestral": mase(test[b], q[b, :, 1], train[b], SEASON),
                    "naive": mase(test[b], seasonal_naive(train[b], HORIZON, SEASON), train[b], SEASON),
                    "coverage_80": float(np.mean((test[b] >= q[b, :, 0]) & (test[b] <= q[b, :, 2]))),
                }
            )
    per_window = pd.DataFrame(rows)
    per = per_window.groupby("series_id")[["timestral", "naive", "coverage_80"]].mean()
    per["recent_rx"] = wide[ids].tail(4).sum()
    per["ratio"] = per.timestral / per.naive
    last = per_window[per_window.origin == per_window.origin.max()].set_index("series_id")
    per["last_ratio"] = last.timestral / last.naive  # the window the hero plots show
    per["last_coverage"] = last.coverage_80
    per["wins"] = per.timestral < per.naive
    for name, members in subs.items():
        per[f"in_{name}"] = per.index.isin(members)
    lf = get_client()  # eval scores on the report trace
    n_note = f"{len(per)} series"
    lf.score_current_trace(name="backtest_mase_median", value=float(per.timestral.median()), comment=n_note)
    lf.score_current_trace(name="backtest_mase_naive_median", value=float(per.naive.median()))
    lf.score_current_trace(name="backtest_win_rate", value=float(per.wins.mean()), comment="Timestral MASE < naive")
    lf.score_current_trace(name="backtest_coverage_80", value=float(per.coverage_80.mean()), comment="target 0.80")
    return per, per_window, subs


def summarise(per: pd.DataFrame, subs: dict[str, list[str]]) -> pd.DataFrame:
    out = {}
    for name in ("main", "flu", "insulin"):
        s = per[per[f"in_{name}"]]
        out[name] = {
            "n_series": len(s),
            "MASE Timestral (median)": s.timestral.median(),
            "MASE naive (median)": s.naive.median(),
            "MASE Timestral (mean)": s.timestral.mean(),
            "MASE naive (mean)": s.naive.mean(),
            "Timestral wins (%)": 100 * s.wins.mean(),
            "80% coverage (mean)": s.coverage_80.mean(),
        }
    return pd.DataFrame(out)


def heroes(per: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Heroes: Timestral clearly wins on average AND on the plotted last window, band covers it.
    One insulin, one Texas (insulin if any qualifies), one other high-volume drug.
    Misses: biggest-volume flu series where naive wins, then biggest-volume other one."""
    good = per[(per.ratio < 0.7) & (per.last_ratio < 0.7) & (per.coverage_80 >= 0.75) & (per.last_coverage == 1)]
    top = lambda d: d.sort_values("recent_rx", ascending=False).index.tolist()  # noqa: E731
    ins = top(good[good.in_insulin])
    tx = good[good.index.str.startswith("rx:TX:")]
    tx = top(tx[tx.in_insulin]) or top(tx)
    rest = top(good[~good.in_insulin & ~good.in_flu & ~good.index.str.startswith("rx:TX:")])
    picks = [c[0] for c in (ins, tx, rest) if c]
    lose = per[per.ratio > 1.3]
    misses = [*top(lose[lose.in_flu])[:1], top(lose[~lose.in_flu & (lose.recent_rx >= per.recent_rx.median())])[0]]
    return picks, misses


def plot(sid: str, path: Path, title: str) -> dict:
    """Re-run the app's backtest() on one series and plot history + last window band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = load_series(sid).set_index("ts")["value"]
    bt = backtest(y, horizon=HORIZON, season=SEASON, windows=WINDOWS)
    lw = bt["last_window"]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    ax.plot(y.index, y.values, color="#444", lw=1.4, label="actual")
    for origin in bt["per_window"].index:
        ax.axvline(origin, color="#bbb", lw=0.6, ls=":")
    ax.fill_between(lw.index, lw.q10, lw.q90, color="#ff7000", alpha=0.25, label="Timestral q10–q90")
    ax.plot(lw.index, lw.q50, color="#ff7000", lw=1.8, marker="o", label="Timestral median")
    sn = seasonal_naive(y.to_numpy()[:-HORIZON], HORIZON, SEASON)
    ax.plot(lw.index, sn, color="#1f77b4", lw=1.2, ls="--", marker="x", label="seasonal naive")
    m = bt["mean"]
    score = f"MASE Timestral {m['Timestral']:.2f} vs naive {m['Seasonal naive']:.2f} · cov80 {m['coverage_80']:.0%}"
    ax.set_title(f"{title}\n{sid} · {score}", fontsize=9)
    ax.set_ylabel("prescriptions / quarter")
    ax.legend(fontsize=7, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {k: float(m[k]) for k in ("Timestral", "Seasonal naive", "coverage_80")}


def scatter(per: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=130)
    for name, color in (("main", "#999"), ("insulin", "#1f77b4"), ("flu", "#ff7000")):
        s = per[per[f"in_{name}"]]
        ax.scatter(s.naive, s.timestral, s=10, alpha=0.6, color=color, label=f"{name} (n={len(s)})")
    lim = float(np.nanquantile(per[["naive", "timestral"]].to_numpy(), 0.98))
    ax.plot([0, lim], [0, lim], color="k", lw=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("MASE seasonal naive")
    ax.set_ylabel("MASE Timestral")
    ax.set_title("Below the diagonal = Timestral wins", fontsize=9)
    ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per, per_window, subs = run(args.n, args.seed)
    per.to_csv(out / "backtest_series.csv")
    per_window.to_csv(out / "backtest_windows.csv", index=False)
    summary = summarise(per, subs)
    summary.to_csv(out / "summary.csv")
    print(summary.round(3).to_string())
    picks, misses = heroes(per)
    print("heroes:", picks, "misses:", misses)
    print(per.loc[[*picks, *misses], ["timestral", "naive", "coverage_80", "recent_rx"]].round(3).to_string())
    try:
        scatter(per, out / "mase_scatter.png")
        for i, sid in enumerate(picks, 1):
            print(sid, plot(sid, out / f"hero_{i}.png", "Hero: Timestral beats seasonal naive"))
        for i, sid in enumerate(misses, 1):
            print(sid, plot(sid, out / f"miss_{i}.png", "Honest miss: seasonal naive wins"))
    except ImportError:
        print("matplotlib not installed → skipping PNGs (use `uv run --with matplotlib ...`)")
    print(f"runtime {time.time() - t0:.1f}s")
    get_client().flush()


if __name__ == "__main__":
    main()
