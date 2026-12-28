"""
small_cap_filter_backtest.py

Question: should the bot take smaller long positions when US small caps are lagging
the Nasdaq?

Rule being tested (fixed before looking at any result):
    small caps lag  = IWM/QQQ ratio is below its own 50-day average at the close
    action          = halve the size of any NEW long opened the next day

It copies the bot's October 2026 settings: residual momentum rank, trend template >= 5/9,
information-discreteness gate, 1x ATR stop, 1.5R target, 5 positions, 1% risk,
10% notional cap, 15-day hold cap, positive 12-month SPY gate.

Differences from the live bot, all deliberate:
  * longs only (the filter only affects longs)
  * enters at the next day's open, not during the same day
  * no pyramiding and no VIX or strategy-volatility scaling
  * factor data is used point in time, so scores keep moving
  * if a day touches both stop and target, the stop is assumed to come first

Run:  python small_cap_filter_backtest.py            (downloads prices with yfinance)
      python small_cap_filter_backtest.py --years 12
      python small_cap_filter_backtest.py --selftest  (no internet needed)

It places no orders and reads no API keys.
"""
import argparse, json
import numpy as np
import pandas as pd

FF_FILE = "F-F_Research_Data_Factors_daily.txt"
BASE = dict(entry_rank=0.10, exit_rank=0.33, risk=0.01, atr_mult=1.0, rr=1.5, max_pos=5,
            max_notional=0.10, hold_max=15, tt_min=5, id_max=0.2, cost_bps=15,
            lookback=252, skip=21, ff_window=756)
ON_SCALAR = 0.5          # size of new longs while small caps lag
MA_DAYS = 50


# ---------------------------------------------------------------- data
def load_factors(path=FF_FILE):
    rows = [l.split() for l in open(path) if l.strip()[:8].isdigit()]
    f = pd.DataFrame(rows, columns=["d", "mktrf", "smb", "hml", "rf"])
    f.index = pd.to_datetime(f.pop("d"))
    return f.astype(float) / 100


def load_yahoo(tickers, years):
    import yfinance as yf
    start = (pd.Timestamp.today() - pd.DateOffset(years=years + 4)).strftime("%Y-%m-%d")
    raw = yf.download(sorted(set(tickers) | {"SPY", "IWM", "QQQ"}), start=start,
                      auto_adjust=True, progress=False, group_by="column")
    out = {k: raw[k].astype(float) for k in ("Open", "High", "Low", "Close")}
    missing = [t for t in tickers if out["Close"].get(t) is None or out["Close"][t].notna().sum() < 300]
    if missing:
        print("No usable history, left out:", ", ".join(missing))
    keep = [c for c in out["Close"].columns if c not in missing]
    return {k: v[keep] for k, v in out.items()}


# ---------------------------------------------------------------- signals (vectorised copies of signals.py)
def atr20(o, h, l, c):
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    return tr.ewm(alpha=1 / 20, adjust=False, min_periods=20).mean()


def trend_template(h, c, mkt_close):
    m50, m150, m200 = (c.rolling(n).mean() for n in (50, 150, 200))
    rs = (c.shift(20) / c.shift(251)).sub(mkt_close.shift(20) / mkt_close.shift(251), axis=0)
    conds = [c > m50, c > m150, c > m200, m50 > m150, m150 > m200, m200 > m200.shift(20),
             c >= c.rolling(252).min() * 1.30, c >= h.rolling(252).max() * 0.75, rs > 0]
    return sum(x.astype(int) for x in conds).where(c.rolling(252).count() >= 252)


def info_discreteness(c, lb=252, skip=21):
    r = c.pct_change(fill_method=None)
    n = lb - skip - 1
    neg, pos = ((r < 0).rolling(n).mean().shift(skip), (r > 0).rolling(n).mean().shift(skip))
    return np.sign(c.shift(skip) / c.shift(lb - 1) - 1) * (neg - pos)


def scores(c, ff, days, p):
    """Residual momentum where 3 years of history exist, otherwise 12-1 momentum over volatility."""
    r = c.pct_change(fill_method=None)
    raw = c.shift(p["skip"] - 1) / c.shift(p["lookback"] - 1) - 1
    va = raw / (r.rolling(60).std() * np.sqrt(252))
    F = ff.reindex(c.index)
    X = np.column_stack([np.ones(len(F)), F.mktrf + F.rf, F.smb, F.hml])
    ok = ~np.isnan(X).any(axis=1)
    R = r.values
    out = va.copy()
    for d in days:
        i = c.index.get_loc(d)
        rows = np.flatnonzero(ok[: i + 1])[-p["ff_window"]:]
        if len(rows) < p["ff_window"] or i - rows[-1] > 130:
            continue
        Y = R[rows]
        full = ~np.isnan(Y).any(axis=0)
        if not full.any():
            continue
        B, *_ = np.linalg.lstsq(X[rows], Y[:, full], rcond=None)
        E = (Y[:, full] - X[rows] @ B)[-p["lookback"]:-p["skip"]]
        out.iloc[i, np.flatnonzero(full)] = E.mean(0) / E.std(0, ddof=1)
    return out


def small_caps_lag(small, big, n=MA_DAYS):
    ratio = small / big
    return (ratio < ratio.rolling(n).mean()).where(ratio.rolling(n).count() >= n, False).astype(bool)


# ---------------------------------------------------------------- engine
def prepare(px, spy, ff, p, start=None):
    o, h, l, c = (px[k] for k in ("Open", "High", "Low", "Close"))
    days = c.index[p["lookback"] + 5:]
    if start is not None:
        days = days[days >= pd.Timestamp(start)]
    score = scores(c, ff, days, p)
    good = (trend_template(h, c, spy) >= p["tt_min"]) & ~(info_discreteness(c) >= p["id_max"]) & score.notna()
    sc = score.where(good)
    rank = sc.rank(axis=1, ascending=False)
    n = sc.notna().sum(axis=1)
    return dict(o=o.values, h=h.values, l=l.values, c=c.values, atr=atr20(o, h, l, c).values,
                rank=rank.values, pct=rank.div(n.replace(0, np.nan), axis=0).values,
                gate=(spy / spy.shift(251) - 1 > 0).values, idx=c.index, names=list(c.columns),
                first=c.index.get_loc(days[0]))


def simulate(D, p, scalar=None, close_only=False):
    """scalar[i] multiplies the size of longs decided at close i and opened on day i+1."""
    T = len(D["idx"]); scalar = np.ones(T) if scalar is None else scalar
    cost = p["cost_bps"] / 1e4
    cash, pos, trades = 1.0, {}, []
    eq = np.full(T, np.nan); gross = np.zeros(T)
    o, h, l, c = D["o"], D["h"], D["l"], D["c"]
    week = D["idx"].to_period("W")
    pending_exit, pending_in = set(), []

    def close(j, price, i, why):
        nonlocal cash
        q = pos.pop(j); px_out = price * (1 - cost)
        cash += q["sh"] * px_out
        trades.append(dict(name=D["names"][j], entry_date=D["idx"][q["i"]], exit_date=D["idx"][i], why=why,
                           r=(px_out - q["entry"]) / q["risk"], scalar=q["scalar"], ret=px_out / q["entry"] - 1))

    for i in range(D["first"], T):
        for j in list(pending_exit):
            if j in pos and np.isfinite(o[i, j]): close(j, o[i, j], i, "signal/time")
        pending_exit = set()
        equity = cash + sum(q["sh"] * (c[i - 1, j] if np.isfinite(c[i - 1, j]) else q["entry"]) for j, q in pos.items())
        for j, a, s in pending_in:
            if j in pos or len(pos) >= p["max_pos"] or not np.isfinite(o[i, j]): continue
            entry = o[i, j] * (1 + cost); risk = p["atr_mult"] * a
            sh = min(equity * p["risk"] / risk, equity * p["max_notional"] / o[i, j]) * s
            if sh <= 0 or sh * entry > cash: continue
            cash -= sh * entry
            pos[j] = dict(sh=sh, entry=entry, risk=risk, stop=o[i, j] - risk, tp=o[i, j] + p["rr"] * risk, i=i, scalar=s)
        pending_in = []
        for j in list(pos):
            q = pos[j]
            if not np.isfinite(c[i, j]): continue
            if close_only:
                if q["i"] == i: continue
                if c[i, j] <= q["stop"] or c[i, j] >= q["tp"]: close(j, c[i, j], i, "stop" if c[i, j] <= q["stop"] else "target")
                continue
            if l[i, j] <= q["stop"]: close(j, min(q["stop"], o[i, j]), i, "stop")
            elif h[i, j] >= q["tp"]: close(j, max(q["tp"], o[i, j]) if q["i"] != i else q["tp"], i, "target")
        # last trading day of the week: queue signal and time exits for the next open
        if i + 1 < T and week[i + 1] != week[i]:
            for j, q in pos.items():
                pct = D["pct"][i, j]
                if not np.isfinite(pct) or pct > 1 - p["exit_rank"] or i - q["i"] > p["hold_max"]: pending_exit.add(j)
        if D["gate"][i] and scalar[i] > 0:
            cand = [j for j in np.argsort(D["rank"][i]) if D["pct"][i, j] <= p["entry_rank"]]
            pending_in = [(j, D["atr"][i, j], scalar[i]) for j in cand if j not in pos and np.isfinite(D["atr"][i, j])]
        val = sum(q["sh"] * (c[i, j] if np.isfinite(c[i, j]) else q["entry"]) for j, q in pos.items())
        eq[i] = cash + val; gross[i] = val / eq[i]
    e = pd.Series(eq, D["idx"]).iloc[D["first"]:]
    return e, pd.DataFrame(trades), pd.Series(gross, D["idx"]).iloc[D["first"]:]


# ---------------------------------------------------------------- statistics
def stats(e, tr, g):
    r = e.pct_change().dropna(); yrs = len(r) / 252
    return dict(cagr=(e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, vol=r.std() * 252 ** .5,
                sharpe=r.mean() / r.std() * 252 ** .5 if r.std() > 0 else 0.0,
                max_dd=(e / e.cummax() - 1).min(), trades=len(tr),
                win=(tr.r > 0).mean() if len(tr) else np.nan, avg_r=tr.r.mean() if len(tr) else np.nan, exposure=g.mean())


def timing_test(D, p, lag, on, n=300, seed=1, **kw):
    """Placebo: slide the same on/off pattern by random amounts, keeping its shape and
    frequency but breaking its link to the market. Good timing should beat most placebos."""
    rng = np.random.default_rng(seed); f = D["first"]; base = lag.values.copy(); T = len(base); out = []
    for k in rng.integers(126, T - f - 126, n):
        s = base.copy(); s[f:] = np.roll(base[f:], k)
        e, tr, g = simulate(D, p, np.where(s, on, 1.0), **kw)
        out.append(stats(e, tr, g)["sharpe"])
    return np.array(out)


def report(D, p, lag, label, n_placebo=300, **kw):
    f = D["first"]; res = {}
    print(f"\n=== {label}: {D['idx'][f].date()} to {D['idx'][-1].date()}, {len(D['names'])} shares, "
          f"small caps lagging {lag.iloc[f:].mean():.0%} of days ===")
    e0, t0, g0 = simulate(D, p, **kw)
    runs = {"No filter": (e0, t0, g0)}
    for nm, on in (("Half size when lagging (main rule)", ON_SCALAR), ("No new longs when lagging", 0.0),
                   ("Half size when LEADING (opposite)", None)):
        sc = np.where(lag, 1.0, ON_SCALAR) if on is None else np.where(lag, on, 1.0)
        runs[nm] = simulate(D, p, sc, **kw)
    print(f"{'':38}{'CAGR':>8}{'Vol':>7}{'Sharpe':>8}{'MaxDD':>8}{'Trades':>8}{'Win':>6}{'Avg R':>8}{'Invested':>10}")
    for nm, x in runs.items():
        s = res[nm] = stats(*x)
        print(f"{nm:38}{s['cagr']:8.2%}{s['vol']:7.1%}{s['sharpe']:8.2f}{s['max_dd']:8.1%}{s['trades']:8d}{s['win']:6.0%}{s['avg_r']:8.3f}{s['exposure']:10.0%}")
    if len(t0):
        d = pd.Series(lag.values, D["idx"]).shift(1)
        a = t0.r[d.reindex(t0.entry_date).values.astype(bool)]; b = t0.r[~d.reindex(t0.entry_date).values.astype(bool)]
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        res["trade_split"] = dict(lag_r=a.mean(), lag_n=len(a), lead_r=b.mean(), lead_n=len(b), t=(a.mean() - b.mean()) / se)
        print(f"Unfiltered trades opened while lagging: {a.mean():+.3f}R ({len(a)}); while leading: {b.mean():+.3f}R ({len(b)}); t = {res['trade_split']['t']:.2f}")
    if n_placebo:
        pl = timing_test(D, p, lag, ON_SCALAR, n_placebo, **kw); s = res["Half size when lagging (main rule)"]["sharpe"]
        res["placebo_beaten"] = float((pl < s).mean())
        print(f"Timing test: main rule beats {res['placebo_beaten']:.0%} of {n_placebo} random-timing versions (want 95%+)")
    res["improves"] = res["Half size when lagging (main rule)"]["sharpe"] > res["No filter"]["sharpe"]
    res["timing_pass"] = res["improves"] and res.get("placebo_beaten", 0) >= .95
    return res, runs


def selftest():
    """Plants a filter that truly works, then one that does nothing, and checks both are identified."""
    rng = np.random.default_rng(7); T, N = 3200, 40; idx = pd.bdate_range("2010-01-01", periods=T)
    state = pd.Series(np.repeat(rng.random(T // 40 + 1) < .45, 40)[:T], idx)
    ff = pd.DataFrame(rng.normal(0, .006, (T, 3)), idx, ["mktrf", "smb", "hml"]); ff["rf"] = 0.0
    for planted in (True, False):
        drift = np.where(state.shift(2, fill_value=False), -.004, .004)[:, None] if planted else .0007
        r = drift + ff.mktrf.values[:, None] + rng.normal(0, .016, (T, N))
        c = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), idx, [f"S{i}" for i in range(N)])
        o = c.shift(1).fillna(100); h = np.maximum(o, c) * 1.006; l = np.minimum(o, c) * .994
        spy = pd.Series(np.linspace(1, 3, T), idx)
        D = prepare(dict(Open=o, High=h, Low=l, Close=c), spy, ff, BASE)
        res, _ = report(D, BASE, state, "SELF-TEST " + ("filter works by design" if planted else "filter is pure noise"), 100)
        assert res["timing_pass"] == planted, "self-test failed"
    print("\nSelf-test passed.")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--years", type=int, default=10); a.add_argument("--placebo", type=int, default=300)
    a.add_argument("--selftest", action="store_true"); a = a.parse_args()
    if a.selftest: return selftest()
    from config import CFG
    p = dict(BASE, risk=CFG.risk_per_trade_pct, atr_mult=CFG.atr_stop_multiplier, rr=CFG.rr_target, max_pos=CFG.max_positions,
             hold_max=CFG.hold_days_max, entry_rank=CFG.entry_rank_pct, exit_rank=CFG.exit_rank_pct)
    px = load_yahoo(CFG.long_universe, a.years); c = px["Close"]; spy = c["SPY"]
    lag = small_caps_lag(c["IWM"], c["QQQ"]); names = [t for t in CFG.long_universe if t in c.columns]
    D = prepare({k: v[names] for k, v in px.items()}, spy, load_factors(), p, pd.Timestamp.today() - pd.DateOffset(years=a.years))
    out = {"full": report(D, p, lag, "Bot universe", a.placebo)[0]}
    mid = D["idx"][D["first"] + (len(D["idx"]) - D["first"]) // 2]
    for nm, lo, hi in (("First half", None, mid), ("Second half", mid, None)):
        q = {k: v.loc[:hi, names] for k, v in px.items()}
        s = lo or pd.Timestamp.today() - pd.DateOffset(years=a.years)
        out[nm] = report(prepare(q, spy.loc[:hi], load_factors(), p, s), p, lag.loc[:hi], nm, 0)[0]
    print("\nDoes the answer depend on the 50-day choice?")
    base = out["full"]["No filter"]["sharpe"]; better = 0
    for n in (20, 50, 100, 200):
        lg = small_caps_lag(c["IWM"], c["QQQ"], n); s = stats(*simulate(D, p, np.where(lg, ON_SCALAR, 1.0)))
        better += s["sharpe"] > base
        print(f"  {n:3d}-day: Sharpe {s['sharpe']:.2f} against {base:.2f} unfiltered, max drawdown {s['max_dd']:.1%}")
    print("\nHow much do trading costs matter? (no filter)")
    for bps in (0, 5, 15):
        s = stats(*simulate(D, dict(p, cost_bps=bps)))
        print(f"  {bps:2d} bps a side: Sharpe {s['sharpe']:.2f}, average trade {s['avg_r']:+.3f}R")
    checks = {"beats 95% of random timings": out["full"]["timing_pass"], "better in both halves": out["First half"]["improves"] and out["Second half"]["improves"],
              "better at 3 or more of 4 lengths": better >= 3}
    print("\nFINAL CHECKS")
    for k, v in checks.items(): print(f"  {'PASS' if v else 'FAIL'}  {k}")
    out["verdict"] = "WORTH PAPER-TRADING" if all(checks.values()) else "DO NOT ADD"
    print("VERDICT:", out["verdict"])
    print("On random data the timing check alone passes about 1 time in 13, so a pass means "
          "'try it on paper', not 'proven'.")
    print("\nCaution: today's share list was applied to the past, so every return above is flattered. "
          "Compare the rows with each other; don't read them as a forecast.")
    json.dump(out, open("small_cap_filter_results.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
