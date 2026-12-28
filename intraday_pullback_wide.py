"""
intraday_pullback_wide.py - the same one-minute pullback entry with a wider stop.

Fixed in advance:
  * six versions: stop 0.5, 1 or 1.5 average daily ranges below the entry, with two exits
      target = sell at 9 day EMA + 2.5 daily ranges, or after a close below the EMA it bounced from
      trend  = no target, sell after a close below the 21 day EMA
  * the version with the highest t-statistic on trades opened before 2025 is chosen
  * only that version is then checked, once, on trades opened from 2025 onwards
Costs 5 basis points a side. Longs only, no margin. Places no orders.
"""
import argparse, json
import numpy as np
import pandas as pd
import intraday_pullback_backtest as B

SPLIT = pd.Timestamp("2025-01-01")
GRID = [(k, x) for k in (.5, 1.0, 1.5) for x in ("target", "trend")]


def exit_rule(x): return dict(B.P, k_adr=2.5 if x == "target" else 1e9)


def follow(D, ema, adr, s, d, n, m, i, e, st, x):
    hit = B.day_one(m, i, st)
    if hit: return d, hit[1], "stop"
    return B.after_day_one(D, ema, adr, s, d, n if x == "target" else 21, st, exit_rule(x))


def trades(D, ema, adr, lv, mins, k, x):
    loose = dict(B.P, min_stop=0, max_stop=1); rows = []
    for (d, s), m in mins.items():
        ent = B.find_entries(m, {n: lv[n].at[d, s] for n in lv}, loose); a = adr.at[d, s]
        if not ent or not np.isfinite(a): continue
        i, n, e, _ = ent[0]; st = e * (1 - k * a)           # first signal of the day only
        ex, px, why = follow(D, ema, adr, s, d, n, m, i, e, st, x)
        rows.append(dict(s=s, day=d, t=m.t.values[i], i=i, ema=n, entry=e, stop=st, exit_day=ex, exit=px, why=why, dist=k * a, close=m.c.values[-1]))
    t = pd.DataFrame(rows).sort_values("t"); busy, keep = {}, []
    for r in t.itertuples():                                # one position per share at a time
        if busy.get(r.s, pd.Timestamp(0)) >= r.day: continue
        busy[r.s] = r.exit_day; keep.append(r.Index)
    t = t.loc[keep].reset_index(drop=True); t["r"] = B.r_mult(t, B.MAIN); return t


def tstat(t, col="r"):
    d = (t[col] - t[col].mean()).groupby(t.day).sum(); return t[col].mean() * len(t) / np.sqrt((d ** 2).sum())


def add_benchmarks(t, D):
    """What the average of all the same shares did over each trade's dates."""
    w = (1 + D["c"].pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    w_open = w.shift(1) * (1 + (D["o"] / D["c"].shift(1) - 1).mean(axis=1))
    k = 2 * B.MAIN / 1e4; own = t.exit.values / t.close.values - 1
    peer = np.where(t.why.isin(["trend/time", "gap"]), w_open.loc[t.exit_day].values, w.loc[t.exit_day].values)   # sold at the open or during the day
    t["ret"] = t.exit / t.entry - 1 - k
    t["excess"] = np.where(t.exit_day == t.day, t.ret, own - (peer / w.loc[t.day].values - 1) + (t.close / t.entry - 1) - k)
    return t


def placebo(t, mins, D, ema, adr, x, n=200, seed=1):
    g = np.random.default_rng(seed); tot = np.zeros(n); own = cnt = 0
    for r in t.itertuples():
        m = mins[(r.day, r.s)]; hm = m.t.dt.strftime("%H:%M").values
        w = np.arange(r.i + 1, min(r.i + 121, len(m) - 1)); w = w[hm[w] <= "15:45"]
        if len(w) < 20: continue
        cnt += 1; own += r.r; c = {}
        for a, i in enumerate(g.choice(w, n)):
            if i not in c:
                e = m.o.values[i]; st = e * (1 - r.dist); px = follow(D, ema, adr, r.s, r.day, r.ema, m, i, e, st, x)[1]
                c[i] = (px * (1 - B.MAIN / 1e4) - e * (1 + B.MAIN / 1e4)) / (e - st)
            tot[a] += c[i]
    return tot / max(cnt, 1), own / max(cnt, 1)


def line(name, t, D):
    p, _ = B.portfolio(t, D, B.MAIN)
    print(f"{name:22}{len(t):7d}{t.dist.median():8.1%}{t.r.mean():+9.3f}{tstat(t):7.2f}{(t.r > 0).mean():6.0%}{t.ret.mean():+9.2%}{t.excess.mean():+9.2%}{p['cagr']:8.1%}{p['sharpe']:7.2f}{p['max_dd']:8.1%}")
    return dict(trades=len(t), avg_r=t.r.mean(), t=tstat(t), ret=t.ret.mean(), excess=t.excess.mean(), **p)


def report(D, mins, lv, adr, ema, qqq, split=SPLIT, n=200):
    head = f"{'':22}{'Trades':>7}{'Stop':>8}{'Avg R':>9}{'t':>7}{'Win':>6}{'Return':>9}{'vs peers':>9}{'CAGR':>8}{'Sharpe':>7}{'MaxDD':>8}"
    cut = {k: v[v.index < split] for k, v in D.items()}; out, best = {}, None
    print(f"\nCHOOSING on trades opened and closed before {split.date()}\n" + head)
    for k, x in GRID:
        t = add_benchmarks(trades(D, ema, adr, lv, mins, k, x), D); a = t[(t.day < split) & (t.exit_day < split)]
        out[f"{k} {x}"] = r = line(f"{k} ranges, {x}", a, cut)
        if best is None or r["t"] > best[0]: best = (r["t"], k, x, t)
    _, k, x, t = best; h = t[t.day >= split].reset_index(drop=True); new = {q: v[v.index >= split] for q, v in D.items()}
    print(f"\nCHOSEN: stop {k} daily ranges, {x} exit\n\nFINAL CHECK on trades from {split.date()}, used once\n" + head)
    f = line(f"{k} ranges, {x}", h, new)
    for nm, c in (("same 66 shares, equal", (1 + new["c"].pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()), ("QQQ", qqq[qqq.index >= split])):
        r = c.pct_change().dropna(); f[nm] = r.mean() / r.std() * 252 ** .5
        print(f"{nm + ' held':22}{'':55}{(c.iloc[-1] / c.iloc[0]) ** (252 / len(c)) - 1:8.1%}{f[nm]:7.2f}{(c / c.cummax() - 1).min():8.1%}")
    print("By cost: " + ", ".join(f"{b}bps {B.r_mult(h, b).mean():+.3f}R" for b in B.COSTS))
    top = h.r.sort_values(ascending=False); print(f"Without the best 1% of trades {top.iloc[max(1, len(h) // 100):].mean():+.3f}R. Worst trade {h.r.min():.1f}R. Exits: " + ", ".join(f"{a} {b:.0%}" for a, b in h.why.value_counts(normalize=True).items()))
    pl, own = placebo(h, mins, D, ema, adr, x, n); beat = float((pl < own).mean())
    print(f"Random minute in the next two hours {pl.mean():+.3f}R against {own:+.3f}R; the one-minute timing beats {beat:.0%} of random versions")
    tx = tstat(h, "excess"); ck = {"made money before 2025, t above 2": best[0] > 2, "made money from 2025, t above 1.65": f["t"] > 1.65,
          "beat the same shares over the same days from 2025, t above 1.65": tx > 1.65, "one-minute timing beats 95% of random minutes": beat >= .95}
    print(f"Excess over the same shares: t = {tx:.2f}\n\nFINAL CHECKS")
    for c, v in ck.items(): print(f"  {'PASS' if v else 'FAIL'}  {c}")
    v = list(ck.values()); out.update(final=f, excess_t=tx, placebo=beat, chosen=f"{k} {x}")
    out["verdict"] = "WORTH PAPER-TRADING" if all(v) else "WORTH PAPER-TRADING, BUT ONE-MINUTE TIMING IS NOT NEEDED" if all(v[:3]) else "DO NOT TRADE IT"
    print("VERDICT:", out["verdict"]); return out


def selftest():
    for planted in (True, False):
        D, fr = B.fake(planted, T=560, N=16); q = pd.Series(np.linspace(1, 2, len(D["c"])), D["c"].index)
        ok, lv, adr, ema = B.setups(D, q); mins = {(d, s): fr(d, s) for d, s in B.candidates(D, ok, lv)}
        print(f"\n===== SELF-TEST: {'edge planted' if planted else 'pure noise'} ====="); r = report(D, mins, lv, adr, ema, q, pd.Timestamp("2024-07-01"), 40)
        assert (r["verdict"] != "DO NOT TRADE IT") == planted, "self-test failed"
    print("\nSelf-test passed.")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--years", type=int, default=5); a.add_argument("--selftest", action="store_true"); a = a.parse_args()
    if a.selftest: selftest()
    else:
        D, mins, ok, lv, adr, ema, qqq = B.load(a.years); r = report(D, mins, lv, adr, ema, qqq)
        print("\nCaution: the share list was chosen in 2026, so plain returns are flattered. The 'vs peers' column removes most of that.")
        json.dump(r, open("intraday_pullback_wide_results.json", "w"), indent=2, default=float)
