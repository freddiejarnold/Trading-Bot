"""
momentum_universe_test.py - does the main bot's strategy work, and does a wider list of shares help?

The bot's rules, as run_scan.py trades them after the fixes of 29 Dec 2026
  signal  residual momentum score, at least 5 of 9 trend conditions, steady-gains filter, S&P 500 up over 12 months
  buy     top 10% of the shares that pass (at most five candidates), at the open, up to 5 positions
  size    1% risk, at most 10% of the account each, halved when the VIX is in the top fifth of its year
  sell    stop 1 ATR below, target 1.5 ATR above, or at the open once outside the top third, failing the
          filters, or held for more than 15 trading days. A share sold by a rule is not rebought that day.
Left out: shorts (a hand-picked list), add-ons to winners, the account pause limits.
If a day touches both stop and target, the stop is assumed to come first.

Fixed before seeing any result
  lists   your 66, and the 150, 300 and 500 most traded US shares re-picked each month with no hindsight
  costs   5 basis points a side, 15 also shown
  PASS    all five, on the top 300: average trade positive with t above 2; positive in both halves;
          beats the list over the same days, t above 1.65; beats 95% of random picks among shares that
          pass the same filters; still positive at 15 basis points
The two variants at the end are for information only and cannot change the verdict.
Read only. Places no orders.
"""
import argparse, json, time
import numpy as np
import pandas as pd
import intraday_pullback_backtest as B, intraday_pullback_wide as W, universe_test as U

SIZES = (150, 300, 500); FF = "F-F_Research_Data_Factors_daily.txt"


# ------------------------------------------------------------------ signals, for every share and day at once
def signals_all(D, spy, F):
    c, h, l = D["c"], D["h"], D["l"]; n = c.notna().cumsum(); r = c.pct_change(fill_method=None); r.iloc[0] = np.nan
    # residual momentum: regression on the last 756 days, then mean / sd of the residuals 12 months to 1 month ago
    X = np.column_stack([np.ones(len(F)), F.values]); X = np.nan_to_num(X); R = np.nan_to_num(r.values); T, N = R.shape
    cs = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)])
    XX, XY, YY, Y1, OK = cs(X[:, :, None] * X[:, None, :]), cs(X[:, :, None] * R[:, None, :]), cs(R * R), cs(R), cs(np.isfinite(r.values).astype(float)); res = np.full((T, N), np.nan)
    for t in range(1008, T):
        a, b = t + 1 - 756, t + 1; f0, f1 = t + 1 - 252, t + 1 - 21; beta = np.linalg.solve(XX[b] - XX[a], XY[b] - XY[a]); m = f1 - f0
        xx, xy = XX[f1] - XX[f0], XY[f1] - XY[f0]; mean = (Y1[f1] - Y1[f0] - xx[0] @ beta) / m
        ss = (YY[f1] - YY[f0]) - 2 * (beta * xy).sum(0) + np.einsum("in,ij,jn->n", beta, xx, beta); sd = np.sqrt(np.maximum((ss - m * mean ** 2) / (m - 1), 0))
        res[t] = np.where((OK[b] - OK[a] == 756) & (n.values[t] >= 1008) & (sd > 1e-10), mean / np.where(sd > 0, sd, 1), np.nan)
    res = pd.DataFrame(res, c.index, c.columns); raw = (c.shift(20) / c.shift(251) - 1).where(n >= 257); vol = r.rolling(60).std() * 252 ** .5
    alt = (raw / vol).where(n >= 257); primary = res.fillna(alt).fillna(raw)
    m50, m150, m200 = (c.rolling(k).mean() for k in (50, 150, 200)); mk = spy.shift(20) / spy.shift(251) - 1
    tt = ((c > m50).astype(int) + (c > m150) + (c > m200) + (m50 > m150) + (m150 > m200) + (m200 > m200.shift(20)) + (c >= c.rolling(252).min() * 1.3) + (c >= h.rolling(252).max() * .75) + (c.shift(20) / c.shift(251) - 1).sub(mk, axis=0).gt(0))
    form = c.shift(21) / c.shift(251) - 1; pos, neg = ((r > 0).astype(float).rolling(230).mean().shift(21), (r < 0).astype(float).rolling(230).mean().shift(21)); idn = (np.sign(form) * (neg - pos)).where(n >= 257)
    pc = c.shift(1); tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs())); atr = tr.ewm(alpha=1 / 20, adjust=False, min_periods=20).mean()
    ok = (tt >= 5) & ~(idn >= .2) & primary.notna() & (n >= 252) & c.notna()
    return dict(primary=primary, residual=res, tt=tt, id=idn, atr=atr, ok=ok, up=(spy / spy.shift(251) - 1) > 0)


# ------------------------------------------------------------------ the bot, one day at a time
def simulate(D, S, mask, score, half, bps, seed=None, target=1.5, start=1009):
    o, h, l, c = (D[k].values for k in "ohlc"); sc, ok, atr, up = score.values, (S["ok"] & mask).values, S["atr"].values, S["up"].values; half = half.values
    if seed is not None:                       # random picks: every share gets another share's scores, so rankings are as steady as the real ones but mean nothing
        sc = sc[:, np.random.default_rng(seed).permutation(sc.shape[1])]; md = np.nanmedian(np.where(np.isfinite(sc), sc, np.nan), axis=1, keepdims=True); sc = np.where(np.isfinite(sc), sc, np.nan_to_num(md))
    k = bps / 1e4; cash, pos, tr, eq = 1.0, {}, [], np.ones(len(c)); last = np.zeros(c.shape[1])
    def sell(j, px, t, why):
        nonlocal cash
        p = pos.pop(j); cash += p["q"] * px * (1 - k); tr.append(dict(s=j, day=p["t"], exit_day=t, entry=p["e"], exit=px, why=why, r=(px * (1 - k) - p["e"] * (1 + k)) / (p["e"] - p["st"]), ret=px * (1 - k) / (p["e"] * (1 + k)) - 1))
    for t in range(start, len(c)):
        y = t - 1; can = np.flatnonzero(ok[y] & np.isfinite(sc[y])); order = can[np.argsort(-sc[y, can], kind="stable")]; n = len(order); rank = {j: (i + 1) / n for i, j in enumerate(order)}; sold = set()
        for j in list(pos):
            if not np.isfinite(o[t, j]):
                if not np.isfinite(c[t:t + 10, j]).any(): sell(j, last[j], t, "delisted")
                continue
            p = pos[j]; why = "too long" if t - p["t"] > 15 else "rank or filters" if rank.get(j, 9) > .33 else None
            if why: sell(j, o[t, j], t, why); sold.add(j)
        if up[y] and len(pos) < 5 and n:
            q = [j for j in order if rank[j] <= .10][:5]
            e0 = cash + sum(p["q"] * (o[t, j] if np.isfinite(o[t, j]) else last[j]) for j, p in pos.items())
            for j in q:
                if len(pos) >= 5: break
                if j in pos or j in sold or not np.isfinite(o[t, j]) or not atr[y, j] > 0: continue
                e, a = o[t, j], atr[y, j]
                if a >= e: continue
                w = min(.01 * (.5 if half[y] else 1) / (a / e), .10); cash -= e0 * w * (1 + k); pos[j] = dict(q=e0 * w / e, e=e, st=e - a, tp=e + target * a if target else np.inf, t=t)
        for j in list(pos):
            p = pos[j]
            if not np.isfinite(l[t, j]): continue
            if p["t"] < t and o[t, j] <= p["st"]: sell(j, o[t, j], t, "stop")
            elif p["t"] < t and o[t, j] >= p["tp"]: sell(j, o[t, j], t, "target")
            elif l[t, j] <= p["st"]: sell(j, p["st"], t, "stop")
            elif h[t, j] >= p["tp"]: sell(j, p["tp"], t, "target")
            else: last[j] = c[t, j]
        eq[t] = cash + sum(p["q"] * last[j] for j, p in pos.items())
    d = D["c"].index; x = pd.DataFrame(tr)
    if len(x): x["s"] = D["c"].columns[x.s]; x["day"], x["exit_day"] = d[x.day], d[x.exit_day]
    return x, pd.Series(eq, d).iloc[start:]


def stats(e):
    r = e.pct_change().dropna(); return (e.iloc[-1] / e.iloc[0]) ** (252 / len(e)) - 1, r.mean() / r.std() * 252 ** .5 if r.std() else 0, (e / e.cummax() - 1).min()


def held(D, mask):
    r = D["c"].pct_change(fill_method=None).clip(-.5, .5).where(mask.shift(1, fill_value=False)).mean(axis=1).fillna(0); ov = (D["o"] / D["c"].shift(1) - 1).clip(-.5, .5).where(mask).mean(axis=1).fillna(0); return (1 + r).cumprod(), ov


def excess(x, w, ov):
    wo = w.shift(1).fillna(1) * (1 + ov); a = wo.loc[x.day].values; atopen = x.why.isin(["too long", "rank or filters"]).values
    return x.ret.values - (np.where(atopen, wo.loc[x.exit_day].values, w.loc[x.exit_day].values) / a - 1)


HEAD = f"{'':22}{'Trades':>7}{'Avg R':>8}{'t':>6}{'Win':>5}{'at15bps':>9}{'vs list':>8}{'t':>6}{'Days':>5}{'CAGR':>8}{'Sharpe':>7}{'MaxDD':>7}   list held: CAGR, Sharpe, MaxDD"
def row(nm, D, S, m, score, half, cut=None, quiet=False, **kw):
    x, e = simulate(D, S, m, score, half, 5, **kw); x15, _ = simulate(D, S, m, score, half, 15, **kw); w, ov = held(D, m)
    if cut: a, b = cut; x, x15 = (v[(v.day >= a) & (v.day < b)] for v in (x, x15)); e = e[(e.index >= a) & (e.index < b)]
    if len(x) < 20: print(f"{nm:22}{len(x):7d}  too few"); return None
    x = x.assign(excess=excess(x, w, ov)).reset_index(drop=True); g, s, dd = stats(e); hg, hs, hd = stats(w.loc[e.index]); o = dict(trades=len(x), r=x.r.mean(), t=W.tstat(x), win=(x.r > 0).mean(), r15=x15.r.mean(), ex=x.excess.mean(), ext=W.tstat(x, "excess"), cagr=g, sharpe=s, dd=dd, held=hg, held_sharpe=hs, held_dd=hd)
    hold = (x.exit_day - x.day).dt.days.mean() * 5 / 7
    if not quiet: print(f"{nm:22}{len(x):7d}{o['r']:+8.3f}{o['t']:6.2f}{o['win']:5.0%}{o['r15']:+9.3f}{o['ex']:+8.2%}{o['ext']:6.2f}{hold:5.1f}{g:8.1%}{s:7.2f}{dd:7.1%}      {hg:6.1%} {hs:5.2f} {hd:6.1%}", flush=True)
    o["x"] = x; return o


def score_all(D, S, lists, half, main, runs=100):
    d = D["c"].index[1009:]; mid = d[len(d) // 2]; end = d[-1] + pd.Timedelta(days=1); P = S["primary"]; out = {}
    for nm, cut in {"WHOLE PERIOD": None, f"FIRST HALF, to {mid.date()}": (d[0], mid), "SECOND HALF": (mid, end)}.items():
        print(f"\n{nm}\n{HEAD}")
        for k, m in lists.items(): out[(nm[:5], k)] = row(k, D, S, m, P, half, cut)
    f, a, b = (out[(p, main)] for p in ("WHOLE", "FIRST", "SECON")); beat = {}
    print(f"\nRandom picks among shares that pass the same filters, {runs} runs each")
    for k, m in lists.items():
        z = [simulate(D, S, m, P, half, 5, seed=i) for i in range(runs)]; rr = np.array([x.r.mean() for x, _ in z]); sh = np.array([stats(e)[1] for _, e in z]); o = out[("WHOLE", k)]; beat[k] = (rr < o["r"]).mean()
        print(f"  {k:20} the bot {o['r']:+.3f}R, random {rr.mean():+.3f}R; the bot beats {beat[k]:.0%} of runs. Sharpe {o['sharpe']:.2f} against {sh.mean():.2f}", flush=True)
    ck = {"average trade positive, t above 2": f["r"] > 0 and f["t"] > 2, "positive in both halves": bool(a and b and a["r"] > 0 and b["r"] > 0), "beats the list over the same days, t above 1.65": f["ext"] > 1.65, "beats 95% of random picks": beat[main] >= .95, "still positive at 15 basis points a side": f["r15"] > 0}
    print(f"\nCHECKS on {main}")
    for c, v in ck.items(): print(f"  {'PASS' if v else 'FAIL'}  {c}")
    v = "PASS" if all(ck.values()) else "FAIL"; print("VERDICT:", v)
    for k in lists:
        x = out[("WHOLE", k)]["x"]; print(f"{k}: " + ", ".join(f"{y} {g.r.mean():+.2f}R ({len(g)})" for y, g in x.groupby(x.day.dt.year)) + " | " + ", ".join(f"{w} {len(g) / len(x):.0%} {g.r.mean():+.2f}R" for w, g in x.groupby("why")))
    print(f"\nFOR INFORMATION ONLY\n{HEAD}")
    for k, m in lists.items():
        row(k + ", A", D, S, m, S["residual"].add(100).fillna(P), half); row(k + ", B", D, S, m, P, half, target=None)
    print("A = shares with under four years of history ranked below the rest, not on a different scale. B = no profit target.")
    return v, {f"{a} | {b}": {q: z for q, z in (o or {}).items() if q != "x"} for (a, b), o in out.items()}


# ------------------------------------------------------------------ real data
def factors(px):
    rows = [q for q in (x.split() for x in open(FF)) if len(q) == 5 and q[0].isdigit() and len(q[0]) == 8]
    f = pd.DataFrame(rows, columns=["d", "m", "s", "h", "rf"]).set_index("d").astype(float) / 100; f.index = pd.to_datetime(f.index, format="%Y%m%d"); f = pd.DataFrame(dict(mkt=f.m + f.rf, smb=f.s, hml=f.h)); f = f[~f.index.duplicated()]
    r = px.pct_change(fill_method=None); e = pd.DataFrame(dict(mkt=r.SPY, smb=r.IWM - r.SPY, hml=r.IVE - r.IVW)).dropna(); both = e.index.intersection(f.index); beta = np.linalg.lstsq(e.loc[both].values, f.loc[both].values, rcond=None)[0]
    new = e[e.index > f.index[-1]]; out = pd.concat([f.loc[f.index >= px.index[0]], pd.DataFrame(new.values @ beta, new.index, f.columns)]).reindex(px.index); print(f"Factors: French to {f.index[-1].date()}, then {len(new)} days from ETFs; {out.iloc[1:].isna().any(axis=1).sum()} days missing"); return out.fillna(0)


def vix_half(idx):
    try:
        import yfinance as yf
        v = yf.download("^VIX", start="2015-01-01", progress=False)["Close"].squeeze(); v.index = pd.to_datetime(v.index).tz_localize(None).normalize(); q = v.rolling(252).apply(lambda x: (x <= x[-1]).mean(), raw=True).reindex(idx).ffill(); print(f"VIX in the top fifth of its year on {(q > .8).mean():.0%} of days"); return q > .8
    except Exception as e: print("VIX not available, full size used:", str(e)[:80]); return pd.Series(False, idx)


def load(first="2016-01-01", monthly="2016-01-01", since="2019-09-01"):
    from config import CFG
    api = U.Api(); T = time.time(); end = pd.Timestamp.now(tz="America/New_York").normalize().isoformat(); old = list(CFG.long_universe); A = api.assets(); syms = sorted(set(A) | set(old))
    m = api.many(syms, "1Month", monthly, end, 400); m["day"] = m.t.dt.tz_localize(None).dt.normalize(); m["dv"] = m.v * m.vw; dv, mc = (m.pivot_table(index="day", columns="s", values=k, aggfunc="last").sort_index() for k in ("dv", "c"))
    late = dv.index >= since; top = (dv.rolling(3, min_periods=3).mean().where(mc > 10).rank(axis=1, ascending=False) <= 500)[late]; use = sorted(set(top.columns[top.any()]) | set(old)); print(f"{len(syms)} possible shares, {len(use)} were in the top 500 at some point since {since}, {time.time() - T:.0f}s", flush=True)
    d = api.many(use + ["SPY", "IWM", "IVE", "IVW"], "1Day", first, end, 60); D = B.daily_panel(d); ix = ["SPY", "IWM", "IVE", "IVW"]; days = D["c"]["SPY"].dropna().index; px = D["c"][ix].reindex(days); D = {k: v.drop(columns=ix).reindex(days) for k, v in D.items()}
    print(f"Daily prices for {D['c'].shape[1]} shares, {days[0].date()} to {days[-1].date()}, {(D['c'].apply(lambda x: x.last_valid_index()) < days[-10]).sum()} later delisted, {time.time() - T:.0f}s", flush=True)
    F = factors(px); L = {"your 66": pd.DataFrame({s: s in old for s in D["c"]}, days)}
    for n in SIZES: L[f"top {n}"] = U.members(dv, mc, days, n).reindex(columns=D["c"].columns, fill_value=False)
    return D, px, F, L, T


def main():
    D, px, F, L, T = load(); days = px.index; S = signals_all(D, px.SPY, F); half = vix_half(days)
    print("Shares passing the filters on an average day:", {k: round(float((S["ok"] & v).iloc[1009:].sum(axis=1).mean())) for k, v in L.items()}); print("Test period:", days[1009].date(), "to", days[-1].date()); g, s, dd = stats(px.SPY.iloc[1009:]); print(f"S&P 500 fund over the test: {g:.1%} a year, Sharpe {s:.2f}, worst fall {dd:.1%}")
    v, res = score_all(D, S, L, half, "top 300"); json.dump(dict(verdict=v, results=res), open("momentum_universe_results.json", "w"), indent=1, default=float); print(f"Done in {time.time() - T:.0f}s")


# ------------------------------------------------------------------ self-test
def fake(edge, T=2100, N=80, seed=3):
    rng = np.random.default_rng(seed); days = pd.bdate_range("2017-01-02", periods=T); F = pd.DataFrame(rng.normal([.0004, 0, 0], [.01, .005, .005], (T, 3)), days, ["mkt", "smb", "hml"]); eps = rng.normal(0, .018, (T, N)); mu = np.zeros((T, N))
    if edge:
        for i in range(0, T, 250): mu[i:i + 500] = rng.permutation(np.linspace(-.004, .004, N))      # winners keep winning
    r = F.values @ rng.normal([1, .2, 0], [.3, .4, .4], (N, 3)).T + eps + mu; c = 50 * np.exp(np.cumsum(r, 0)); o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, .004, (T, N))); hi, lo = np.maximum(o, c) * np.exp(abs(rng.normal(0, .007, (T, N)))), np.minimum(o, c) * np.exp(-abs(rng.normal(0, .007, (T, N)))); cols = [f"S{i}" for i in range(N)]
    D = {k: pd.DataFrame(v, days, cols) for k, v in zip("ohlc", (o, hi, lo, c))}
    for k in D: D[k].iloc[:900, 0] = np.nan; D[k].iloc[1500:, 1] = np.nan                               # one late listing, one delisting
    return D, pd.Series(100 * np.exp(F.mkt.cumsum()), days), F


def selftest():
    import signals as G, ta
    D, spy, F = fake(True); S = signals_all(D, spy, F); bad = n = 0; rng = np.random.default_rng(0)
    for _ in range(150):
        t, j = int(rng.integers(1010, 2099)), int(rng.integers(0, 80)); s = f"S{j}"; df = pd.DataFrame(dict(Open=D["o"][s], High=D["h"][s], Low=D["l"][s], Close=D["c"][s])).iloc[:t + 1].dropna()
        if len(df) < 252 or df.index[-1] != D["c"].index[t]: continue
        re = G.residual_momentum_score(df, F.mkt, F.smb, F.hml); va = G.vol_adjusted_momentum(df); want = [re if np.isfinite(re) else va, G.trend_template_score(df, pd.DataFrame(dict(Close=spy.iloc[:t + 1])))["conditions_met"], G.information_discreteness(df), ta.volatility.AverageTrueRange(df.High, df.Low, df.Close, 20).average_true_range().iloc[-1]]
        got = [S[k].at[df.index[-1], s] for k in ("primary", "tt", "id", "atr")]; n += 1; bad += not np.allclose(got, want, rtol=2e-3, atol=1e-6, equal_nan=True)
        if bad == 1: print("first mismatch", s, t, got, want); bad += .001
    print(f"Signals match the bot's own code on {n - int(bad)} of {n} random share-days"); assert bad < 1
    for edge in (True, False):
        D, spy, F = fake(edge, seed=11); S = signals_all(D, spy, F); print(f"\n===== SELF-TEST: {'winners keep winning' if edge else 'pure noise'} ====="); m = pd.DataFrame(True, D["c"].index, D["c"].columns); v, _ = score_all(D, S, {"top 300": m}, pd.Series(False, m.index), "top 300", 20); assert (v == "PASS") == edge, "self-test failed"
    print("\nSelf-test passed")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--years", type=int); a.add_argument("--selftest", action="store_true"); a = a.parse_args(); selftest() if a.selftest else main()
