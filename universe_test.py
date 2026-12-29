"""
universe_test.py - does the pullback rule work beyond the 66 hand-picked shares?

Fixed before seeing any result
  * the rule is exactly the one pullback_bot.py trades: stop 1.5 daily ranges, sell after a close below the 21 day EMA
  * wider lists are the 150, 300 and 500 most traded US shares, re-picked each month from the previous
    three months' dollar volume, price above $10, delisted shares included, funds removed
  * costs 5 basis points a side, 15 also shown
  * PASS needs all four, on the 300 list without the original 66, which the rule has never been tested on:
      average trade positive with t above 2; positive both before and from 2025;
      beats the same list over the same days with t above 1.65; and positive at 15 basis points
Read only. Places no orders.
"""
import argparse, json, os, re, time
import numpy as np
import pandas as pd
import intraday_pullback_backtest as B, intraday_pullback_wide as W

SPLIT = pd.Timestamp("2025-01-01"); SIZES = (150, 300, 500); LOOSE = dict(B.P, min_stop=0, max_stop=1); K = 1.5
FUND = re.compile(r"\b(ETF|ETN|ETNs|ETP|Funds?|iShares|ProShares|SPDR|Direxion|Invesco QQQ|Vanguard|Global X|GraniteShares|YieldMax|Defiance|T-Rex|Tradr|VanEck|WisdomTree|Roundhill|Leveraged?|Leverage Shares|[23]X|1\.5X|Ultra|Bull|Bear|Warrants?|Rights?|Units?|Preferred|Notes|Index|Acquisition|Bitcoin Trust|Ethereum Trust|Grayscale|SPAC|Test)\b", re.I)


class Api(B.Alpaca):
    def assets(self):
        out = {}
        for st in ("inactive", "active"):
            r = self.s.get("https://paper-api.alpaca.markets/v2/assets", params=dict(status=st, asset_class="us_equity"), timeout=120); r.raise_for_status()
            for a in r.json():
                if a["exchange"] in ("NYSE", "NASDAQ", "AMEX") and re.fullmatch(r"[A-Z]{1,5}(\.[AB])?", a["symbol"]) and not FUND.search(a.get("name") or "Test"): out[a["symbol"]] = (a.get("name") or "")[:40]
        return out

    def many(self, syms, tf, a, b, size):
        """Like bars(), with volume, in groups, skipping any symbol the data service does not know."""
        out = []
        for i in range(0, len(syms), size):
            g = list(syms[i:i + size])
            while g:
                try: out.append(self.vbars(g, tf, a, b)); break
                except RuntimeError as e:
                    m = re.search(r"invalid symbol[^A-Z]*([A-Z.]+)", str(e))
                    if not m or m[1] not in g: raise
                    g.remove(m[1])
        return pd.concat(out, ignore_index=True)

    def vbars(self, syms, tf, start, end):
        rows, tok = [], None
        while True:
            time.sleep(max(0, .31 - (time.time() - self.last))); q = dict(symbols=",".join(syms), timeframe=tf, start=start, end=end, adjustment="split", feed="sip", limit=10000)
            if tok: q["page_token"] = tok
            for a in range(7):
                try: r = self.s.get(self.URL, params=q, timeout=60)
                except Exception: time.sleep(5 * (a + 1)); continue
                if r.status_code == 429 or r.status_code >= 500: time.sleep(8 * (a + 1)); continue
                break
            else: raise RuntimeError("no answer")
            self.last = time.time()
            if r.status_code != 200: raise RuntimeError(f"{r.status_code} {r.text[:200]}")
            j = r.json()
            for s, b in (j.get("bars") or {}).items(): rows += [(s, x["t"], x["o"], x["h"], x["l"], x["c"], x["v"], x.get("vw", x["c"])) for x in b]
            tok = j.get("next_page_token")
            if not tok: break
        d = pd.DataFrame(rows, columns=["s", "t", "o", "h", "l", "c", "v", "vw"]); d["t"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York"); return d


def members(mon_dv, mon_c, days, n):
    """Top n by the previous three full months' dollar volume. Known before each month starts."""
    dv = mon_dv.rolling(3, min_periods=3).mean().where(mon_c > 10); rk = dv.rank(axis=1, ascending=False) <= n
    rk.index = rk.index.to_period("M") + 1; p = pd.DatetimeIndex(days).to_period("M")
    return rk.reindex(p).fillna(False).astype(bool).set_axis(days)


# ------------------------------------------------------------------ trades and scores
def one_trade(D, ema, adr, s, d, m, L):
    e = B.find_entries(m, L, LOOSE); a = adr.at[d, s]
    if not e or not np.isfinite(a): return None
    i, n, px, _ = e[0]; st = px * (1 - K * a); x, out, why = W.follow(D, ema, adr, s, d, n, m, i, px, st, "trend")
    if not np.isfinite(out): c = D["c"][s].dropna(); x, out, why = c.index[-1], c.iloc[-1], "delisted"
    return dict(s=s, day=d, t=m.t.values[i], i=i, ema=n, entry=px, stop=st, exit_day=x, exit=out, why=why, dist=K * a, close=m.c.values[-1])


def pick(t, mask):
    """Keeps signals on the list that day, one position per share at a time."""
    t = t[[mask.at[r.day, r.s] for r in t.itertuples()]].sort_values("t"); busy, keep = {}, []
    for r in t.itertuples():
        if busy.get(r.s, pd.Timestamp(0)) >= r.day: continue
        busy[r.s] = r.exit_day; keep.append(r.Index)
    t = t.loc[keep].reset_index(drop=True); t["r"] = B.r_mult(t, B.MAIN); return t


def peers(t, D, mask):
    r = D["c"].pct_change(fill_method=None).clip(-.5, .5).where(mask).mean(axis=1).fillna(0); w = (1 + r).cumprod()
    wo = w.shift(1).fillna(1) * (1 + (D["o"] / D["c"].shift(1) - 1).clip(-.5, .5).where(mask).mean(axis=1).fillna(0)); k = 2 * B.MAIN / 1e4
    p = np.where(t.why.isin(["trend/time", "gap"]), wo.loc[t.exit_day].values, w.loc[t.exit_day].values); t = t.copy()
    t["ret"] = t.exit / t.entry - 1 - k
    t["excess"] = np.where(t.exit_day == t.day, t.ret, t.exit.values / t.close.values - 1 - (p / w.loc[t.day].values - 1) + (t.close / t.entry - 1) - k)
    return t, w


HEAD = f"{'':34}{'Trades':>7}{'a day':>7}{'Avg R':>8}{'t':>6}{'Win':>5}{'at15bps':>9}{'vs list':>8}{'t':>6}{'CAGR':>8}{'Sharpe':>7}{'MaxDD':>7}{'  list held: CAGR, Sharpe, MaxDD'}"
def line(nm, t, D, mask, a, b):
    t, w = peers(t, D, mask); t = t[(t.day >= a) & (t.day < b)].reset_index(drop=True); cut = {k: v[(v.index >= a) & (v.index < b)] for k, v in D.items()}; nd = len(cut["c"])
    if len(t) < 20: print(f"{nm:34}{len(t):7d}  too few"); return None
    t.loc[t.exit_day >= b, "exit_day"] = cut["c"].index[-1]
    p, _ = B.portfolio(t, cut, B.MAIN); x = w[(w.index >= a) & (w.index < b)]; r = x.pct_change().dropna()
    o = dict(trades=len(t), r=t.r.mean(), t=W.tstat(t), r15=B.r_mult(t, 15).mean(), ex=t.excess.mean(), ext=W.tstat(t, "excess"), held=(x.iloc[-1] / x.iloc[0]) ** (252 / len(x)) - 1, held_sharpe=r.mean() / r.std() * 252 ** .5, held_dd=(x / x.cummax() - 1).min(), **p)
    print(f"{nm:34}{len(t):7d}{len(t) / nd:7.1f}{o['r']:+8.3f}{o['t']:6.2f}{(t.r > 0).mean():5.0%}{o['r15']:+9.3f}{o['ex']:+8.2%}{o['ext']:6.2f}{p['cagr']:8.1%}{p['sharpe']:7.2f}{p['max_dd']:7.1%}      {o['held']:6.1%} {o['held_sharpe']:5.2f} {o['held_dd']:6.1%}"); return o


def score(raw, D, masks, old, main):
    first, end = raw.day.min(), D["c"].index[-1] + pd.Timedelta(days=1); L = {"original shares": pd.DataFrame({s: s in old for s in D["c"]}, D["c"].index)}
    for n, m in masks.items(): L[f"top {n}"] = m; L[f"top {n}, without the originals"] = m & ~L["original shares"]
    res = {}
    for nm, (a, b) in {"BEFORE 2025": (first, SPLIT), "FROM 2025": (SPLIT, end), "WHOLE PERIOD": (first, end)}.items():
        print(f"\n{nm}\n{HEAD}")
        for k, m in L.items(): res[(nm, k)] = line(k, pick(raw, m), D, m, a, b)
    k = f"top {main}, without the originals"; f, x, y = (res[(p, k)] for p in ("WHOLE PERIOD", "BEFORE 2025", "FROM 2025"))
    ck = {"average trade positive, t above 2": f and f["t"] > 2 and f["r"] > 0, "positive before and from 2025": x and y and x["r"] > 0 and y["r"] > 0, "beats the same list over the same days, t above 1.65": f and f["ext"] > 1.65, "still positive at 15 basis points a side": f and f["r15"] > 0}
    print(f"\nCHECKS on {k}")
    for c, v in ck.items(): print(f"  {'PASS' if v else 'FAIL'}  {c}")
    v = "PASS" if all(ck.values()) else "FAIL"; print("VERDICT:", v); t = pick(raw, L[k]); q = t.sort_values("r")
    print("By year:", ", ".join(f"{y} {g.r.mean():+.2f}R ({len(g)})" for y, g in t.groupby(t.day.dt.year)))
    print("Worst:", ", ".join(f"{r.s} {r.day.date()} {r.r:+.1f}R {r.why}" for r in q.head(4).itertuples())); print("Best:", ", ".join(f"{r.s} {r.day.date()} {r.r:+.1f}R" for r in q.tail(4).itertuples()))
    print(f"Without the best 1% of trades: {q.r.iloc[:-max(1, len(q) // 100)].mean():+.3f}R")
    return v, {f"{a} | {b}": o for (a, b), o in res.items()}


def main(years):
    from config import CFG
    api = Api(); T = time.time(); end = pd.Timestamp.now(tz="America/New_York").normalize(); start = end - pd.DateOffset(years=years); warm = (start - pd.DateOffset(days=330)).strftime("%Y-%m-%d"); stop = end.isoformat()
    old = set(CFG.long_universe); A = api.assets(); syms = sorted(set(A) | old); print(f"{len(syms)} possible shares, active and delisted"); print("Hand-picked shares missing from the list:", sorted(old - set(A)) or "none")
    m = api.many(syms, "1Month", warm, stop, 400); m["day"] = m.t.dt.tz_localize(None).dt.normalize(); m["dv"] = m.v * m.vw
    dv, mc = (m.pivot_table(index="day", columns="s", values=k, aggfunc="last").sort_index() for k in ("dv", "c")); print(f"Monthly volumes for {dv.shape[1]} shares, {time.time() - T:.0f}s", flush=True)
    top = (dv.rolling(3, min_periods=3).mean().where(mc > 10).rank(axis=1, ascending=False) <= max(SIZES)); use = sorted(set(top.columns[top.any()]) | old); print(f"{len(use)} shares were in the top {max(SIZES)} at some point")
    d = api.many(use + ["QQQ"], "1Day", warm, stop, 60); D = B.daily_panel(d); q = D["c"]["QQQ"].dropna(); D = {k: v.drop(columns="QQQ").reindex(q.index) for k, v in D.items()}; last = D["c"].apply(lambda x: x.last_valid_index())
    print(f"Daily prices for {D['c'].shape[1]} shares over {len(q)} days, {(last < q.index[-10]).sum()} of them later delisted, {time.time() - T:.0f}s", flush=True)
    masks = {n: members(dv, mc, q.index, n).reindex(columns=D["c"].columns, fill_value=False) for n in SIZES}; now = masks[300].iloc[-1]; print("Examples in today's top 300 but not in the 66:", ", ".join([s for s in now.index[now] if s not in old][:60]))
    ok, lv, adr, ema = B.setups(D, q); anyl = masks[max(SIZES)] | pd.DataFrame({s: s in old for s in D["c"]}, q.index); ok = ok & anyl; ok[ok.index < start.tz_localize(None)] = False
    by = {}
    for dd, s in B.candidates(D, ok, lv): by.setdefault(dd, []).append(s)
    print(f"{sum(map(len, by.values()))} share-days need minute prices, over {len(by)} dates", flush=True); rows = []
    for j, (dd, ss) in enumerate(sorted(by.items())):
        z = lambda hm: pd.Timestamp(f"{dd.date()} {hm}", tz="America/New_York").isoformat()
        for s, x in api.vbars(ss, "1Min", z("09:30"), z("15:59")).groupby("s"):
            if len(x) < 200: continue
            r = one_trade(D, ema, adr, s, dd, x.sort_values("t").reset_index(drop=True), {n: lv[n].at[dd, s] for n in lv})
            if r: rows.append(r)
        if j % 200 == 0: print(f"  {j}/{len(by)} dates, {len(rows)} signals, {time.time() - T:.0f}s", flush=True)
    raw = pd.DataFrame(rows).reset_index(drop=True); v, res = score(raw, D, masks, old, 300); raw.drop(columns=["t"]).to_csv("universe_trades.csv", index=False)
    json.dump(dict(verdict=v, results=res), open("universe_results.json", "w"), indent=1, default=float); print("Note: the original 66 were chosen in 2026, which flatters their rows. The other lists have no hindsight in them.")


def selftest():
    for planted in (True, False):
        D, fr = B.fake(planted, T=560, N=24); days = D["c"].index; D["c"].iloc[500:, 20] = np.nan; q = pd.Series(np.linspace(1, 2, 560), days); ok, lv, adr, ema = B.setups(D, q)
        raw = pd.DataFrame([r for d, s in B.candidates(D, ok, lv) if (r := one_trade(D, ema, adr, s, d, fr(d, s), {n: lv[n].at[d, s] for n in lv}))]).reset_index(drop=True); global SPLIT; SPLIT = pd.Timestamp("2024-07-01")
        print(f"\n===== SELF-TEST: {'edge planted' if planted else 'pure noise'} ====="); v, _ = score(raw, D, {300: pd.DataFrame(True, days, D["c"].columns)}, {f"S{i}" for i in range(6)}, 300); assert (v == "PASS") == planted, "self-test failed"
    c = pd.DataFrame({"A": [20.] * 8, "B": [20.] * 8, "C": [5.] * 8}, pd.date_range("2024-01-01", periods=8, freq="MS")); dv = c * 0 + [1, 2, 9]; dv.iloc[5:, 0] = 50
    m = members(dv, c, pd.bdate_range("2024-01-01", "2024-09-30"), 1); assert not m["C"].any() and not m.loc[:"2024-03", "B"].any() and m.loc["2024-04":"2024-06", "B"].all() and m.loc["2024-07":, "A"].all() and not m.loc["2024-07":, "B"].any(); print("\nMonthly lists use only earlier months. Self-test passed.")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--years", type=int, default=5); a.add_argument("--selftest", action="store_true"); a = a.parse_args(); selftest() if a.selftest else main(a.years)
