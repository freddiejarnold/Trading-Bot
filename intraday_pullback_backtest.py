"""
intraday_pullback_backtest.py

Tests a rule-based version of Martin Luk's long pullback entry on real one-minute bars.
Rules were fixed before any result was seen. Longs only, no margin. Places no orders.

Setup (known before the open, from daily bars)
  * leader: close above the 50 and 150 day EMA, and both the 9 and 21 day EMA rising
  * QQQ closed above its own 50 day EMA
Entry (one-minute bars, 09:45 to 15:30 New York)
  * price trades below the 9 or 21 day EMA, then a one-minute bar closes back above it
  * buy at the open of the next minute; stop at the low of the day so far
  * skip if the stop is under 0.3% or over 3% away; at most two tries per share per day
Size: risk 0.3% of the account, position capped at 22%, up to 8 positions, never over 100% invested
Exit: stop; or sell into strength at 9 day EMA + 2.5 average daily ranges;
      or next open after a close below the EMA it bounced from; or after 30 days

  python intraday_pullback_backtest.py --years 5     needs ALPACA_API_KEY and ALPACA_SECRET_KEY
  python intraday_pullback_backtest.py --selftest    no internet or keys needed
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

P = dict(risk=.003, cap=.22, max_pos=8, min_stop=.003, max_stop=.03, tries=2, k_adr=2.5, hold=30, t0="09:45", t1="15:30")
COSTS = (0, 2, 5, 15)      # basis points a side
MAIN = 5


# ------------------------------------------------------------------ Alpaca market data (read only)
class Alpaca:
    URL = "https://data.alpaca.markets/v2/stocks/bars"

    def __init__(self):
        import requests
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]})
        self.last = 0.0

    def bars(self, symbols, tf, start, end):
        out, tok = [], None
        while True:
            time.sleep(max(0, .33 - (time.time() - self.last)))
            q = dict(symbols=",".join(symbols), timeframe=tf, start=start, end=end, adjustment="split", feed="sip", limit=10000)
            if tok: q["page_token"] = tok
            for a in range(6):
                try:
                    r = self.s.get(self.URL, params=q, timeout=60)
                except Exception:
                    time.sleep(5 * (a + 1)); continue
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(10 * (a + 1)); continue
                break
            else:
                raise RuntimeError("Alpaca data unavailable after 6 tries")
            self.last = time.time()
            if r.status_code != 200:
                raise RuntimeError(f"Alpaca data error {r.status_code}: {r.text[:200]}")
            j = r.json()
            for sym, b in (j.get("bars") or {}).items():
                out += [(sym, x["t"], x["o"], x["h"], x["l"], x["c"]) for x in b]
            tok = j.get("next_page_token")
            if not tok: break
        d = pd.DataFrame(out, columns=["s", "t", "o", "h", "l", "c"])
        d["t"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York")
        return d


def daily_panel(d):
    d = d.assign(day=d.t.dt.tz_localize(None).dt.normalize())
    return {k: d.pivot_table(index="day", columns="s", values=k, aggfunc="last").sort_index() for k in "ohlc"}


# ------------------------------------------------------------------ signals
def setups(D, qqq):
    c, h, l = D["c"], D["h"], D["l"]
    ema = {n: c.ewm(span=n, adjust=False, min_periods=n).mean().where(c.notna()) for n in (9, 21, 50, 150)}
    adr = ((h - l) / c).rolling(20).mean()
    q = qqq > qqq.ewm(span=50, adjust=False, min_periods=50).mean()
    lead = (c > ema[50]) & (c > ema[150]) & (ema[9] > ema[9].shift(3)) & (ema[21] > ema[21].shift(3))
    ok = lead.mul(q.reindex(c.index).fillna(False).astype(int), axis=0).astype(bool)
    # everything the entry uses comes from the previous close
    return ok.shift(1, fill_value=False), {n: ema[n].shift(1) for n in (9, 21)}, adr.shift(1), ema


def candidates(D, ok, lv):
    """Share-days worth downloading: the setup held and the day's low went below a level.
    This only saves downloads; the entry rule needs that undercut anyway."""
    hit = ok & ((D["l"] < lv[9]) | (D["l"] < lv[21]))
    s = hit.stack(); return s[s].index


def find_entries(m, levels, p=P):
    """m: one share, one regular session of minute bars, time ordered. Returns possible entries."""
    hm = m.t.dt.strftime("%H:%M").values
    o, h, l, c = (m[k].values for k in "ohlc")
    low = np.minimum.accumulate(l); out = []
    for n, L in levels.items():
        if not np.isfinite(L): continue
        below = c < L
        sig = np.flatnonzero(~below[1:] & below[:-1]) + 1
        for i in sig:
            if i + 1 >= len(c) or not (p["t0"] <= hm[i] <= p["t1"]): continue
            e, st = o[i + 1], low[i]; d = 1 - st / e
            if p["min_stop"] <= d <= p["max_stop"]: out.append((i + 1, n, e, st))
    return sorted(out)


# ------------------------------------------------------------------ trade path and portfolio
def day_one(m, i, stop):
    hit = np.flatnonzero(m["l"].values[i:] <= stop)
    if not len(hit): return None
    j = i + hit[0]
    return j, min(stop, m["o"].values[j]) if j > i else stop


def after_day_one(D, ema, adr, s, d0, n, stop, p=P):
    """Follows the trade on daily bars. Assumes the stop comes first if a day touches both."""
    idx = D["c"].index; k = idx.get_loc(d0); O, H, L, C = (D[x][s].values for x in "ohlc")
    e9, en, a = ema[9][s].values, ema[n][s].values, adr[s].values
    leave = C[k] < en[k]
    for j in range(k + 1, len(idx)):
        if not np.isfinite(C[j]): continue
        if leave or j - k > p["hold"]: return idx[j], O[j], "trend/time"
        if L[j] <= stop: return idx[j], min(stop, O[j]), "gap" if O[j] < stop else "stop"
        t = e9[j - 1] * (1 + p["k_adr"] * a[j])
        if H[j] >= t: return idx[j], max(t, O[j]), "strength"
        leave = C[j] < en[j]
    return idx[-1], C[-1], "open"


def all_trades(D, ema, adr, lv, mins, p=P):
    rows = []
    for (d, s), m in mins.items():
        ent = find_entries(m, {n: lv[n].at[d, s] for n in lv}, p); free, tries = 0, 0
        for i, n, e, st in ent:
            if tries >= p["tries"] or i < free: continue
            tries += 1; x = day_one(m, i, st)
            if x: ex, px, why, free = d, x[1], "stop", x[0] + 1
            else: ex, px, why = after_day_one(D, ema, adr, s, d, n, st, p); free = 10 ** 9
            rows.append(dict(s=s, day=d, t=m.t.values[i], i=i, ema=n, entry=e, stop=st, exit_day=ex, exit=px, why=why, dist=1 - st / e))
    cols = ["s", "day", "t", "i", "ema", "entry", "stop", "exit_day", "exit", "why", "dist"]
    return pd.DataFrame(rows, columns=cols).sort_values("t").reset_index(drop=True)


def r_mult(t, bps):
    k = bps / 1e4; e = t.entry * (1 + k)
    return (t.exit * (1 - k) - e) / (t.entry - t.stop)


def portfolio(t, D, bps, p=P):
    k = bps / 1e4; C = D["c"].ffill(); days = C.index[C.index >= t.day.min()]
    by = {d: g for d, g in t.groupby("day")}; cash, pos, eq, kept = 1.0, {}, [], []
    last = 1.0
    for d in days:
        for s in [s for s, q in pos.items() if q["x"] <= d]:
            q = pos.pop(s); cash += q["sh"] * q["px"] * (1 - k)
        for r in by[d].itertuples() if d in by else ():
            if r.s in pos or len(pos) >= p["max_pos"]: continue
            w = min(p["risk"] / r.dist, p["cap"], max(0, cash / last / (1 + k)))
            if w < .01: continue
            sh = last * w / r.entry; cash -= sh * r.entry * (1 + k); kept.append(r.Index)
            if r.exit_day == d: cash += sh * r.exit * (1 - k)
            else: pos[r.s] = dict(sh=sh, x=r.exit_day, px=r.exit)
        last = cash + sum(q["sh"] * C.at[d, s] for s, q in pos.items()); eq.append(last)
    e = pd.Series(eq, days); r = e.pct_change().fillna(e.iloc[0] - 1); y = len(e) / 252
    return dict(cagr=e.iloc[-1] ** (1 / y) - 1, sharpe=r.mean() / r.std() * 252 ** .5 if r.std() else 0, max_dd=(e / e.cummax() - 1).min(), taken=len(kept)), kept


def placebo(t, mins, D, ema, adr, p=P, n=200, seed=1):
    """Same shares and stop distance, but buying at a random minute in the two hours after the real
    signal. Returns (random averages, the rule's average on the same trades)."""
    g = np.random.default_rng(seed); tot = np.zeros(n); cnt = 0; own = 0.0
    for r in t.itertuples():
        m = mins[(r.day, r.s)]; hm = m.t.dt.strftime("%H:%M").values
        # only minutes after the real signal: earlier ones would "know" the share was about to dip
        w = np.arange(r.i + 1, min(r.i + 121, len(m) - 1)); w = w[hm[w] <= "15:45"]
        if len(w) < 20: continue
        cnt += 1; own += r.r; cache = {}
        for a, i in enumerate(g.choice(w, n)):
            if i not in cache:
                e = m["o"].values[i]; st = e * (1 - r.dist); x = day_one(m, i, st)
                px = x[1] if x else after_day_one(D, ema, adr, r.s, r.day, r.ema, st, p)[1]
                cache[i] = (px * (1 - MAIN / 1e4) - e * (1 + MAIN / 1e4)) / (e - st)
            tot[a] += cache[i]
    return tot / max(cnt, 1), own / max(cnt, 1)


# ------------------------------------------------------------------ report
def report(D, mins, ok, lv, adr, ema, qqq, n_placebo=200):
    t = all_trades(D, ema, adr, lv, mins); out = {"signals": len(t)}
    if len(t) < 30:
        print(f"Only {len(t)} trades, too few to judge."); out["verdict"] = "TOO FEW TRADES"; return out
    t["r"] = r_mult(t, MAIN)
    print(f"\n{len(t)} signals in {t.s.nunique()} shares, {t.day.min().date()} to {t.day.max().date()}")
    print(f"Typical stop {t.dist.median():.2%} away. Exits: " + ", ".join(f"{k} {v:.0%}" for k, v in t.why.value_counts(normalize=True).items()))
    print(f"\n{'Cost a side':>12}{'Avg R':>9}{'Win':>7}{'CAGR':>9}{'Sharpe':>8}{'MaxDD':>8}{'Taken':>7}")
    for b in COSTS:
        r = r_mult(t, b); s, _ = portfolio(t, D, b); out[f"{b}bps"] = dict(avg_r=r.mean(), win=(r > 0).mean(), **s)
        print(f"{b:>9}bps{r.mean():9.3f}{(r > 0).mean():7.0%}{s['cagr']:9.1%}{s['sharpe']:8.2f}{s['max_dd']:8.1%}{s['taken']:7d}")
    q = qqq[qqq.index >= t.day.min()]; qr = q.pct_change().dropna()
    print(f"QQQ held over the same dates: {(q.iloc[-1] / q.iloc[0]) ** (252 / len(q)) - 1:.1%} a year, Sharpe {qr.mean() / qr.std() * 252 ** .5:.2f}, max drawdown {(q / q.cummax() - 1).min():.1%}")
    yr = t.groupby(t.day.dt.year).r.agg(["size", "mean"]); print("\nBy year at 5bps: " + ", ".join(f"{y} {a['mean']:+.2f}R ({int(a['size'])})" for y, a in yr.iterrows()))
    day = t.groupby("day").r.sum(); nd = t.groupby("day").size()      # trades on one day move together, so test by day
    resid = day - t.r.mean() * nd; tstat = t.r.mean() * len(t) / np.sqrt((resid ** 2).sum())
    top = t.r.sort_values(ascending=False); k = max(1, len(t) // 100)
    print(f"Average trade {t.r.mean():+.3f}R, t = {tstat:.2f}. Without the best 1% of trades: {top.iloc[k:].mean():+.3f}R. Worst trade {t.r.min():.1f}R")
    half = t.day.quantile(.5); a, b = t.r[t.day <= half].mean(), t.r[t.day > half].mean(); print(f"First half {a:+.3f}R, second half {b:+.3f}R")
    pl, own = placebo(t, mins, D, ema, adr, n=n_placebo); beat = float((pl < own).mean())
    print(f"Buying at a random minute in the next two hours averages {pl.mean():+.3f}R against {own:+.3f}R for the rule, which beats {beat:.0%} of {n_placebo} random versions")
    ck = {"average trade positive after costs, t above 2": t.r.mean() > 0 and tstat > 2, "positive in both halves": a > 0 and b > 0, "timing beats 95% of random entries": beat >= .95}
    print("\nFINAL CHECKS")
    for c, v in ck.items(): print(f"  {'PASS' if v else 'FAIL'}  {c}")
    out.update(t=tstat, first=a, second=b, placebo=beat, verdict="WORTH PAPER-TRADING" if all(ck.values()) else "DO NOT TRADE IT")
    print("VERDICT:", out["verdict"]); return out


# ------------------------------------------------------------------ self-test
def fake(planted, seed=3, T=520, N=14, drift=.0012):
    """Random minute prices. When planted, prices that reclaim the 9 or 21 day EMA drift upwards."""
    g = np.random.default_rng(seed); days = pd.bdate_range("2023-01-02", periods=T); S = [f"S{i}" for i in range(N)]
    base = pd.date_range("2000-01-01 09:30", periods=390, freq="min"); rows = {k: np.full((T, N), np.nan) for k in "ohlc"}; mins = {}
    for j, s in enumerate(S):
        px, e9, e21 = 100., 100., 100.
        for d in range(T):
            px *= np.exp(g.normal(drift, .006)); r = g.normal(0, .0007, 390); path = px * np.exp(np.cumsum(r))
            if planted:
                L = [x for x in (e9, e21)]; x = [np.flatnonzero((path[1:] >= v) & (path[:-1] < v)) for v in L]; x = [v[0] + 1 for v in x if len(v)]
                if x: i = min(x); path[i:] = path[i:] * np.exp(np.linspace(0, .02, 390 - i))
            o = np.r_[px, path[:-1]]; w = np.abs(g.normal(0, .0003, 390)); h = np.maximum(o, path) * (1 + w); l = np.minimum(o, path) * (1 - w)
            for k, v in zip("ohlc", (o[0], h.max(), l.min(), path[-1])): rows[k][d, j] = v
            mins[(days[d], s)] = (o, h, l, path); px = path[-1]; e9 += (px - e9) * .2; e21 += (px - e21) / 11
    D = {k: pd.DataFrame(v, days, S) for k, v in rows.items()}
    def frame(d, s):
        o, h, l, c = mins[(d, s)]; return pd.DataFrame(dict(t=(base + (d - pd.Timestamp("2000-01-01"))).tz_localize("America/New_York"), o=o, h=h, l=l, c=c))
    return D, frame


def selftest():
    for planted in (True, False):
        D, frame = fake(planted); q = pd.Series(np.linspace(1, 2, len(D["c"])), D["c"].index)
        ok, lv, adr, ema = setups(D, q); mins = {(d, s): frame(d, s) for d, s in candidates(D, ok, lv)}
        print(f"\n=== SELF-TEST: {'edge planted' if planted else 'pure noise'} ==="); r = report(D, mins, ok, lv, adr, ema, q, 60)
        assert (r["verdict"] == "WORTH PAPER-TRADING") == planted, "self-test failed"
    print("\nSelf-test passed.")


def load(years):
    from config import CFG
    api = Alpaca(); end = pd.Timestamp.now(tz="America/New_York").normalize(); start = end - pd.DateOffset(years=years)
    warm = (start - pd.DateOffset(days=330)).strftime("%Y-%m-%d"); stop = (end - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print("Downloading daily bars..."); D = daily_panel(api.bars(CFG.long_universe + ["QQQ"], "1Day", warm, stop)); qqq = D["c"]["QQQ"].dropna()
    D = {k: v.drop(columns="QQQ").reindex(qqq.index) for k, v in D.items()}
    print(f"{D['c'].shape[1]} shares, {len(qqq)} days"); ok, lv, adr, ema = setups(D, qqq)
    ok = ok.loc[:]; ok[ok.index < start.tz_localize(None)] = False
    cand = candidates(D, ok, lv); by = {}
    for d, s in cand: by.setdefault(d, []).append(s)
    print(f"{len(cand)} share-days need minute bars, over {len(by)} dates"); mins = {}; T = time.time()
    for n, (d, ss) in enumerate(sorted(by.items())):
        z = lambda hm: pd.Timestamp(f"{d.date()} {hm}", tz="America/New_York").isoformat()
        b = api.bars(ss, "1Min", z("09:30"), z("15:59"))
        for s, m in b.groupby("s"):
            if len(m) >= 200: mins[(d, s)] = m.sort_values("t").reset_index(drop=True)
        if n % 200 == 0: print(f"  {n}/{len(by)} dates, {time.time() - T:.0f}s", flush=True)
    miss = 1 - len(mins) / max(len(cand), 1); print(f"Minute bars found for {len(mins)} share-days ({miss:.1%} missing)")
    return D, mins, ok, lv, adr, ema, qqq


def main():
    a = argparse.ArgumentParser(); a.add_argument("--years", type=int, default=5); a.add_argument("--selftest", action="store_true"); a = a.parse_args()
    if a.selftest: return selftest()
    D, mins, ok, lv, adr, ema, qqq = load(a.years)
    out = report(D, mins, ok, lv, adr, ema, qqq)
    print("\nCaution: today's list of successful shares was applied to the past, which flatters every return here. "
          "Stops are assumed to fill at the stop price unless the share gaps through it.")
    json.dump(out, open("intraday_pullback_results.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
