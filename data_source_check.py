"""
data_source_check.py - which free real-time source is good enough for the pullback bot?

Alpaca's full-market bars are free but 15 minutes late. This replays recent days and asks, for each
real-time source, how often it finds the same buy signal as the full-market data. Read only.
"""
import time
import numpy as np
import pandas as pd
import intraday_pullback_backtest as B, pullback_bot as P

NY = "America/New_York"


def yahoo(syms, start, end):
    import yfinance as yf
    d = yf.download([s.replace(".", "-") for s in syms], start=start, end=end, interval="1m", progress=False, auto_adjust=False, group_by="ticker", threads=False)
    out = []
    for s in syms:
        try: x = d[s.replace(".", "-")].dropna(subset=["Close"])
        except KeyError: continue
        out.append(pd.DataFrame(dict(s=s, t=x.index.tz_convert(NY), o=x.Open.values, h=x.High.values, l=x.Low.values, c=x.Close.values)))
    return pd.concat(out) if out else pd.DataFrame(columns=list("stohlc"))


class Feed(B.Alpaca):
    def __init__(self, feed): super().__init__(); g = self.s.get; self.s.get = lambda u, params, timeout: g(u, params=dict(params, feed=feed), timeout=timeout)


def main(days=20):
    from config import CFG
    now = pd.Timestamp.now(tz=NY); sip, iex = B.Alpaca(), Feed("iex")
    D = B.daily_panel(sip.bars(CFG.long_universe + ["QQQ"], "1Day", (now - pd.Timedelta(days=600)).strftime("%Y-%m-%d"), (now - pd.Timedelta(minutes=20)).isoformat()))
    q = D["c"]["QQQ"].dropna(); D = {k: v.drop(columns="QQQ").reindex(q.index) for k, v in D.items()}; ok, lv, adr, _ = B.setups(D, q)
    use = [d for d in q.index[-days:] if d < now.tz_localize(None).normalize()]; res = {"IEX (Alpaca)": [], "Yahoo": []}; got = {k: 0 for k in res}; want = 0
    for d in use:
        S = [s for s in ok.columns if np.isfinite(lv[21].at[d, s])]      # every share, set up or not: this tests the data, not the rule
        z = lambda hm: pd.Timestamp(f"{d.date()} {hm}", tz=NY).isoformat(); a = sip.bars(S, "1Min", z("09:30"), z("15:59"))
        src = {"IEX (Alpaca)": iex.bars(S, "1Min", z("09:30"), z("15:59"))}
        try: src["Yahoo"] = yahoo(S, d.strftime("%Y-%m-%d"), (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        except Exception as e: print(d.date(), "Yahoo failed", str(e)[:80]); src["Yahoo"] = a.iloc[:0]
        time.sleep(1)
        for s in S:
            L = {n: lv[n].at[d, s] for n in lv}; f = lambda x: x[x.s == s].sort_values("t").reset_index(drop=True); m = f(a); want += len(m)
            e = B.find_entries(m, L, P.LOOSE) if len(m) > 1 else []; t0 = m.t[e[0][0]] if e else None
            for k, b in src.items():
                x = f(b); x = x[x.t.dt.strftime("%H:%M").between("09:30", "15:59")].reset_index(drop=True); got[k] += len(x); j = m.merge(x, on="t", suffixes=("", "2")); e2 = B.find_entries(x, L, P.LOOSE) if len(x) > 1 else []
                res[k].append(dict(sip=t0, src=x.t[e2[0][0]] if e2 else None, err=(j.c2 / j.c - 1).abs().median() * 1e4 if len(j) else np.nan))
    print(f"{len(use)} days, {len(res['Yahoo'])} share-days, {sum(r['sip'] is not None for r in res['Yahoo'])} full-market signals")
    for k, r in res.items():
        a = [x for x in r if x["sip"] is not None]; lag = np.array([(x["src"] - x["sip"]).total_seconds() / 60 if x["src"] is not None else np.nan for x in a])
        extra = sum(x["src"] is not None for x in r if x["sip"] is None)
        print(f"{k}: minutes present {got[k] / want:.1%}, typical price difference {np.nanmedian([x['err'] for x in r]):.1f}bps, signal within 2 minutes {np.mean(np.abs(lag) <= 2):.0%}, within 15 minutes {np.mean(np.abs(lag) <= 15):.0%}, missed {np.isnan(lag).mean():.0%}, false signals {extra}")


if __name__ == "__main__": main()
