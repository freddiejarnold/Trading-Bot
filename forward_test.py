"""
forward_test.py - a fair race on data nobody has seen.

Locked on 31 Dec 2026, before the start date. The versions, the 66 shares, the start date and the
review rules must not change. If any trading code they use is edited, the report says so.

  start     first trading day of 2027
  versions  A  main bot as it trades now, your 66 shares
            B  the same with no profit target, your 66
            C  as A, on the 300 most traded US shares, re-picked monthly
            D  as B, on the 300
            E  slow version: same ranking, 20 shares, checked monthly, no stop or target, on the 300
  against   holding the same list, holding the S&P 500 fund, and the two live paper accounts
  costs     5 basis points a side in the simulations. Dividends are left out everywhere.
  review    nothing is judged before 31 Dec 2027. A version is dropped if it is behind its list by then.
            One is worth more money or attention only if it is ahead of both its list and the S&P 500 with
            t above 1.65. Five versions are racing, so the best one will look good partly by luck.
Reads prices and account values only. Places no orders.
"""
import argparse, hashlib, inspect, json, os, time
import numpy as np
import pandas as pd
import momentum_universe_test as M, slow_momentum_test as Q

START, REVIEW = "2027-01-04", "2027-12-31"; OUT, REPORT = "forward_results.json", "FORWARD_TEST.md"
LOCK = "91c10f333d5d2044"
NAMES = {"A": ("Main bot's rules", "your 66"), "B": ("No profit target", "your 66"), "C": ("Main bot's rules", "top 300"), "D": ("No profit target", "top 300"), "E": ("Slow version", "top 300")}


def lock():
    from config import CFG
    src = "".join(inspect.getsource(f) for f in (M.signals_all, M.simulate, M.held, Q.slow)) + ",".join(CFG.long_universe) + START + repr(NAMES)
    return hashlib.sha256("".join(src.split()).encode()).hexdigest()[:16]


def race(D, S, L, half, spy, start):
    """Daily returns of every version and yardstick from the start date on."""
    i = int(np.searchsorted(D["c"].index, pd.Timestamp(start))); days = D["c"].index[i:]
    if len(days) < 1: return None, None
    R, T = {}, {}
    for k, (_, l) in NAMES.items():
        if k == "E": r, info = Q.slow(D, S, L[l], S["residual"], 20, 5, start=i); R[k] = r; T[k] = None
        else:
            x, e = M.simulate(D, S, L[l], S["primary"], half, 5, target=1.5 if k in "AC" else None, start=i); R[k] = e / e.shift(1).fillna(1) - 1; T[k] = x
    for l in ("your 66", "top 300"): R[l] = M.held(D, L[l])[0].pct_change().loc[days]
    R["S&P 500 fund"] = spy.pct_change().loc[days]; return pd.DataFrame(R), T


def live(start):
    """Daily values of the two paper accounts, if their keys are here. Read only."""
    import requests
    out = {}
    for nm, a, b in (("Main bot, live", "ALPACA_API_KEY", "ALPACA_SECRET_KEY"), ("Pullback bot, live", "PULLBACK_ALPACA_KEY", "PULLBACK_ALPACA_SECRET")):
        if not os.environ.get(a): continue
        try:
            j = requests.get("https://paper-api.alpaca.markets/v2/account/portfolio/history", params=dict(period="1A", timeframe="1D"), headers={"APCA-API-KEY-ID": os.environ[a].strip(), "APCA-API-SECRET-KEY": os.environ[b].strip()}, timeout=60); j.raise_for_status(); j = j.json()
            e = pd.Series(j["equity"], pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize(), dtype=float); e = e[e > 0]; e = e[~e.index.duplicated(keep="last")]
            before = e[e.index < pd.Timestamp(start)]; now = e[e.index >= pd.Timestamp(start)]
            if len(now): base = before.iloc[-1] if len(before) else now.iloc[0]; out[nm] = pd.Series(np.r_[now.iloc[0] / base, (now / now.shift(1)).values[1:]] - 1, now.index)
        except Exception as x: print(f"{nm}: not available ({str(x)[:80]})")
    return out


def report(R, T, start, changed, rehearsal=False):
    days = R.index; total = lambda r: (1 + r.fillna(0)).prod() - 1; fall = lambda r: min(0, ((1 + r.fillna(0)).cumprod() / (1 + r.fillna(0)).cumprod().cummax().clip(lower=1) - 1).min()); rows, res = [], {}
    lst = {**{k: v[1] for k, v in NAMES.items()}, "Main bot, live": "your 66", "Pullback bot, live": "your 66"}
    for k in [c for c in R if c in lst]:
        r, b = R[k], R[lst[k]]; z = Q.monthly(r) - Q.monthly(b); t = z.mean() / z.std() * len(z) ** .5 if len(z) >= 12 else np.nan; x = T.get(k); n = len(x) if x is not None else None
        res[k] = dict(total=total(r), list=total(b), sp=total(R["S&P 500 fund"]), worst=fall(r), t=None if np.isnan(t) else t, closed=n); nm = f"{k}. {NAMES[k][0]}, {lst[k]}" if k in NAMES else k
        rows.append(f"| {nm} | {total(r):+.1%} | {total(r) - total(b):+.1%} | {total(r) - total(R['S&P 500 fund']):+.1%} | {fall(r):.1%} | {'' if n is None else n} | {'too early' if np.isnan(t) else f'{t:.2f}'} |")
    done = days[-1] >= pd.Timestamp(REVIEW)
    text = [f"# {'REHEARSAL, does not count' if rehearsal else 'Forward test'}", "", f"{days[0].date()} to {days[-1].date()}, {len(days)} trading days. {'Review date reached.' if done else 'Nothing is judged before ' + REVIEW + '.'}", "",
            "| Version | Return | Against holding its list | Against the S&P 500 | Worst fall | Trades closed | t |", "|---|---|---|---|---|---|---|", *rows, "", f"Holding your 66: {total(R['your 66']):+.1%}. Holding the top 300: {total(R['top 300']):+.1%}. S&P 500 fund: {total(R['S&P 500 fund']):+.1%}. Dividends left out.", ""]
    if changed: text += ["**Warning: the trading code or share list has changed since this test was locked, so these results no longer count as a fair test.**", ""]
    return "\n".join(text + ["Rules and versions are fixed in forward_test.py."]), res


def telegram(res, R):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (tok and chat): return
    import requests
    msg = f"[Forward test] {len(R)} trading days in\n" + "\n".join(f"{NAMES[k][0] + ', ' + NAMES[k][1] if k in NAMES else k}: {v['total']:+.1%} (its list {v['list']:+.1%})" for k, v in res.items()) + f"\nS&P 500 fund: {next(iter(res.values()))['sp']:+.1%}\nNothing is judged before {REVIEW}."
    try: requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json=dict(chat_id=chat, text=msg), timeout=15)
    except Exception: print("Telegram message failed")


def main(rehearse, send):
    start = rehearse or START; changed = lock() != LOCK; print("Lock:", lock(), "CHANGED" if changed else "ok")
    if not rehearse and pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize() <= pd.Timestamp(START): print("Starts after the first trading day of 2027."); return
    first = (pd.Timestamp(start) - pd.DateOffset(years=4, months=7)).strftime("%Y-%m-%d"); mon = (pd.Timestamp(start) - pd.DateOffset(months=6)).strftime("%Y-%m-01")
    D, px, F, L, T0 = M.load(first=first, monthly=mon, since=mon); keep = px.index < pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize(); D, px, F, L = {k: v[keep] for k, v in D.items()}, px[keep], F[keep], {k: v[keep] for k, v in L.items()}      # finished days only
    S = M.signals_all(D, px.SPY, F); half = M.vix_half(px.index); R, T = race(D, S, L, half, px.SPY, start)
    if R is None: print("No trading days yet."); return
    for k, r in live(start).items(): R[k] = r.reindex(R.index)
    text, res = report(R, T, start, changed, bool(rehearse)); print(text)
    for k, x in T.items():
        if x is not None and len(x): print(f"{k}: closed trades average {x.r.mean():+.2f}R, {(x.r > 0).mean():.0%} won, latest " + ", ".join(f"{r.s} {r.why} {r.ret:+.1%}" for r in x.tail(4).itertuples()))
    if rehearse: print("Rehearsal: nothing saved."); return
    open(REPORT, "w").write(text + "\n"); json.dump(dict(start=START, to=str(R.index[-1].date()), locked=not changed, results=res), open(OUT, "w"), indent=1, default=float)
    if send: telegram(res, R)
    print(f"Done in {time.time() - T0:.0f}s")


def selftest():
    D, spy, F = M.fake(True, N=60, seed=4); S = M.signals_all(D, spy, F); days = D["c"].index; al = pd.DataFrame(True, days, D["c"].columns); L = {"your 66": al, "top 300": al}; half = pd.Series(False, days); st = str(days[1500].date()); R, T = race(D, S, L, half, spy, st)
    assert R.index[0] == days[1500] and not R.isna().any().any() and all((x.day >= days[1500]).all() for x in T.values() if x is not None)
    cut = lambda X, n: {k: v.iloc[:n] for k, v in X.items()}; n = 1650; R2, _ = race(cut(D, n), {k: v.iloc[:n] for k, v in S.items()}, {k: v.iloc[:n] for k, v in L.items()}, half.iloc[:n], spy.iloc[:n], st); assert np.allclose(R.iloc[:n - 1500], R2), "a later week changed an earlier result"
    _, e = M.simulate(D, S, al, S["primary"], half, 5, start=1500); assert abs((1 + R["A"]).prod() - e.iloc[-1]) < 1e-9
    R["Main bot, live"] = R["A"]; t, res = report(R, T, st, True); assert "Warning" in t and res["A"]["total"] == res["Main bot, live"]["total"]; t, _ = report(R.iloc[:30], T, st, False); assert "too early" in t and "Warning" not in t
    print(t); print("Self-test passed: starts on the right day, and later weeks never change earlier results")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--rehearse"); a.add_argument("--send", action="store_true"); a.add_argument("--selftest", action="store_true"); a.add_argument("--lock", action="store_true"); a = a.parse_args()
    print(lock()) if a.lock else selftest() if a.selftest else main(a.rehearse, a.send)
