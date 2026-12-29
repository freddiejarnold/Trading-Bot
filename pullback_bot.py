"""
pullback_bot.py - PAPER ONLY. Trades the rule that passed intraday_pullback_wide.py.

Rule (do not change until about 100 trades have closed)
  setup  close above the 50 and 150 day EMA, 9 and 21 day EMA rising, QQQ above its 50 day EMA
  entry  first time today that price dips below the 9 or 21 day EMA and a one-minute bar closes
         back above it (09:45 to 15:30 New York); buy at the next check, within two hours
  stop   1.5 average daily ranges below the price paid, held at the broker until cancelled
  exit   the stop, or a daily close below the 21 day EMA (sold at the first check next day),
         or after 30 trading days
  size   risk 0.3% of the account, 22% cap, 8 positions, cash only

It runs in its own Alpaca paper account, runs after each main-bot scan, and only touches trades
recorded in pullback_log.json.

  python pullback_bot.py             normal check
  python pullback_bot.py --dry-run   price data only, no account access, no orders
  python pullback_bot.py --summary   results so far
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import intraday_pullback_backtest as B

PAPER = "https://paper-api.alpaca.markets"      # fixed on purpose: there is no live option
DATA = "https://data.alpaca.markets"
LOG = "pullback_log.json"
RISK, CAP, MAX_POS, STOP_ADR, HOLD, MAX_AGE = .003, .22, 8, 1.5, 30, 120
PAUSE_DD = .15                                  # no new trades if the account is 15% below its peak
LOOSE = dict(B.P, min_stop=0, max_stop=1)


class Broker:
    def __init__(self, key, secret):
        import requests
        self.s = requests.Session(); self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    def call(self, method, path, base=PAPER, ok=(200, 204, 207), **kw):
        for a in range(4):
            try: r = self.s.request(method, base + path, timeout=30, **kw)
            except Exception:
                if method != "GET": raise                    # never blindly repeat an order
                time.sleep(3 * (a + 1)); continue
            if method == "GET" and (r.status_code == 429 or r.status_code >= 500): time.sleep(5 * (a + 1)); continue
            if r.status_code not in ok: raise RuntimeError(f"{method} {path.split('?')[0]}: {r.status_code} {r.text[:160]}")
            return r.json() if r.text else {}
        raise RuntimeError(f"{method} {path.split('?')[0]}: no answer")

    def clock(self): return self.call("GET", "/v2/clock")
    def account(self): return self.call("GET", "/v2/account")
    def positions(self): return {p["symbol"]: p for p in self.call("GET", "/v2/positions")}
    def open_orders(self): return self.call("GET", "/v2/orders?status=open&limit=500&nested=false")
    def order(self, oid): return self.call("GET", f"/v2/orders/{oid}")
    def closed_sells(self, s, after):
        q = self.call("GET", f"/v2/orders?status=closed&limit=200&nested=false&symbols={s}&after={after}T00:00:00Z")
        return sorted([o for o in q if o["side"] == "sell" and float(o.get("filled_qty") or 0) > 0], key=lambda o: o["filled_at"] or "")
    def last_session(self, day):
        a = (day - pd.Timedelta(days=10)).strftime("%Y-%m-%d"); b = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        return pd.Timestamp(self.call("GET", f"/v2/calendar?start={a}&end={b}")[-1]["date"])
    def my_buy(self, s):
        """The bot's own latest buy of a share, used if the log lost it."""
        q = self.call("GET", f"/v2/orders?status=all&limit=200&nested=true&direction=desc&symbols={s}")
        return next((o for o in q if o["side"] == "buy" and str(o.get("client_order_id", "")).startswith("pullback-") and float(o.get("filled_qty") or 0) > 0), None)
    def cancel(self, oid): self.call("DELETE", f"/v2/orders/{oid}", ok=(200, 204, 404, 422))
    def submit(self, **o): return self.call("POST", "/v2/orders", json=o)

    def buy(self, s, qty, stop, cid):
        return self.submit(symbol=s, qty=str(qty), side="buy", type="market", time_in_force="gtc", order_class="oto",
                           stop_loss={"stop_price": f"{stop:.2f}"}, client_order_id=cid)

    def sell(self, s, qty): return self.submit(symbol=s, qty=str(qty), side="sell", type="market", time_in_force="day")
    def stop(self, s, qty, px): return self.submit(symbol=s, qty=str(qty), side="sell", type="stop", stop_price=f"{px:.2f}", time_in_force="gtc")

    def prices(self, syms):
        j = self.call("GET", f"/v2/stocks/trades/latest?symbols={','.join(syms)}&feed=iex", base=DATA)["trades"]
        now = pd.Timestamp.now(tz="UTC")
        return {s: float(t["p"]) for s, t in j.items() if now - pd.Timestamp(t["t"]) < pd.Timedelta(minutes=10)}


def tell(msg):
    print("MESSAGE:", msg)
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        import requests
        try: requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json=dict(chat_id=chat, text="[Pullback bot] " + msg), timeout=10)
        except Exception: print("Telegram message failed")


def once(log, msg, key):
    if key in log: print(msg)
    else: log[key] = str(pd.Timestamp.now().date()); tell(msg)


def load():
    if os.path.exists(LOG): return json.load(open(LOG))
    return {"rule": "stop 1.5 daily ranges, sell after a close below the 21 day EMA", "peak": None, "trades": []}


def save(log): json.dump(log, open(LOG, "w"), indent=1)


# ---------------------------------------------------------------- decisions (same functions as the backtest)
def daily(api, now, extra=()):
    from config import CFG
    y = (now - pd.Timedelta(minutes=16)).isoformat(); st = (now.normalize() - pd.Timedelta(days=560)).strftime("%Y-%m-%d")
    D = B.daily_panel(api.bars(sorted(set(CFG.long_universe) | set(extra) | {"QQQ"}), "1Day", st, y))
    q = D["c"]["QQQ"].dropna(); today = now.tz_localize(None).normalize(); idx = q.index[q.index < today].append(pd.DatetimeIndex([today]))
    D = {k: v.drop(columns="QQQ").reindex(idx) for k, v in D.items()}          # today's row is empty: yesterday decides
    ok, lv, adr, ema = B.setups(D, q.reindex(idx)); names = [s for s in CFG.long_universe if s in ok.columns]
    return D, [s for s in names if ok.at[today, s]], {s: {n: lv[n].at[today, s] for n in lv} for s in ok.columns}, adr.loc[today], ema, today


def yahoo(names, day):
    """Today's one-minute bars from Yahoo. Live, and matched the full-market signal 98% of the time (data_source_check.py)."""
    import yfinance as yf
    d = yf.download([s.replace(".", "-") for s in names], start=day.strftime("%Y-%m-%d"), end=(day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    interval="1m", progress=False, auto_adjust=False, group_by="ticker", threads=False); out = []
    for s in names:
        try: x = d[s.replace(".", "-")].dropna(subset=["Close"])
        except KeyError: continue
        out.append(pd.DataFrame(dict(s=s, t=x.index.tz_convert("America/New_York"), o=x.Open.values, h=x.High.values, l=x.Low.values, c=x.Close.values)))
    return pd.concat(out) if out else None


def add_live(b, now, names):
    """Fills the last 15 minutes. A share keeps the delayed data only if Yahoo fails, lags or disagrees with it."""
    try: y = yahoo(names, now)
    except Exception as e: y = None; print("Yahoo failed:", str(e)[:100])
    if y is None: print("Live prices: none, using data 15 minutes old"); return b
    y = y[y.t + pd.Timedelta(minutes=1) <= now]; out, good = [b], []          # finished minutes only
    for s, x in y.groupby("s"):
        m = b[b.s == s]; j = m.merge(x, on="t", suffixes=("", "2"))
        if len(j) < min(5, len(m)) or (len(j) and (j.c2 / j.c - 1).abs().tail(60).median() > .0005) or now - x.t.max() > pd.Timedelta(minutes=6): continue
        out.append(x[x.t > m.t.max()] if len(m) else x); good.append(s)
    print(f"Live prices for {len(good)} of {len(names)} shares" + (f", newest {(now - y.t.max()).total_seconds() / 60:.0f} minutes old" if len(y) else ""))
    return pd.concat(out)


def signals(api, now, names, lv):
    """First dip-and-reclaim of the day per share. Full-market data up to 15 minutes ago, then Yahoo."""
    if not names: return []
    start = now.normalize() + pd.Timedelta(hours=9, minutes=30); end = now - pd.Timedelta(minutes=16)
    if end <= start: return []
    b = add_live(api.bars(names, "1Min", start.isoformat(), end.isoformat()), now, names); out = []
    for s, m in b.groupby("s"):
        m = m.sort_values("t").reset_index(drop=True); e = B.find_entries(m, lv[s], LOOSE)
        if e: out.append((m.t[e[0][0]], s, e[0][1]))
    return [(t, s, n) for t, s, n in sorted(out) if now - t <= pd.Timedelta(minutes=MAX_AGE)]


def size(equity, cash, price, dist):
    return max(0, math.floor(min(equity * RISK / dist, equity * CAP, cash * .995) / price))


# ---------------------------------------------------------------- one check
def close_out(t, px, day, why):
    t.update(status="closed", exit=round(px, 4), exit_day=day, why=why, r=round((px - t["entry"]) / (t["entry"] - t["stop"]), 3))
    tell(f"Sold {t['s']} at ${px:.2f} ({why}). Result {t['r']:+.2f}R, {px / t['entry'] - 1:+.1%}.")


def wait_fill(bk, oid, secs=30):
    for _ in range(secs // 2):
        o = bk.order(oid)
        if o["status"] in ("filled", "canceled", "expired", "rejected"): return o
        time.sleep(2)
    return bk.order(oid)


def ensure_stops(bk, live):
    orders, held = bk.open_orders(), bk.positions()
    for t in live:
        if t["s"] not in held or any(o["symbol"] == t["s"] and o["side"] == "sell" for o in orders): continue
        try: bk.stop(t["s"], int(float(held[t["s"]]["qty"])), t["stop"]); tell(f"Replaced a missing stop on {t['s']} at ${t['stop']:.2f}.")
        except Exception as e: tell(f"{t['s']} has no stop and it could not be placed: {e}")


def check(bk, api, now, log):
    clock = bk.clock()
    if not clock["is_open"]: print("Market closed."); return
    left = (pd.Timestamp(clock["next_close"]) - now).total_seconds() / 60; today = str(now.date())
    acc = bk.account()
    equity, cash = float(acc["equity"]), float(acc["cash"]); log["peak"] = max(log["peak"] or 0, equity); log.setdefault("start", [today, equity])
    held, orders = bk.positions(), bk.open_orders(); live = [t for t in log["trades"] if t["status"] == "open"]

    # 0. put back any trade the log lost, and refuse to share an account with another bot
    foreign = []
    for s in sorted(set(held) - {t["s"] for t in live}):
        o = bk.my_buy(s)
        if not o: foreign.append(s); continue
        e, legs = float(o["filled_avg_price"]), o.get("legs") or []
        t = dict(s=s, status="open", day=str(pd.Timestamp(o["filled_at"]).tz_convert("America/New_York").date()), signal="recovered", ema=None, entry=e,
                 stop=float(legs[0]["stop_price"]) if legs else None, weight=round(e * float(o["filled_qty"]) / equity, 4))
        log["trades"].append(t); live.append(t); tell(f"Recovered {s}, which was missing from the log.")
    for t in live:                              # share splits change the price paid; scale our numbers with it
        k = float(held[t["s"]]["avg_entry_price"]) / t["entry"] if t["s"] in held else 1
        if abs(k - 1) > .1: t["entry"] = round(t["entry"] * k, 4); t["stop"] = t["stop"] and round(t["stop"] * k, 2)

    # 1. trades the broker closed at the stop
    for t in list(live):
        if t["s"] in held: continue
        x = bk.closed_sells(t["s"], t["day"])
        if x: close_out(t, float(x[-1]["filled_avg_price"]), x[-1]["filled_at"][:10], "stop" if x[-1].get("type") == "stop" else "sold")
        else: t["status"] = "missing"; tell(f"{t['s']} is no longer held and no sale was found. Please check Alpaca.")
        live.remove(t)

    D, names, lv, adr, ema, day = daily(api, now, [t["s"] for t in live])
    if D["c"].index[-2] != bk.last_session(day): raise RuntimeError(f"daily prices stop at {D['c'].index[-2].date()}, so nothing was traded")
    for t in live:
        if not t["stop"]: t["stop"] = round(t["entry"] * (1 - STOP_ADR * float(adr[t["s"]])), 2)
    # 2. trend and time exits, decided on the last completed close
    for t in list(live):
        s = t["s"]; c = D["c"][s].iloc[:-1].dropna(); n = int((c.index >= pd.Timestamp(t["day"])).sum())
        if n == 0: continue
        why = "close below the 21 day average" if c.iloc[-1] < ema[21][s].loc[c.index[-1]] else "30 days" if n > HOLD else None
        if not why: continue
        for o in orders:
            if o["symbol"] == s and o["side"] == "sell": bk.cancel(o["id"])
        time.sleep(2); qty = int(float(held[s]["qty"]))
        try:
            o = wait_fill(bk, bk.sell(s, qty)["id"])
            if o["status"] != "filled": raise RuntimeError(f"sale is {o['status']}")
            close_out(t, float(o["filled_avg_price"]), today, why); live.remove(t)
        except Exception as e: tell(f"Could not sell {s}: {e}. The next check puts its stop back or finishes the sale.")

    ensure_stops(bk, live)                      # 3. every open trade must have a live stop at the broker

    # 4. new trades
    dd = 1 - equity / log["peak"]; used = {t["s"] for t in log["trades"] if t["status"] != "closed" or t["day"] == today or t.get("exit_day") == today} | set(held)
    print(f"{len(live)} open, {len(names)} shares set up today, account {dd:.1%} below its peak")
    if dd >= PAUSE_DD: once(log, f"New trades paused: account is {dd:.0%} below its peak.", "paused"); return
    if foreign: once(log, f"No new trades: this account also holds {', '.join(foreign)}, which this bot did not buy. It needs its own paper account.", "paused"); return
    log.pop("paused", None)
    if left < 10: return
    sig = [x for x in signals(api, now, [s for s in names if s not in used], lv)]; px = bk.prices([s for _, s, _ in sig]) if sig else {}
    print("Signals:", ", ".join(f"{s} {t:%H:%M}" for t, s, _ in sig) or "none")
    cash = float(bk.account()["cash"])
    for t0, s, n in sig:
        if len(live) >= MAX_POS: print("All 8 slots are full."); break
        if s not in px or not np.isfinite(adr[s]): continue
        dist = STOP_ADR * float(adr[s]); q = size(equity, cash, px[s], dist)
        if q < 1: continue
        try:
            o = wait_fill(bk, bk.buy(s, q, px[s] * (1 - dist), f"pullback-{today}-{s}")["id"])
            if o["status"] != "filled": bk.cancel(o["id"]); time.sleep(2); o = bk.order(o["id"])
        except Exception as e: tell(f"Buy of {s} failed: {str(e)[:160]}"); continue
        if float(o.get("filled_qty") or 0) == 0: print(f"{s}: not filled ({o['status']})"); continue
        e = float(o["filled_avg_price"]); fq = float(o["filled_qty"]); cash -= e * fq
        t = dict(s=s, status="open", day=today, signal=f"{t0:%H:%M}", ema=n, entry=e, stop=round(px[s] * (1 - dist), 2), weight=round(e * fq / equity, 4))
        log["trades"].append(t); live.append(t); save(log)
        if o["status"] != "filled": ensure_stops(bk, [t])          # a part-filled buy gets no attached stop
        tell(f"Bought {s} at ${e:.2f}, {t['weight']:.0%} of the account. Stop ${t['stop']:.2f}.")


def summary(log):
    c = [t for t in log["trades"] if t["status"] == "closed"]; o = [t["s"] for t in log["trades"] if t["status"] == "open"]
    if not c: return f"No closed trades yet. Open: {', '.join(o) or 'none'}."
    r = np.array([t["r"] for t in c]); se = r.std(ddof=1) / len(r) ** .5 if len(r) > 1 else float("nan")
    return (f"{len(c)} of about 100 trades closed. Average {r.mean():+.2f}R (backtest +0.19R), likely range {r.mean() - 2 * se:+.2f}R to {r.mean() + 2 * se:+.2f}R. "
            f"Won {np.mean(r > 0):.0%} (backtest 33%). Worst {r.min():+.1f}R. Open: {', '.join(o) or 'none'}.")


def versus_holding(log, close, equity):
    """Is the bot beating simply holding the same shares? close: daily closes of the 66, up to today."""
    w = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod(); at = lambda d: w[w.index <= pd.Timestamp(d)].iloc[-1]
    msg = ""
    if log.get("start"):
        d, e0 = log["start"]; msg = f" Since {d} the account has made {equity / e0 - 1:+.1%}; holding the same 66 shares made {w.iloc[-1] / at(d) - 1:+.1%}."
    x = [t["exit"] / t["entry"] - 1 - (at(t["exit_day"]) / at(t["day"]) - 1) for t in log["trades"] if t["status"] == "closed"]
    if x: msg += f" Closed trades beat holding those shares over the same days by {np.mean(x):+.2%} each on average."
    return msg


def compare(bk, api, log, now):
    from config import CFG
    try:
        d = api.bars(CFG.long_universe, "1Day", (pd.Timestamp((log.get("start") or [str(now.date())])[0]) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"), (now - pd.Timedelta(minutes=16)).isoformat())
        return versus_holding(log, B.daily_panel(d)["c"], float(bk.account()["equity"]))
    except Exception as e: print("Comparison not available:", str(e)[:120]); return ""


def main():
    a = argparse.ArgumentParser(); a.add_argument("--dry-run", action="store_true"); a.add_argument("--summary", action="store_true"); a.add_argument("--connect", action="store_true"); a = a.parse_args()
    log = load()
    now = pd.Timestamp.now(tz="America/New_York")
    if a.dry_run:
        api = B.Alpaca(); D, names, lv, adr, ema, day = daily(api, now); print(f"Last completed day {D['c'].index[-2].date()}. {len(names)} shares set up: {', '.join(names) or 'none'}")
        for t, s, n in signals(api, now, names, lv): print(f"Would buy {s}: reclaimed its {n} day average at {t:%H:%M} New York, stop {STOP_ADR * adr[s]:.1%} below, about {min(RISK / (STOP_ADR * adr[s]), CAP):.0%} of the account")
        print("Dry run: no account was read and no order was sent."); return
    key, sec = os.environ.get("PULLBACK_ALPACA_KEY"), os.environ.get("PULLBACK_ALPACA_SECRET")
    if not key or not sec: print("Not set up yet: add PULLBACK_ALPACA_KEY and PULLBACK_ALPACA_SECRET in the repo's secrets."); return
    key, sec = key.strip(), sec.strip(); os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"] = key, sec
    if a.connect:                               # read only: do the keys work, and is it the right account?
        bk = Broker(key.strip(), sec.strip()); acc = bk.account(); print(f"Connected to paper account ending {acc['account_number'][-4:]}: equity ${float(acc['equity']):,.0f}, {len(bk.positions())} positions, {len(bk.open_orders())} open orders, blocked: {acc['trading_blocked']}")
        now = pd.Timestamp.now(tz="America/New_York"); d = B.Alpaca().bars(["QQQ"], "1Day", (now - pd.Timedelta(days=10)).isoformat(), (now - pd.Timedelta(minutes=20)).isoformat()); print(f"Price data works, newest day {d.t.max().date()}. No orders sent."); return
    if a.summary: tell(summary(log) + compare(Broker(key, sec), B.Alpaca(), log, now)); return
    n0 = sum(t["status"] == "closed" for t in log["trades"])
    try: check(Broker(key, sec), B.Alpaca(), now, log)
    except Exception as e: tell(f"Check failed: {type(e).__name__}: {str(e)[:200]}"); raise
    finally: save(log)
    n1 = sum(t["status"] == "closed" for t in log["trades"])
    if n1 // 25 > n0 // 25: tell(summary(log) + compare(Broker(key, sec), B.Alpaca(), log, now))


if __name__ == "__main__":
    main()
