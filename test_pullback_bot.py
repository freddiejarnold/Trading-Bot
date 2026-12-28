"""Runs pullback_bot.py against a simulated market and broker, no internet or keys needed.
Compares its trades with the backtest's and tries the awkward cases."""
import os, tempfile
import numpy as np
import pandas as pd
import config, pullback_bot as P, intraday_pullback_backtest as B, intraday_pullback_wide as W

NY = "America/New_York"; P.time.sleep = lambda *_: None; MSG = []; P.tell = MSG.append


class Market:
    def __init__(self, T=420, N=12, seed=5):
        D, fr = B.fake(True, T=T, N=N, seed=seed); self.D, self.fr, self.c = D, fr, {}; self.days = D["c"].index
        self.q = pd.Series(np.linspace(100, 200, T), self.days); self.now = None
    def mins(self, d, s):
        if (d, s) not in self.c: self.c[(d, s)] = self.fr(d, s)
        return self.c[(d, s)]
    def at(self, s, when): m = self.mins(when.tz_localize(None).normalize(), s); return m[m.t >= when.floor("min")].iloc[0]
    def bars(self, syms, tf, a, b):
        a, b = [pd.Timestamp(x) if pd.Timestamp(x).tzinfo else pd.Timestamp(x, tz=NY) for x in (a, b)]; assert b <= self.now - pd.Timedelta(minutes=15), "asked for data too recent for a free account"
        if tf == "1Day":
            out = []
            for s in syms:
                X = {k: (self.q if s == "QQQ" else self.D[k][s]) for k in "ohlc"}; f = pd.DataFrame(X); f = f[(f.index >= a.tz_localize(None)) & (f.index <= b.tz_localize(None).normalize())]
                out.append(f.assign(s=s, t=f.index.tz_localize(NY)).reset_index(drop=True))
            return pd.concat(out)            # includes a part-finished bar for today, as the real feed does
        f = [self.mins(a.tz_localize(None).normalize(), s).assign(s=s) for s in syms]; f = pd.concat(f); return f[(f.t >= a) & (f.t <= b)]


def use_yahoo(mk, kind="good"):
    def f(names, now):
        if kind == "down": raise RuntimeError("Yahoo is down")
        b = pd.concat([mk.mins(now.tz_localize(None).normalize(), s).assign(s=s) for s in names]); b = b[b.t <= now].copy()     # includes the unfinished minute
        b.loc[b.t == now.floor("min"), ["o", "h", "l", "c"]] *= 1.5                                                               # which must be ignored
        if kind == "wrong": b[["o", "h", "l", "c"]] *= .99
        if kind == "late": b = b[b.t < now - pd.Timedelta(minutes=10)]
        return b
    P.yahoo = f


class Broker:
    def __init__(self, mk): self.m, self.cashv, self.pos, self.o, self.n = mk, 1e5, {}, [], 0
    def clock(self): d = self.m.now.normalize(); return dict(is_open=True, next_close=(d + pd.Timedelta(hours=16)).isoformat())
    def last_session(self, day): return self.m.days[self.m.days < day][-1]
    def account(self): return dict(equity=self.cashv + sum(p["qty"] * self.m.at(s, self.m.now).o for s, p in self.pos.items()), cash=self.cashv)
    def positions(self): return {s: dict(p) for s, p in self.pos.items()}
    def open_orders(self): return [o for o in self.o if o["status"] in ("new", "held")]
    def order(self, i): return self.o[i]
    def closed_sells(self, s, after): return [o for o in self.o if o["symbol"] == s and o["side"] == "sell" and o["status"] == "filled" and o["filled_at"][:10] >= after]
    def my_buy(self, s): return next((o for o in self.o[::-1] if o["symbol"] == s and o["side"] == "buy" and o["status"] == "filled"), None)
    def cancel(self, i): self.o[i].update(status="canceled")
    def add(self, **o): o.update(id=len(self.o), status=o.get("status", "new")); self.o.append(o); return o
    def fill(self, o, px, when):
        q = o["qty"]; s = o["symbol"]; o.update(status="filled", filled_avg_price=px, filled_qty=q, filled_at=when.tz_convert("UTC").isoformat())
        if o["side"] == "buy": assert s not in self.pos; self.cashv -= q * px; self.pos[s] = dict(qty=q, avg_entry_price=px); assert self.cashv >= -1, "borrowed money"
        else: assert self.pos[s]["qty"] == q; self.cashv += q * px; del self.pos[s]
    def buy(self, s, q, stop, cid):
        assert cid not in [o.get("client_order_id") for o in self.o], "duplicate order"
        o = self.add(symbol=s, side="buy", qty=q, type="market", client_order_id=cid); self.fill(o, self.m.at(s, self.m.now + pd.Timedelta(minutes=1)).o, self.m.now)
        o["legs"] = [self.stop(s, q, stop)]; return o
    def sell(self, s, q):
        assert not [o for o in self.open_orders() if o["symbol"] == s and o["side"] == "sell"], "shares still tied up by the stop"
        o = self.add(symbol=s, side="sell", qty=q, type="market"); self.fill(o, self.m.at(s, self.m.now).o, self.m.now); return o
    def stop(self, s, q, px): return self.add(symbol=s, side="sell", qty=q, type="stop", stop_price=round(px, 2))
    def prices(self, syms): return {s: float(self.m.at(s, self.m.now).o) for s in syms}
    def run_to(self, a, b):                                       # stops that trigger between two checks
        for o in self.open_orders():
            if o["type"] != "stop": continue
            m = self.m.mins(a.tz_localize(None).normalize(), o["symbol"]); w = m[(m.t > a) & (m.t <= b) & (m.l <= o["stop_price"])]
            if len(w): self.fill(o, min(o["stop_price"], w.o.iloc[0]), w.t.iloc[0])


def times(d): z = d.tz_localize(NY); return [z + pd.Timedelta(minutes=x) for h in range(9, 16) for x in (h * 60 + 2, h * 60 + 17, h * 60 + 32, h * 60 + 47) if 575 < x < 958]


def simulate(mk, first, hook=None):
    bk, log = Broker(mk), {"peak": None, "trades": []}
    for d in mk.days[first:]:
        prev = d.tz_localize(NY) + pd.Timedelta(hours=9, minutes=29)
        for i, now in enumerate(times(d)):
            mk.now = now; bk.run_to(prev, now); prev = now
            if hook: hook(bk, log, d, i)
            P.check(bk, mk, now, log); live = [t["s"] for t in log["trades"] if t["status"] == "open"]
            assert set(live) == set(bk.pos) and len(live) <= P.MAX_POS
            for s in live: assert sum(o["symbol"] == s and o["side"] == "sell" for o in bk.open_orders()) == 1, f"{s} does not have exactly one stop"
        bk.run_to(prev, d.tz_localize(NY) + pd.Timedelta(hours=16))
    return bk, log


def main():
    os.chdir(tempfile.mkdtemp()); mk = Market(); use_yahoo(mk); config.CFG.long_universe = list(mk.D["c"].columns); first = 330
    ok, lv, adr, ema = B.setups(mk.D, mk.q); mins = {(d, s): mk.mins(d, s) for d, s in B.candidates(mk.D, ok, lv) if d >= mk.days[first]}
    old = P.MAX_POS; P.MAX_POS = 99; cap = P.CAP; P.CAP = .05                # lift the slot limit so every signal can be compared
    bt = W.trades(mk.D, ema, adr, lv, mins, 1.5, "trend"); bk, log = simulate(mk, first); P.MAX_POS, P.CAP = old, cap
    a = {(r.s, str(r.day.date())): r for r in bt.itertuples()}; b = {(t["s"], t["day"]): t for t in log["trades"]}; both = [k for k in a if k in b]
    same = [k for k in both if b[k]["status"] == "closed" and a[k].why != "open"]; exact = [k for k in same if str(a[k].exit_day.date()) == b[k]["exit_day"]]
    gap = np.mean([abs(b[k]["entry"] / a[k].entry - 1) for k in both])
    print(f"Backtest {len(a)} trades, bot {len(b)}, on the same share and day {len(both)}; same exit day {len(exact)}/{len(same)}; entry price differs by {gap:.2%} on average")
    assert len(both) >= .85 * len(a) and len(exact) >= .9 * len(same), ([k for k in a if k not in b][:5], [k for k in same if k not in exact][:5])
    d = mk.days[first + 5]; now = times(d)[8]; mk.now = now; nm = list(mk.D["c"].columns); L = {s: {9: np.nan, 21: np.nan} for s in nm}; base = mk.bars(nm, "1Min", (now - pd.Timedelta(hours=1)).isoformat(), (now - pd.Timedelta(minutes=16)).isoformat())
    for kind in ("good", "down", "wrong", "late"):
        use_yahoo(mk, kind); x = P.add_live(base, now, nm); age = (now - x.t.max()).total_seconds() / 60; assert (age <= 2) == (kind == "good") and x.c.max() < 1.4 * base.c.max(), kind
    print("Yahoo working: prices under 2 minutes old. Yahoo down, wrong or late: falls back to the delayed prices"); use_yahoo(mk, "down")
    simulate(mk, first); use_yahoo(mk); print("Normal limits: never over 8 positions, never borrowed, one stop per position at every check")

    lost = []
    def chaos(bk, log, d, i):                                    # lose stops, lose log entries, split a share
        if i == 3 and bk.pos:
            s = sorted(bk.pos)[0]; k = len(lost) % 2; lost.append(k)
            if k == 0: [bk.cancel(o["id"]) for o in bk.open_orders() if o["symbol"] == s]
            else: log["trades"] = [t for t in log["trades"] if not (t["s"] == s and t["status"] == "open")]
    MSG.clear(); simulate(mk, first, chaos); print(f"Lost stops and log entries put back: {sum('Replaced' in m for m in MSG)} stops, {sum('Recovered' in m for m in MSG)} trades, from {len(lost)} faults")
    assert sum("Replaced" in m for m in MSG) + sum("Recovered" in m for m in MSG) >= len(lost)

    d = mk.days[first + 5]; mk.now = times(d)[4]; bk = Broker(mk); bk.pos["S0"] = dict(qty=5, avg_entry_price=100.); log = {"peak": None, "trades": []}; MSG.clear()
    P.check(bk, mk, mk.now, log); P.check(bk, mk, mk.now, log); assert not bk.o and len(MSG) == 1; print("Another bot's shares in the account: no orders, one warning")
    bk = Broker(mk); log = {"peak": 2e5, "trades": []}; MSG.clear(); P.check(bk, mk, mk.now, log); P.check(bk, mk, mk.now, log); assert not bk.o and len(MSG) == 1; print("Large drawdown: no orders, one warning")
    mk2 = mk.bars; mk.bars = lambda sy, tf, a, b: (lambda f: f[f.t < pd.Timestamp(d - pd.Timedelta(days=4), tz=NY)] if tf == "1Day" else f)(mk2(sy, tf, a, b))
    try: P.check(Broker(mk), mk, mk.now, {"peak": None, "trades": []}); raise SystemExit("stale prices were used")
    except RuntimeError as e: print("Old daily prices: refused to trade")
    print("ALL TESTS PASSED")


if __name__ == "__main__": main()
