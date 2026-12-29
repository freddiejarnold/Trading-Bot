"""Checks the exit rules against a pretend broker. No internet or keys needed."""
import datetime as dt, json, os, tempfile, sys, types
from types import SimpleNamespace as N
import pandas as pd
import exit_scan as E, screener as S
from config import CFG
import pullback_bot as P

TODAY = dt.date.today(); MSG = []; E._send = MSG.append; os.chdir(tempfile.mkdtemp())
ago = lambda n: TODAY - dt.timedelta(days=n)
O = lambda side, q, d, h=14: N(side=side, filled_qty=str(q), filled_at=pd.Timestamp(f"{d} {h}:00", tz="UTC"))


class Api:
    orders = {}
    def list_orders(self, symbols, **k):
        if self.orders.get(symbols[0]) == "down": raise RuntimeError("Alpaca is down")
        return self.orders.get(symbols[0], [])
    def get_calendar(self, start, end): return [N(date=d) for d in pd.bdate_range(start, end)]


api = Api(); E._get_alpaca = lambda: api
def run(positions, ranks, orders, fetched=None, refuse=(), **k):
    api.orders = orders; closed = []; MSG.clear(); every = CFG.long_universe + CFG.short_universe
    E.get_open_positions = lambda: {t: N(qty=str(q), unrealized_pl="1", unrealized_plpc="0.01") for t, q in positions.items()}
    def rank(): S.FETCHED.clear(); S.FETCHED.update(every if fetched is None else fetched); return {t: dict(rank_pct=r) for t, r in ranks.items()}
    S.rank_universe = rank
    def close(t, reason): 
        if t in refuse: return dict(closed=False, reason="no")
        closed.append((t, reason)); return dict(closed=True)
    E.close_position = close; return closed, E.run_exit_scan(**k)


old = {"NVDA": [O("buy", 10, ago(5))]}
c, _ = run({"NVDA": 10}, {"NVDA": .33}, old, weekly=False); assert not c and not MSG                       # in the top third: hold, stay quiet
c, _ = run({"NVDA": 10}, {"NVDA": .34}, old); assert "top third" in c[0][1]                                  # just outside: close
c, _ = run({"NVDA": 10}, {}, old); assert "quality" in c[0][1]                                               # fails the filters: close
c, _ = run({"NVDA": 10}, {"NVDA": .9}, {"NVDA": [O("buy", 10, TODAY)]}); assert not c                        # bought today: hold
c, _ = run({"NVDA": 10}, {}, old, fetched=[t for t in CFG.long_universe + CFG.short_universe if t != "NVDA"]); assert not c   # no price for it: hold
c, r = run({"NVDA": 10}, {}, old, fetched=["NVDA"]); assert not c and "error" in r                           # most prices missing: touch nothing
c, _ = run({"NVDA": 10}, {"NVDA": .1}, {"NVDA": [O("buy", 10, ago(40))]}); assert "max 15" in c[0][1]         # too long
c, _ = run({"NVDA": 10}, {"NVDA": .1}, {"NVDA": [O("buy", 5, ago(2)), O("buy", 5, ago(40))]}); assert "max 15" in c[0][1]     # an add-on does not restart the clock
c, _ = run({"NVDA": 10}, {"NVDA": .1}, {"NVDA": [O("buy", 10, ago(3)), O("sell", 7, ago(9)), O("buy", 7, ago(60))]}); assert not c   # an earlier closed trade does not count
c, _ = run({"T": -10}, {"T": .1}, {"T": [O("sell", 10, ago(40)), O("buy", 3, ago(50)), O("sell", 3, ago(55))]}); assert "max 15" in c[0][1]   # shorts
json.dump({"trades": [dict(ticker="NVDA", status="open", entry_date=str(ago(40)))]}, open("trade_log.json", "w"))
c, _ = run({"NVDA": 10}, {"NVDA": .1}, {"NVDA": "down"}); assert "max 15" in c[0][1]                         # orders unavailable: fall back to the log
c, r = run({"NVDA": 10}, {"NVDA": .9}, old, refuse=["NVDA"]); assert not r["exits"] and "error" in r and "Could not close" in MSG[0]
c, _ = run({"NVDA": 10}, {"NVDA": .9}, old, dry_run=True); assert not c
print("Exit rules passed")

L = [dict(ticker=t, primary_score=x) for t, x in zip("ABCDEFGHIJ", [5, 9, 1, 7, 3, 2, 8, 4, 6, 0])]; r = {c["ticker"]: c["rank_pct"] for c in S._rank_side(L, "long")}
assert r["B"] == .1 and r["J"] == 1 and sum(x <= CFG.exit_rank_pct for x in r.values()) == 3; print("Ranking passed: best share is top 10%, three of ten are in the top third")

import logger as G
trade = dict(ticker="ARM", status="open", entry=261., shares=49, stop=243., side="long", created_at="2026-10-12T13:46:47.04")
fake = types.ModuleType("alpaca_trade_api"); sys.modules["alpaca_trade_api"] = fake
def log_test(when): G._save({"trades": [dict(trade)], "regime": []}); fake.REST = lambda *a: N(list_orders=lambda **k: [N(side="sell", symbol="ARM", filled_avg_price="258.7", type="market", filled_at=pd.Timestamp(when, tz="UTC"))]); G.check_and_close_positions(); return G._load()["trades"][0]["status"]
assert log_test("2026-10-12 13:45:10") == "open" and log_test("2026-10-13 15:00:00") == "closed"; print("Trade log passed: an older sale no longer closes a newer trade")

days = pd.bdate_range("2026-12-28", periods=5); c = pd.DataFrame({"A": [100, 110, 110, 110, 121.], "B": [100, 100, 100, 100, 100.]}, days)
m = P.versus_holding(dict(start=[str(days[0].date()), 1e5], trades=[dict(status="closed", entry=100, exit=110, day=str(days[1].date()), exit_day=str(days[4].date()))]), c, 103000)
print("Comparison:", m); assert "+3.0%" in m and "+10.3%" in m and "+5.00%" in m
