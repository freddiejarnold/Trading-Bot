"""Checks stops.py against a pretend broker. No internet or keys needed."""
from types import SimpleNamespace as N
import stops; stops.time.sleep = lambda *_: None


class Api:
    def __init__(self, price, side="long", open_=(), fail=False):
        long = side == "long"; self.p = N(symbol="X", side=side, qty="10" if long else "-10", current_price=str(price), avg_entry_price="100"); self.o = list(open_); self.sent = []; self.fail = fail; self.gone = []
        legs = [N(type="limit", limit_price="115" if long else "85", stop_price=None, status="expired", time_in_force="day"), N(type="stop", limit_price=None, stop_price="90" if long else "110", status="canceled", time_in_force="day")]
        self.hist = [N(side="buy" if long else "sell", filled_qty="10", legs=legs, filled_at="2026-10-01")]
    def list_positions(self): return [self.p]
    def list_orders(self, status, **k): return self.o if status == "open" else self.hist
    def cancel_order(self, i): self.gone.append(i)
    def submit_order(self, **k):
        if self.fail: raise RuntimeError("rejected")
        self.sent.append(k)


leg = lambda q: N(id=1, symbol="X", side="sell", qty=q, stop_price="90", type="stop", status="held", legs=None)
def run(*a, apply=True, **k): x = Api(*a, **k); return stops.check_stops(apply, x)[0]["state"], x
s, x = run(100); assert s == "stop put back" and x.sent[0]["order_class"] == "oco" and x.sent[0]["time_in_force"] == "gtc" and x.sent[0]["side"] == "sell" and x.sent[0]["stop_loss"]["stop_price"] == "90.00"
s, x = run(100, side="short"); assert s == "stop put back" and x.sent[0]["side"] == "buy" and x.sent[0]["stop_loss"]["stop_price"] == "110.00"
s, x = run(120); assert s == "stop put back" and x.sent[0]["type"] == "stop" and x.sent[0]["stop_price"] == "90.00"
s, x = run(80); assert "past the original stop" in s and not x.sent
s, x = run(120, side="short"); assert "past the original stop" in s and not x.sent
parent = N(id=2, symbol="X", side="sell", qty="10", stop_price=None, type="limit", status="new", legs=[leg("10")])
s, x = run(100, open_=[parent]); assert s == "protected" and not x.sent and not x.gone
s, x = run(100, open_=[leg("4")]); assert s == "stop put back" and x.gone == [1] and x.sent[0]["qty"] == 10
s, x = run(100, apply=False); assert "can be put back" in s and not x.sent
s, x = run(100, fail=True); assert s.startswith("FAILED")
x = Api(100); x.hist[0].legs[0].status, x.hist[0].legs[1].status = "new", "held"; [setattr(l, "qty", "10") for l in x.hist[0].legs]; x.o = [N(id=3, symbol="X", side="sell", qty="10", stop_price=None, type="limit", status="new", legs=None)]
assert stops.check_stops(True, x)[0]["state"] == "protected" and not x.sent and not x.gone      # a fresh trade's attached stop is recognised
print("Stop tests passed")
