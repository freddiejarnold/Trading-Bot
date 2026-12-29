"""
stops.py - makes sure every open position has a live stop at the broker.

Entries used to be sent as day orders, so their attached stop and target lapsed at the close.
They are now good till cancelled. This check runs before every weekday scan and puts back any
stop that is missing, at the level set when the trade was opened. It never picks a new level.

  python stops.py            report only, changes nothing
"""
import json, os, time
from config import CFG


def _api():
    import alpaca_trade_api as tradeapi
    return tradeapi.REST(CFG.alpaca_key or os.environ.get("ALPACA_API_KEY", ""), CFG.alpaca_secret or os.environ.get("ALPACA_SECRET_KEY", ""),
                         os.environ.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"))


def _f(x): return float(x) if x not in (None, "") else None


def _flat(orders):
    out = []
    for o in orders: out += [o] + list(getattr(o, "legs", None) or [])
    return out


def original_levels(api, ticker, side):
    """Stop, target and date from the newest filled entry order, falling back to the trade log."""
    entry = "buy" if side == "long" else "sell"
    for o in api.list_orders(status="all", symbols=[ticker], limit=200, nested=True, direction="desc"):
        legs = getattr(o, "legs", None) or []
        if o.side != entry or not _f(o.filled_qty) or not legs: continue
        stop = next((_f(l.stop_price) for l in legs if _f(l.stop_price)), None)
        tp = next((_f(l.limit_price) for l in legs if l.type == "limit"), None)
        if stop: return stop, tp, str(o.filled_at)[:10], [f"{l.type} {l.time_in_force} {l.status}" for l in legs]
    try: log = json.load(open("trade_log.json"))["trades"]
    except Exception: log = []
    for t in reversed(log):
        if t.get("ticker") == ticker and t.get("status") == "open" and t.get("side") == side and t.get("stop"):
            return float(t["stop"]), _f(t.get("take_profit")), t.get("entry_date"), ["from the trade log"]
    return None, None, None, []


def attached(api, ticker, side):
    """Shares covered by stops still attached to entry orders. Alpaca marks these "held" and leaves them off the open list."""
    n = 0
    for o in api.list_orders(status="all", symbols=[ticker], limit=200, nested=True, direction="desc"):
        if o.side == ("buy" if side == "long" else "sell") and _f(o.filled_qty):
            n += sum(int(float(l.qty)) for l in getattr(o, "legs", None) or [] if _f(l.stop_price) and l.status in ("held", "new", "accepted"))
    return n


def check_stops(apply=False, api=None):
    """Returns one row per position. With apply=True, puts back missing stops."""
    api = api or _api(); rows = []
    orders = _flat(api.list_orders(status="open", limit=500, nested=True))
    for p in api.list_positions():
        side = p.side; exit_side = "sell" if side == "long" else "buy"; qty = abs(int(float(p.qty))); price = float(p.current_price)
        mine = [o for o in orders if o.symbol == p.symbol and o.side == exit_side and o.status not in ("canceled", "expired", "filled", "rejected", "replaced")]
        covered = sum(int(float(o.qty)) for o in mine if _f(o.stop_price)); row = dict(ticker=p.symbol, side=side, qty=qty, entry=float(p.avg_entry_price), price=price)
        rows.append(row)
        if covered < qty: covered = max(covered, attached(api, p.symbol, side))
        if covered >= qty: row["state"] = "protected"; continue
        if any(o.type == "market" for o in mine): row["state"] = "closing"; continue
        stop, tp, day, legs = original_levels(api, p.symbol, side); row.update(stop=stop, target=tp, opened=day, old_orders=legs, covered=covered)
        if stop is None: row["state"] = "NO STOP, original level unknown"; continue
        s = 1 if side == "long" else -1
        if s * (price - stop) <= 0: row["state"] = "NO STOP, price already past the original stop"; continue
        past = tp is not None and s * (price - tp) >= 0
        row["state"] = "NO STOP, price already past the target" if past else "NO STOP, can be put back"
        if not apply: continue
        try:
            for o in mine: api.cancel_order(o.id)
            if mine: time.sleep(2)
            if tp is None or past: api.submit_order(symbol=p.symbol, qty=qty, side=exit_side, type="stop", time_in_force="gtc", stop_price=f"{stop:.2f}")
            else: api.submit_order(symbol=p.symbol, qty=qty, side=exit_side, type="limit", time_in_force="gtc", order_class="oco",
                                   take_profit={"limit_price": f"{tp:.2f}"}, stop_loss={"stop_price": f"{stop:.2f}"})
            row["state"] = "stop put back"
        except Exception as e: row["state"] = f"FAILED to put the stop back: {str(e)[:120]}"
    return rows


def show(rows):
    for r in rows: print("  " + ", ".join(f"{k}={v}" for k, v in r.items()))
    if not rows: print("  no open positions")


if __name__ == "__main__":
    print("Stop check, report only:"); show(check_stops())
