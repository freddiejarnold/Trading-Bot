"""
exit_scan.py — closes positions whose reason for being held has gone.

Runs once a day, in the first scan after the US market opens, and again on Sunday as a summary.
For each open position:
  1. Closed if it has left the top third of its ranking, or no longer passes the quality filters
     (not on the day it was bought)
  2. Closed if held for more than hold_days_max (15) trading days

The ranking is the same one the entry scan uses. Stops and targets sit with the broker all the time.
Nothing is closed because of missing data.
"""

import asyncio
import datetime
import json
import os
from pathlib import Path

import httpx

from config import CFG
import screener
from executor import get_open_positions, close_position, _get_alpaca


# ── Telegram (same pattern as run_scan.py) ────────────────────────────────────

async def _send_async(msg: str):
    token   = CFG.telegram_token   or os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = CFG.telegram_chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")
    token_preview   = f"{token[:6]}…{token[-4:]}" if len(token) > 10 else repr(token)
    chat_id_preview = repr(chat_id) if not chat_id else chat_id
    if not token or not chat_id:
        print(f"[Telegram SKIPPED] token={token_preview} chat_id={chat_id_preview}")
        print(f"[Telegram] {msg}")
        return
    print(f"[Telegram] Sending… token={token_preview} chat_id={chat_id_preview}")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    async with httpx.AsyncClient() as client:
        try:
            # HTML parse mode — safe as long as dynamic text is escaped with _h()
            r = await client.post(url, json={
                "chat_id":    chat_id,
                "text":       msg,
                "parse_mode": "HTML",
            }, timeout=10)
            print(f"[Telegram] Response: {r.status_code} {r.text[:200]}")
        except Exception as e:
            print(f"[Telegram] Error: {e}")


def _send(msg: str):
    asyncio.run(_send_async(msg))


# ── Trade log helpers ─────────────────────────────────────────────────────────

_TRADE_LOG_PATH = "trade_log.json"


def _load_trade_log() -> list:
    path = Path(_TRADE_LOG_PATH)
    if not path.exists():
        return []
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return []
    # logger.py stores {"trades": [...], "regime": [...]}; older logs were a plain list
    trades = data.get("trades", []) if isinstance(data, dict) else data
    return [t for t in trades if isinstance(t, dict)]


def _log_entry_date(ticker: str, trade_log: list) -> datetime.date | None:
    """Earliest open entry in the trade log. Only a fallback: the log has lost trades before."""
    dates = []
    for t in trade_log:
        if t.get("ticker") == ticker and t.get("status") == "open":
            ts = t.get("entry_date") or t.get("entry_time") or t.get("timestamp") or t.get("date")
            try:
                dates.append(datetime.date.fromisoformat(str(ts)[:10]))
            except Exception:
                pass
    return min(dates) if dates else None


def _entry_date(api, ticker: str, qty: float, trade_log: list) -> datetime.date | None:
    """
    The day the current position was opened, from Alpaca's own orders: walk back from the shares
    held now until the holding was zero. Add-ons do not restart the clock.
    """
    try:
        orders = api.list_orders(status="closed", symbols=[ticker], limit=500, nested=False, direction="desc")
        fills = [o for o in orders if o.filled_at and float(o.filled_qty or 0) > 0]
        fills.sort(key=lambda o: str(o.filled_at), reverse=True)
        left = float(qty)
        for o in fills:
            left -= float(o.filled_qty) * (1 if o.side == "buy" else -1)
            if abs(left) < 1e-6 or left * float(qty) < 0:
                return datetime.date.fromisoformat(str(o.filled_at)[:10])
        print(f"  {ticker}: orders do not add up to the position, using the trade log")
    except Exception as e:
        print(f"  {ticker}: could not read orders ({e}), using the trade log")
    return _log_entry_date(ticker, trade_log)


def _trading_days_held(api, entry_date: datetime.date | None) -> int | None:
    """Trading days since the entry day, from Alpaca's calendar. None if the entry date is unknown."""
    if entry_date is None:
        return None
    today = datetime.date.today()
    if entry_date >= today:
        return 0
    try:
        return sum(1 for d in api.get_calendar(start=str(entry_date), end=str(today)) if str(d.date)[:10] > str(entry_date))
    except Exception:
        return sum((entry_date + datetime.timedelta(days=i)).weekday() < 5 for i in range(1, (today - entry_date).days + 1))


# ── Main exit scan ────────────────────────────────────────────────────────────

def run_exit_scan(dry_run: bool = False, weekly: bool = True) -> dict:
    """
    Score the full universe, then close any position whose momentum has faded
    or whose holding period has exceeded the hard cap.

    Parameters
    ----------
    dry_run : bool
        If True, print what would be closed without sending any orders.
    weekly : bool
        If True, send a message even when nothing is closed.

    Returns
    -------
    dict with keys 'exits' (list) and 'held' (list of tickers).
    """
    print("\n" + "=" * 60)
    print(f"EXIT SCAN {'(DRY RUN) ' if dry_run else ''}| {datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC")
    print("=" * 60)

    # ── Config ────────────────────────────────────────────────────────────────
    exit_threshold = CFG.exit_rank_pct       # leave once outside the top third
    hold_days_max  = getattr(CFG, "hold_days_max", 15)

    # ── Fetch open positions ──────────────────────────────────────────────────
    open_positions = get_open_positions()     # {ticker: alpaca_position_obj}
    if not open_positions:
        print("No open positions — nothing to check.")
        if weekly:
            _send("✅ Exit check: no open positions.")
        return {"exits": [], "held": []}

    open_tickers = list(open_positions.keys())
    print(f"Open positions: {open_tickers}")

    # ── Score full universe ───────────────────────────────────────────────────
    try:
        scores = screener.rank_universe()   # {ticker: {rank_pct, ...}}, 0 = best
        wanted = len(CFG.long_universe) + len(CFG.short_universe)
        if len(screener.FETCHED) < 0.8 * wanted:
            raise RuntimeError(f"prices for only {len(screener.FETCHED)} of {wanted} shares")
    except Exception as e:
        print(f"ERROR ranking universe: {e}")
        _send(f"⚠️ Exit scan: ranking failed — {e}\nPositions NOT changed.")
        return {"exits": [], "held": open_tickers, "error": str(e)}

    trade_log = _load_trade_log()
    api = _get_alpaca()
    exits = []
    held  = []
    failed = []

    for ticker, pos in open_positions.items():
        score_data = scores.get(ticker)
        exit_reason = None

        qty       = float(getattr(pos, "qty", 0) or 0)
        entry_dt  = _entry_date(api, ticker, qty, trade_log)
        days_held = _trading_days_held(api, entry_dt)

        # ── 1. Signal check ───────────────────────────────────────────────────
        rank_pct = score_data.get("rank_pct") if score_data else None
        if ticker not in screener.FETCHED:
            print(f"  {ticker}: no prices today, rank not checked")
        elif days_held is not None and days_held < CFG.min_holding_days:
            print(f"  {ticker}: bought today, rank not checked")
        elif rank_pct is None:
            exit_reason = "no longer passes the quality filters"
        else:
            print(f"  {ticker}: in the top {rank_pct:.0%} (must stay in the top {exit_threshold:.0%})")
            if rank_pct > exit_threshold:
                exit_reason = f"fell out of the top third (now top {rank_pct:.0%})"

        # ── 2. Time-based check ───────────────────────────────────────────────
        print(f"  {ticker}: opened {entry_dt or 'unknown'}, {days_held if days_held is not None else '?'} trading days held (max {hold_days_max})")
        if days_held is not None and days_held > hold_days_max:
            time_reason = f"held {days_held} trading days (max {hold_days_max})"
            exit_reason = f"{exit_reason} and {time_reason}" if exit_reason else time_reason

        # ── 3. Execute exit ───────────────────────────────────────────────────
        if exit_reason:
            # Get P&L from Alpaca position object
            try:
                unrealized_pl    = float(pos.unrealized_pl)
                unrealized_plpc  = float(pos.unrealized_plpc) * 100
            except Exception:
                unrealized_pl    = None
                unrealized_plpc  = 0.0

            pl_str = f"{unrealized_plpc:+.1f}%" if unrealized_plpc is not None else "?"
            print(f"  ▶ {'[DRY RUN] ' if dry_run else ''}CLOSING {ticker}: {exit_reason} | P&L: {pl_str}")

            if not dry_run:
                result = close_position(ticker, reason=exit_reason)
                if not result.get("closed"):
                    failed.append(ticker)
                    continue
                exits.append({
                    "ticker":          ticker,
                    "reason":          exit_reason,
                    "unrealized_pl":   unrealized_pl,
                    "unrealized_plpc": unrealized_plpc,
                    "rank_pct":        score_data.get("rank_pct") if score_data else None,
                    "days_held":       days_held,
                    "result":          result,
                })
            else:
                exits.append({
                    "ticker":          ticker,
                    "reason":          exit_reason,
                    "unrealized_plpc": unrealized_plpc,
                    "dry_run":         True,
                })
        else:
            held.append(ticker)
            print(f"  ✓ HOLD {ticker}")

    # ── Telegram summary ──────────────────────────────────────────────────────
    def _h(s: str) -> str:
        """Escape a string for Telegram HTML mode."""
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    lines = []
    for e in exits:
        pct = e.get("unrealized_plpc") or 0
        lines.append(f"{'📈' if pct >= 0 else '📉'} <b>{_h(e['ticker'])}</b> closed at {pct:+.1f}%: {_h(e['reason'])}")
    if failed:
        lines.append(f"⚠️ Could not close {', '.join(failed)}. Will try again at the next scan.")
    if held and (lines or weekly):
        lines.append(f"✅ Still held: {', '.join(held)}")
    if lines:
        _send(f"🔎 <b>{'Weekly' if weekly else 'Daily'} exit check</b>{' (dry run)' if dry_run else ''}\n\n" + "\n".join(lines))

    if failed:
        return {"exits": exits, "held": held, "error": f"could not close {', '.join(failed)}"}
    return {"exits": exits, "held": held}


if __name__ == "__main__":
    import sys
    dry = "--dry-run" in sys.argv or "--dry" in sys.argv
    result = run_exit_scan(dry_run=dry)
    print(f"\nResult: {json.dumps(result, indent=2, default=str)}")
