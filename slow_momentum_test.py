"""
slow_momentum_test.py - the main bot's ranking, held for months instead of days.

One version, fixed before seeing any result
  list    the 300 most traded US shares, re-picked monthly with no hindsight (66, 150 and 500 also shown)
  rank    residual momentum only. Shares with under four years of history have no score, so they are left
          out (the live bot scores them on a different scale, which can push them to the top)
  buy     once a month, at the open: the best-ranked shares that pass the bot's trend and steady-gains
          filters, equal amounts, 20 positions (10 for the 66). No new buys when the S&P 500 is down over 12 months
  sell    only at the monthly check, once a share is out of the top third. No stop, no profit target
  days    the average of 21 copies, each checking on a different day of the month, so no lucky start date
  costs   5 basis points a side, 15 also shown
  PASS    all five, on the top 300: beats holding the list, t above 1.65 on monthly returns; does so in
          both halves; higher Sharpe than the list and the S&P 500 fund; beats 95% of random picks from the list;
          still ahead of the list at 15 basis points
  shorts  a separate leg: the 20 weakest scores with 4 or fewer trend conditions and a falling price, paying
          2% a year to borrow. Worth adding only if it makes money in both halves
Caveat: 2020 to 2026 was already used by the first test, so a pass here would still need paper trading.
Read only. Places no orders.
"""
import argparse, json, time
import numpy as np
import pandas as pd
import momentum_universe_test as M

MAIN = "top 300"; SLOTS = lambda k: 10 if k == "your 66" else 20


def slow(D, S, mask, score, slots, bps, side=1, start=1009, step=21, seed=None, offsets=None, gate=True, nofilter=False):
    """Daily returns averaged over copies checking on different days, plus trade statistics."""
    o, c = D["o"].values, D["c"].ffill().values; live = D["o"].notna().values; sc = score.where(mask).values; allsc = score.values; T = len(c)
    if seed is not None:                                          # random rankings: each share gets another share's scores
        P = np.random.default_rng(seed).permutation(sc.shape[1]); z = score.values[:, P]; md = np.nanmedian(np.where(np.isfinite(z).any(1, keepdims=True), z, 0), axis=1, keepdims=True)
        allsc = np.where(np.isfinite(score.values), np.where(np.isfinite(z), z, md), np.nan); sc = np.where(mask.values, allsc, np.nan)
    okv = (S["ok"] if side == 1 else (S["tt"] <= 4) & (S["raw"] < 0)).values
    if nofilter: okv = np.ones_like(okv)
    up = S["up"].values; k = bps / 1e4; R = []; hold, gains, turn = [], [], 0.0
    for f in (range(step) if offsets is None else offsets):
        cash, q, e0, t0 = 1.0, {}, {}, {}; eq = np.ones(T)
        for t in range(start, T):
            y = t - 1
            for j in [j for j in q if not live[t:t + 10, j].any()]:                    # delisted: out at the last price
                cash += q[j] * c[y, j] * (1 - k * side); gains.append(side * (c[y, j] / e0[j] - 1)); hold.append(t - t0[j]); del q[j]
            if (t - start) % step == f:
                v = sc[y]; g = v[np.isfinite(v)]
                if len(g) >= 3 * slots // 2:
                    cut = np.quantile(g, 2 / 3 if side == 1 else 1 / 3)
                    for j in list(q):
                        x = allsc[y, j]
                        if live[t, j] and (not np.isfinite(x) or side * x < side * cut): cash += q[j] * o[t, j] * (1 - k * side); gains.append(side * (o[t, j] / e0[j] - 1)); hold.append(t - t0[j]); del q[j]
                    if up[y] or not gate or side == -1:
                        E = cash + sum(n * (o[t, j] if live[t, j] else c[y, j]) for j, n in q.items()); can = np.flatnonzero(np.isfinite(v) & okv[y] & live[t] & (side * v >= side * cut))
                        for j in can[np.argsort(-side * v[can], kind="stable")]:
                            if len(q) >= slots: break
                            if j in q: continue
                            w = E / slots if side == -1 else min(E / slots, cash / (1 + k))
                            if w <= E / slots * .2: break
                            q[j] = side * w / o[t, j]; cash -= q[j] * o[t, j] * (1 + k * side); e0[j], t0[j] = o[t, j], t; turn += w / E
            if side == -1 and q: cash -= sum(abs(n) * c[y, j] for j, n in q.items()) * .02 / 252
            eq[t] = cash + sum(n * c[t, j] for j, n in q.items())
        R.append(eq[start:] / np.r_[1.0, eq[start:-1]] - 1)
    R = np.array(R); d = D["c"].index[start:]
    return pd.Series(R.mean(0), d), dict(hold=np.mean(hold) if hold else np.nan, win=np.mean(np.array(gains) > 0) if gains else np.nan, gain=np.mean(gains) if gains else np.nan, turn=turn / len(R) / (len(d) / 252), spread=pd.Series([(1 + x).prod() ** (252 / len(d)) - 1 for x in R]))


def st(r): e = (1 + r).cumprod(); return e.iloc[-1] ** (252 / len(r)) - 1, r.mean() / r.std() * 252 ** .5 if r.std() else 0, (e / e.cummax() - 1).min()
def monthly(r): return (1 + r).groupby(r.index.to_period("M")).prod() - 1
def lead(r, b):
    x, y = monthly(r), monthly(b); z = x - y; X = np.column_stack([np.ones(len(y)), y]); co, *_ = np.linalg.lstsq(X, x, rcond=None); u = x - X @ co; se = np.sqrt((u @ u) / (len(y) - 2) * np.linalg.inv(X.T @ X)[0, 0])
    return z.mean() * 12, z.mean() / z.std() * len(z) ** .5, co[0] * 12, co[0] / se


HEAD = f"{'':10}{'CAGR':>8}{'Sharpe':>7}{'MaxDD':>7} |{'list':>7}{'Sharpe':>7}{'MaxDD':>7} |{'ahead':>7}{'t':>6}{'alpha':>7}{'t':>6}{'  ahead at 15bps':>15}"
def row(k, r, r15, b, info=None):
    g, s, dd = st(r); bg, bs, bd = st(b); a, t, al, at = lead(r, b); a15 = lead(r15, b)[0]
    print(f"{k:10}{g:8.1%}{s:7.2f}{dd:7.1%} |{bg:7.1%}{bs:7.2f}{bd:7.1%} |{a:+7.1%}{t:6.2f}{al:+7.1%}{at:6.2f}{a15:+15.1%}" + (f"   held {info['hold']:.0f} days, {info['win']:.0%} made money, {info['turn']:.1f}x the account bought a year, start-day range {info['spread'].min():.1%} to {info['spread'].max():.1%}" if info else ""), flush=True)
    return dict(cagr=g, sharpe=s, dd=dd, list_cagr=bg, list_sharpe=bs, list_dd=bd, ahead=a, t=t, alpha=al, alpha_t=at, ahead15=a15)


def run(D, S, L, spy, runs=100, quick=False):
    score = S["residual"]; days = D["c"].index[1009:]; mid = days[len(days) // 2]; sp = spy.pct_change().fillna(0).loc[days]; res, keep = {}, {}
    print(f"\nSLOW VERSION, WHOLE PERIOD ({days[0].date()} to {days[-1].date()})\n{HEAD}")
    for k, m in L.items():
        r, i = slow(D, S, m, score, SLOTS(k), 5); r15, _ = slow(D, S, m, score, SLOTS(k), 15); b = M.held(D, m)[0].pct_change().fillna(0).loc[days]; keep[k] = (r, r15, b); res[k] = row(k, r, r15, b, i)
    g, s, dd = st(sp); print(f"S&P 500 fund: {g:.1%} a year, Sharpe {s:.2f}, worst fall {dd:.1%}")
    H = {}
    for nm, w in ((f"FIRST HALF, to {mid.date()}", days < mid), ("SECOND HALF", days >= mid)):
        print(f"\n{nm}\n{HEAD}")
        for k, (r, r15, b) in keep.items(): H[(nm[:5], k)] = row(k, r[w], r15[w], b[w])
    r, r15, b = keep[MAIN]; f = res[MAIN]; off = range(0, 21, 7); real = st(slow(D, S, L[MAIN], score, 20, 5, offsets=off)[0]); beat = {}; print()
    for nm, nf in (("picks from the whole list", True), ("rankings of shares that pass the filters (information only)", False)):
        z = np.array([st(slow(D, S, L[MAIN], score, 20, 5, seed=i, offsets=off, nofilter=nf)[0])[:2] for i in range(runs)]); beat[nf] = (z[:, 0] < real[0]).mean()
        print(f"Random {nm}, {runs} runs: average {z[:, 0].mean():.1%} a year, Sharpe {z[:, 1].mean():.2f}. The real version ({real[0]:.1%}, {real[1]:.2f}) beats {beat[nf]:.0%} on return and {(z[:, 1] < real[1]).mean():.0%} on Sharpe", flush=True)
    ck = {"beats holding the list, t above 1.65": f["ahead"] > 0 and f["t"] > 1.65, "ahead of the list in both halves": H[("FIRST", MAIN)]["ahead"] > 0 and H[("SECON", MAIN)]["ahead"] > 0, "higher Sharpe than the list and the S&P 500 fund": f["sharpe"] > max(f["list_sharpe"], s), "beats 95% of random picks from the list": beat[True] >= .95, "still ahead at 15 basis points a side": f["ahead15"] > 0}
    v = "PASS" if all(ck.values()) else "FAIL"; print(f"\nCHECKS on {MAIN}"); [print(f"  {'PASS' if q else 'FAIL'}  {c}") for c, q in ck.items()]; print("VERDICT:", v)
    if quick: return v, res
    y = pd.DataFrame({"slow": r, "list": b, "S&P": sp}); print("By year: " + ", ".join(f"{a} {st2['slow']:+.0%} (list {st2['list']:+.0%}, S&P {st2['S&P']:+.0%})" for a, st2 in ((a, (1 + g).prod() - 1) for a, g in y.groupby(y.index.year))))
    print("\nSHORT LEG: weakest shares, 2% a year borrowing cost, 5 basis points")
    for k, m in L.items():
        q, i = slow(D, S, m, score, SLOTS(k), 5, side=-1); a = [st(x) for x in (q, q[days < mid], q[days >= mid])]; c1 = st(.7 * keep[k][0] + .3 * q); print(f"  {k:8} {a[0][0]:+.1%} a year (first half {a[1][0]:+.1%}, second {a[2][0]:+.1%}), worst fall {a[0][2]:.0%}, {i['win']:.0%} made money. 70% long with 30% short: {c1[0]:.1%}, Sharpe {c1[1]:.2f}, worst fall {c1[2]:.0%}")
    print("\nFOR INFORMATION ONLY, not part of the verdict")
    for nm, kw in {"plain 12-month momentum": dict(score=S["raw"]), "no S&P 500 rule": dict(score=score, gate=False)}.items(): q, i = slow(D, S, L[MAIN], slots=20, bps=5, **kw); print(f"  {MAIN}, {nm}: {st(q)[0]:.1%} a year, Sharpe {st(q)[1]:.2f}, worst fall {st(q)[2]:.0%}, ahead of the list by {lead(q, b)[0]:+.1%} (t {lead(q, b)[1]:.2f})")
    early = slow(D, S, L[MAIN], S["raw"], 20, 5, start=300)[0]; e = early[early.index < days[0]]; be = M.held(D, L[MAIN])[0].pct_change().fillna(0).loc[e.index]; covered = L[MAIN].loc[e.index].sum(axis=1).mean()
    print(f"  Years the first test never used, plain momentum, {e.index[0].date()} to {e.index[-1].date()}: {st(e)[0]:.1%} a year against {st(be)[0]:.1%} for the list (t {lead(e, be)[1]:.2f}), {covered:.0f} shares a day on the list")
    return v, res


def add_raw(D, S): S["raw"] = D["c"].shift(20) / D["c"].shift(251) - 1; return S


def main():
    D, px, F, L, T = M.load(); S = add_raw(D, M.signals_all(D, px.SPY, F)); print("Shares with a score on an average day:", {k: round(float((S["residual"].notna() & v).iloc[1009:].sum(axis=1).mean())) for k, v in L.items()})
    v, res = run(D, S, L, px.SPY); json.dump(dict(verdict=v, results=res), open("slow_momentum_results.json", "w"), indent=1, default=float); print(f"Done in {time.time() - T:.0f}s")


def selftest(n=0):
    for edge in (True, False):
        D, spy, F = M.fake(edge, N=300, seed=11); S = add_raw(D, M.signals_all(D, spy, F)); m = pd.DataFrame(True, D["c"].index, D["c"].columns); print(f"\n===== SELF-TEST: {'winners keep winning' if edge else 'pure noise'} ====="); v, _ = run(D, S, {MAIN: m}, spy, 20); assert (v == "PASS") == edge, "self-test failed"
        S2 = {k: x.copy() for k, x in S.items()}; t = 1500; a, _ = slow(D, S, m, S["residual"], 20, 5, offsets=[0])
        D2 = {k: x.copy() for k, x in D.items()}
        for k in D2: D2[k].iloc[t:] *= 3
        for k in S2: S2[k].iloc[t:] = S2[k].iloc[t:].sample(frac=1, axis=S2[k].ndim - 1, random_state=1).values
        b, _ = slow(D2, S2, m, S2["residual"], 20, 5, offsets=[0]); assert np.allclose(a.iloc[:t - 1009], b.iloc[:t - 1009]), "a later price changed an earlier trade"
    print("\nChanging later prices never changes earlier trades. Self-test passed")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--years", type=int); a.add_argument("--selftest", action="store_true"); a = a.parse_args(); selftest() if a.selftest else main()
