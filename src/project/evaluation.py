"""Backtest engine and performance statistics."""
import numpy as np


def backtest(x, fits, c, hold=20, stop=4.0, start=0):
    """Trade one spread series with one position at a time.

    fits: {anchor index: (centre, entry band, scale, exit target, gate or None)}; the fit with the
    latest anchor <= i is used at close i. A signal at close i fills at close i+1. Exits (target,
    stop, timeout) are frozen at entry and also fill next close; no new entry on an exit's fill day.
    Returns daily P&L, net P&L per trade, and the index of the last exit fill.
    """
    anchors = np.array(sorted(fits))
    pnl, trades = np.zeros(len(x)), []
    i, pos, last = max(anchors[0], start), None, -1
    while i < len(x) - 2:
        if pos is None:
            if i > anchors[-1] + 4:
                break
            centre, band, scale, target, gate = fits[anchors[anchors <= i][-1]]
            dev = x[i] - centre
            side = -np.sign(dev)
            if band <= abs(dev) < stop * scale and (gate is None or gate(x[i], side)):
                pos = dict(q=side, centre=centre, target=target, scale=scale, fill=i + 1)
                pnl[i + 1] -= c / 2
        else:
            pnl[i + 1] += pos["q"] * (x[i + 1] - x[i])
            dev = x[i] - pos["centre"]
            if (pos["q"] * dev >= pos["target"] or -pos["q"] * dev >= stop * pos["scale"]
                    or i - pos["fill"] >= hold - 1):
                pnl[i + 1] -= c / 2
                trades.append(pos["q"] * (x[i + 1] - x[pos["fill"]]) - c)
                pos, last = None, i + 1
                i += 1  # skip the exit's fill day
        i += 1
    return pnl, np.array(trades), last


def stats(pnl, trades):
    """Annualised Sharpe and Sortino of daily P&L (flat days included), max drawdown, trade stats."""
    equity = np.cumsum(pnl)
    downside = np.sqrt(np.mean(np.minimum(pnl, 0) ** 2))
    return dict(total=pnl.sum(),
                sharpe=np.sqrt(252) * pnl.mean() / pnl.std(ddof=1),
                sortino=np.sqrt(252) * pnl.mean() / downside,
                max_dd=np.max(np.maximum.accumulate(equity) - equity),
                trades=len(trades),
                mean_net=trades.mean() if len(trades) else np.nan)
