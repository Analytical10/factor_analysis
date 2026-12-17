"""等间隔、非重叠持有期的净值与绩效。"""
import numpy as np

from .ic import ic_summary


def group_columns(table):
    return [c for c in table if c.startswith("Q") and c[1:].isdigit()]


def annual(x, periods_per_year=12):
    x = x.dropna()
    if x.empty or (x < -1).any():
        return np.nan
    return (1 + x).prod() ** (periods_per_year / len(x)) - 1


def curves(table):
    nav = (1 + table[group_columns(table) + ["spread"]]).cumprod()
    nav["drawdown"] = nav.spread / nav.spread.cummax().clip(lower=1) - 1
    nav["cum_ic"] = table.ic.cumsum()
    nav["cum_rank_ic"] = table.rank_ic.cumsum()
    return nav


def performance(t, periods_per_year=12):
    spread = t.spread.dropna()
    ret = annual(spread, periods_per_year)
    vol = spread.std(ddof=1) * np.sqrt(periods_per_year)
    d = dict(months=len(spread), coverage=t.coverage.mean(),
             annual=ret, vol=vol, ir=ret/vol if vol > 0 else np.nan,
             win=(spread > 0).mean(), mdd=-curves(t).drawdown.min())
    for name in ("ic", "rank_ic"):
        stats = ic_summary(t[name])
        d[name], d[name+"ir"] = stats["mean"], stats["ir"] * np.sqrt(periods_per_year)
    for q in group_columns(t):
        d[q] = annual(t[q], periods_per_year)
    return d
