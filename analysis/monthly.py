"""自然月 T+1 开盘换仓。收益月份由买入日期决定。"""
import numpy as np
import pandas as pd

from .group import assign_groups, group_returns
from .ic import daily_ic, ic_summary

GROUPS = [f"Q{i}" for i in range(1, 6)]
NAMES = dict(all_support="全分钟净支撑量", price="趋势资金相对均价",
             trend_support="趋势资金净支撑量", composite="综合因子")
METRICS = dict(ic="月度 IC", icir="年化 ICIR", rank_ic="月度 RankIC",
               rank_icir="年化 RankICIR", annual="年化收益", vol="年化波动",
               ir="信息比率", win="月度胜率", mdd="最大回撤")
PAPER = pd.DataFrame([
    [.040, 2.59, .061, 3.45, .1380, .0601, 2.29, .7724, .0590],
    [-.044, -2.58, -.067, -4.13, .1517, .0598, 2.54, .8130, .0771],
    [.057, 3.09, .075, 3.67, .1960, .0707, 2.77, .7642, .0715],
    [.060, 3.12, .082, 4.53, .2033, .0680, 2.99, .8293, .0757],
], index=list(NAMES), columns=list(METRICS))
# 研报图表 8，依次为 Q1、Q5、多空、波动、IR、胜率和回撤。
PAPER_YEAR = pd.DataFrame([
    [.1687, .2956, .1049, .0660, 1.59, .6667, .0301],
    [.1077, .2605, .1151, .0933, 1.23, .8333, .0757],
    [-.2505, -.1168, .1560, .0716, 2.18, .7500, .0313],
    [.0222, .1518, .1258, .0512, 2.46, .8333, .0166],
    [-.4514, -.3173, .2231, .1027, 2.17, .7500, .0195],
], index=range(2020, 2025), columns=["Q1", "Q5", "annual", "vol", "ir", "win", "mdd"])


def schedule(days, warmup=25):
    """只认下一个月已出现首个交易日的月末。最后一笔保留分数但无卖出标签。"""
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("交易日必须唯一且递增")
    idx = np.flatnonzero(days[:-1].to_period("M") != days[1:].to_period("M"))
    idx = idx[idx + 1 >= warmup]
    table = pd.DataFrame({"buy": days[idx+1]}, index=days[idx].rename("signal"))
    table["sell"] = table.buy.shift(-1)
    table["month"] = table.buy.dt.strftime("%Y-%m")
    return table


def labels(op, calendar):
    buy = op.reindex(calendar.buy).set_axis(calendar.index)
    sell = op.reindex(calendar.sell).set_axis(calendar.index)
    return (sell / buy - 1).where(buy.gt(0) & sell.gt(0))


def evaluate(scores, pool, op, calendar):
    buckets = {k: assign_groups(score, 5) for k,score in scores.items()}
    future = labels(op, calendar)
    results = {}
    for name,score in scores.items():
        stats = daily_ic(score, future, pool.loc[score.index])
        groups = group_returns(buckets[name], future, 5)
        if name == "price":
            groups["spread"] *= -1
        for q in GROUPS:
            groups[q+"_missing"] = 1 - groups[q+"_n"] / groups[q+"_size"].replace(0, np.nan)
        t = calendar.join(stats).join(groups)
        results[name] = t.loc[t.sell.notna()].copy()
    return buckets, results


def annual(x):
    x = x.dropna()
    if x.empty or (x < -1).any():
        return np.nan
    return (1 + x).prod() ** (12/len(x)) - 1


def curves(table):
    nav = (1 + table[GROUPS + ["spread"]]).cumprod()
    nav["drawdown"] = nav.spread / nav.spread.cummax().clip(lower=1) - 1
    nav["cum_ic"] = table.ic.cumsum()
    nav["cum_rank_ic"] = table.rank_ic.cumsum()
    return nav


def performance(t):
    spread = t.spread.dropna()
    ret = annual(spread)
    vol = spread.std(ddof=1) * np.sqrt(12)
    d = dict(months=len(spread), coverage=t.coverage.mean(),
             annual=ret, vol=vol, ir=ret/vol if vol > 0 else np.nan,
             win=(spread > 0).mean(), mdd=-curves(t).drawdown.min())
    for name in ("ic", "rank_ic"):
        stats = ic_summary(t[name])
        d[name], d[name+"ir"] = stats["mean"], stats["ir"] * np.sqrt(12)
    for q in GROUPS:
        d[q] = annual(t[q])
    return d


def summaries(results):
    rows, years = {}, {}
    for name,t in results.items():
        for key,mask in dict(overlap=t.month <= "2024-04", extension=t.month >= "2024-05",
                             post_release=t.index > pd.Timestamp("2024-05-28"),
                             full=t.month.notna()).items():
            rows[key, name] = performance(t.loc[mask])
        for (year, segment), frame in t.groupby([t.buy.dt.year,
                                                np.where(t.month <= "2024-04", "overlap", "extension")],sort=False):
            years[name, year, segment] = performance(frame)
    summary = pd.DataFrame(rows).T.rename_axis(["sample", "factor"])
    yearly = pd.DataFrame(years).T.rename_axis(["factor", "year", "sample"])
    return summary, yearly
