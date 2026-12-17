"""按固定交易日数或调仓日历计算事后收益。"""
import numpy as np
import pandas as pd


def forward_return(open_price, period):
    """T 日打分，T+1 开盘至 T+1+period 开盘的简单收益。"""
    if type(period) is not int or period < 1:
        raise ValueError("预测期限必须为正整数")
    return open_price.shift(-1 - period) / open_price.shift(-1) - 1


def monthly_schedule(days, warmup=1):
    """只认下一个月已出现首个交易日的月末。最后一笔保留分数但无卖出标签。"""
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("交易日必须唯一且递增")
    idx = np.flatnonzero(days[:-1].to_period("M") != days[1:].to_period("M"))
    idx = idx[idx + 1 >= warmup]
    table = pd.DataFrame({"buy": days[idx+1]}, index=days[idx].rename("signal"))
    table["sell"] = table.buy.shift(-1)
    table["month"] = table.buy.dt.strftime("%Y-%m")
    return table


def scheduled_return(op, calendar):
    """按信号日对齐开盘收益，保留未平仓的空标签。"""
    settled = calendar.sell.notna()
    if (not calendar.index.is_unique or not calendar.index.is_monotonic_increasing
            or not (calendar.buy > calendar.index).all()
            or not (calendar.sell[settled] > calendar.buy[settled]).all()):
        raise ValueError("调仓时间必须满足信号日 < 买入日 < 卖出日")
    buy = op.reindex(calendar.buy).set_axis(calendar.index)
    sell = op.reindex(calendar.sell).set_axis(calendar.index)
    return (sell / buy - 1).where(buy.gt(0) & sell.gt(0))
