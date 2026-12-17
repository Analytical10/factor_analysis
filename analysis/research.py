"""日频与月频研究共用同一横截面评价核心。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import GROUPS, PERIODS
from .group import assign_groups, group_returns
from .ic import daily_ic
from .result import AnalysisResult
from .returns import forward_return, monthly_schedule, scheduled_return


@dataclass
class EvaluationMarket:
    """支持日频或仅含信号日的股票池，开盘价始终按交易日排列。"""
    open: pd.DataFrame
    eligible: pd.DataFrame
    source: str = "memory"


def analyze_factor(factor, data, periods=PERIODS, groups=GROUPS, *,
                   frequency="daily", calendar=None, direction=1) -> AnalysisResult:
    """日频用固定交易日数，月频通过调仓日历生成标签。"""
    source = getattr(data, "source", "memory")
    if frequency == "monthly":
        if calendar is None:
            calendar = monthly_schedule(data.open.index)
        if calendar.empty:
            raise ValueError("需要至少一个月末信号和下一交易日")
        if factor.index.equals(data.open.index):
            factor = factor.loc[calendar.index]
        eligible = data.eligible.loc[calendar.index]
        future = scheduled_return(data.open, calendar)
        result = evaluate_factor(factor, future, eligible, groups, direction)
        result.config.update(frequency="monthly", source=source)
        result.calendar = calendar
        return result

    if frequency != "daily" or calendar is not None:
        raise ValueError("frequency 请选择 daily 或 monthly，只有月频接受调仓表")
    periods = list(periods)
    if not periods or any(type(p) is not int or p < 1 for p in periods) or len(set(periods)) != len(periods):
        raise ValueError("periods 须为非空且不重复的正整数序列")
    _check_axes(data.open, factor)
    if hasattr(data, "close"):
        _check_axes(data.close, factor)
    config = dict(
        name=factor.attrs.get("name", "custom"), window=factor.attrs.get("window", "NA"),
        source=source, start=str(factor.index[0].date()), end=str(factor.index[-1].date()),
        periods=periods, groups=groups, universe="沪深北，当日非 ST、正成交量且复权收盘价有效",
        returns="复权开盘价 T+1 到 T+1+N，不填补缺价，未扣费",
    )
    if not hasattr(data, "close"):
        config["universe"] = "使用传入的 eligible 股票池"
    if direction != 1:
        config["direction"] = direction
    futures = ((period, forward_return(data.open, period)) for period in periods)
    return _evaluate(factor, futures, data.eligible, config, direction)


def evaluate_factor(factor, future, eligible, groups=5, direction=1):
    """直接传入一张未来收益表，按信号日评价。"""
    config = dict(name=factor.attrs.get("name", "custom"), window=factor.attrs.get("window", "NA"),
                  groups=groups, direction=direction, frequency="custom")
    return _evaluate(factor, [(None, future)], eligible, config, direction)


def _evaluate(factor, futures, eligible, config, direction):
    """在读取未来收益前确定分组。日频多个期限复用同一份分组。"""
    _check_axes(factor, eligible)
    if direction not in (-1, 1):
        raise ValueError("direction 必须是 1 或 -1")
    groups = config["groups"]
    score = factor.where(eligible & np.isfinite(factor))
    bucket = assign_groups(score, groups)
    stats, returns = {}, {}
    for period, future in futures:
        _check_axes(score, future)
        future = future.where(np.isfinite(future))
        stats[period] = daily_ic(score, future, eligible)
        table = group_returns(bucket, future, groups)
        table["spread"] *= direction
        returns[period] = table

    if "periods" in config:
        levels = ["period", "date"]
        return AnalysisResult(config, score, bucket, pd.concat(stats, names=levels),
                              pd.concat(returns, names=levels))
    return AnalysisResult(config, score, bucket, stats[None], returns[None])


def _check_axes(reference, frame):
    if (not reference.index.is_unique or not reference.columns.is_unique
            or not reference.index.equals(frame.index)
            or not reference.columns.equals(frame.columns)):
        raise ValueError("信号日期和股票代码必须唯一且完全对齐")
