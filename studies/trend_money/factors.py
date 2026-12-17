"""趋势资金因子公式。按分钟筛选、日度归一化、月末打分的顺序阅读。"""
from fractions import Fraction

import numpy as np
import pandas as pd

from data.minute import MinuteData, align_history
from processing import combine_factors, neutralize, rolling_mean
from .config import LOOKBACK, QUANTILE, WINDOW


def minute_statistics(minute_data: MinuteData, history):
    """缓存回调。仅使用前 LOOKBACK 个交易日的成交量确定今日阈值。"""
    if len(history) == LOOKBACK:
        cutoff = threshold(list(align_history(history, minute_data.codes)))
    else:
        cutoff = np.full(len(minute_data.codes), np.nan)
    daily_stats = intraday(minute_data.close, minute_data.volume, minute_data.amount, cutoff)
    daily_stats.index = minute_data.codes
    daily_stats["excluded_rows"] = minute_data.skipped
    return daily_stats


def threshold(history):
    """历史交易日合并后取线性插值分位数。任一日不完整则留空。"""
    past_volume = np.concatenate(history, axis=1)
    # 将分位数转成精确整数比例，保留原版 90% 线性插值的运算顺序。
    q = Fraction(str(QUANTILE))
    k, remainder = divmod((past_volume.shape[1] - 1) * q.numerator, q.denominator)
    fraction = remainder / q.denominator
    valid = np.isfinite(past_volume).all(axis=1)
    past_volume.partition((k, k + 1), axis=1)
    lower, upper = past_volume[:, k], past_volume[:, k + 1]
    return np.where(valid, lower + fraction * (upper - lower), np.nan)


def intraday(close, volume, amount, cutoff):
    """相对均价取趋势 VWAP 与全天 VWAP 的比值减一。净支撑量暂以股计。"""
    selected_minutes = volume > cutoff[:, None]
    trend_volume = np.where(selected_minutes, volume, 0).sum(axis=1)
    trend_amount = np.where(selected_minutes, amount, 0).sum(axis=1)
    daily_volume, daily_amount = volume.sum(axis=1), amount.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        relative_price = (trend_amount / trend_volume) / (daily_amount / daily_volume) - 1
    return pd.DataFrame(dict(
        close=close[:, -1], volume=daily_volume, amount=daily_amount, threshold=cutoff,
        trend_minutes=selected_minutes.sum(axis=1),
        price=np.where(np.isfinite(relative_price), relative_price, np.nan),
        trend_net=support(close, volume, selected_minutes),
        all_net=support(close, volume, np.ones_like(selected_minutes)),
    ))


def support(close, volume, selected_minutes):
    """低于所选分钟收盘均价的量减去高于均价的量。相对首价计算可减少舍入误差。"""
    minute_count = selected_minutes.sum(axis=1)
    price_change = close - close[:, :1]
    mean_change = np.where(selected_minutes, price_change, 0).sum(axis=1) / np.maximum(minute_count, 1)
    deviation = mean_change[:, None] - price_change
    side = np.where(selected_minutes & (np.abs(deviation) > 1e-10), np.sign(deviation), 0)
    return np.where(minute_count > 0, (side * volume).sum(axis=1), np.nan)


def daily_factors(daily_features, shares):
    """用流通股本归一化两种净支撑量，保留已经算好的相对均价。"""
    return {
        "all_support": daily_features["all_net"] / shares,
        "price": daily_features["price"],
        "trend_support": daily_features["trend_net"] / shares,
    }


def monthly_scores(daily_factors, pool, market_cap, industry, window=WINDOW):
    """先在完整日历平滑，月末分别中性化，再于共同有效样本上合成。"""
    signal_dates = market_cap.index
    eligible = pool.loc[signal_dates]
    factor_scores = {}
    for name in ("all_support", "price", "trend_support"):
        smoothed = rolling_mean(daily_factors[name], window).loc[signal_dates]
        factor_scores[name] = neutralize(smoothed, market_cap=market_cap, industry=industry, eligible=eligible)
    factor_scores["composite"] = composite(factor_scores["price"], factor_scores["trend_support"])
    return factor_scores


def composite(price, trend):
    """综合分数 = Z(趋势净支撑量) − Z(趋势相对均价)。"""
    return combine_factors({"trend": trend, "price": price}, {"trend": 1, "price": -1})
