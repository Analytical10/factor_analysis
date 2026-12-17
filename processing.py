"""通用因子预处理。每张表的行是日期，列是股票。"""
import numpy as np
import pandas as pd

__all__ = ["rolling_mean", "neutralize", "zscore", "combine_factors"]


def rolling_mean(factor, window):
    """按交易日平滑，窗口中任一天缺失则不打分。"""
    if type(window) is not int or window < 1:
        raise ValueError("window 必须为正整数")
    return factor.rolling(window, min_periods=window).mean()


def neutralize(raw, *, industry, market_cap, eligible):
    """对每个截面做等权 OLS，保留可识别的残差。"""
    for frame in (market_cap, industry, eligible):
        if not frame.index.equals(raw.index) or not frame.columns.equals(raw.columns):
            raise ValueError("因子、行业、市值和股票池必须对齐")
    result = pd.DataFrame(np.nan, index=raw.index, columns=raw.columns)
    valid = eligible & np.isfinite(raw) & market_cap.gt(0) & np.isfinite(market_cap) & industry.notna()
    for date in raw.index:
        ids = valid.loc[date].to_numpy()
        size = np.log(market_cap.loc[date].to_numpy()[ids])
        groups, names = pd.factorize(industry.loc[date, ids])
        if len(size) <= len(names) + 1:
            continue
        # Frisch–Waugh–Lovell 定理。先对因子和规模做行业内去均值，
        # 再做一元回归，与含截距、行业虚拟变量、对数市值的 OLS 残差相同。
        #bincount()统计groups里非负整数出现的次数
        counts = np.bincount(groups)

        def demean(x):
            """按当日行业分组，对每只股票的数值做行业内去均值。

            输入 x 是长度为 N 的一维 NumPy 数组，存放当日 N 只有效股票的
            因子值或对数总市值。外层的 groups[i] 是第 i 只股票的行业编号。
            返回与 x 形状和股票顺序相同的数组，每个元素等于 x[i] 减去
            当日同一行业内所有有效股票的 x 均值。
            """
            return x - (np.bincount(groups, weights=x) / counts)[groups]

        x = demean(size)
        y = demean(raw.loc[date].to_numpy()[ids])
        variance = np.sum(x * x)
        beta = np.sum(x * y) / variance if variance > 1e-24 else 0.
        result.loc[date, ids] = y - x * beta
    return result


def zscore(factor):
    """按信号日标准化，截面为常数时留空。"""
    std = factor.std(axis=1, ddof=0)
    return factor.sub(factor.mean(axis=1), axis=0).div(std.where(std > 0), axis=0)


def combine_factors(factors, weights):
    """对所有因子共同有效的股票分别做截面标准化，再按给定权重求和。"""
    if not factors or factors.keys() != weights.keys():
        raise ValueError("每项因子都必须有对应的权重")
    first = next(iter(factors.values()))
    common = first.notna()
    for frame in factors.values():
        if not first.index.equals(frame.index) or not first.columns.equals(frame.columns):
            raise ValueError("合成因子的日期和股票代码必须对齐")
        common &= np.isfinite(frame)
    return sum(weights[key] * zscore(frame.where(common)) for key, frame in factors.items())
