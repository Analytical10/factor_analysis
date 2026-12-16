"""趋势资金日内统计。各数组均按股票 × 分钟排列，历史窗口不含当前日。"""
import numpy as np
import pandas as pd


def threshold(history):
    """5 个交易日合并后取线性插值分位数。任一日不完整则留空。"""
    x = np.concatenate(history, axis=1)
    k = (x.shape[1] - 1) * 9 // 10
    frac = ((x.shape[1] - 1) * 9 % 10) / 10
    valid = np.isfinite(x).all(axis=1)
    x.partition((k, k + 1), axis=1)
    return np.where(valid, x[:, k] + frac * (x[:, k+1] - x[:, k]), np.nan)


def support(close, volume, selected):
    """均价两侧成交量之差。用相对首价的偏移量求均值以降低舍入误差。"""
    n = selected.sum(axis=1)
    delta = close - close[:, :1]
    avg = np.where(selected, delta, 0).sum(axis=1) / np.maximum(n, 1)
    diff = avg[:, None] - delta
    side = np.where(selected & (np.abs(diff) > 1e-10), np.sign(diff), 0)
    return np.where(n > 0, (side * volume).sum(axis=1), np.nan)


def intraday(close, volume, amount, cutoff):
    selected = volume > cutoff[:, None]
    trend_vol = np.where(selected, volume, 0).sum(axis=1)
    trend_amt = np.where(selected, amount, 0).sum(axis=1)
    vol, amt = volume.sum(axis=1), amount.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        price = (trend_amt / trend_vol) / (amt / vol) - 1
    return pd.DataFrame(dict(
        close=close[:, -1], volume=vol, amount=amt, threshold=cutoff,
        trend_minutes=selected.sum(axis=1), price=np.where(np.isfinite(price), price, np.nan),
        trend_net=support(close, volume, selected),
        all_net=support(close, volume, np.ones_like(selected)),
    ))


def composite(price, trend):
    common = price.notna() & trend.notna()

    def zscore(x):
        x = x.where(common)
        std = x.std(axis=1, ddof=0)
        return x.sub(x.mean(axis=1), axis=0).div(std.where(std > 0), axis=0)
    return zscore(trend) - zscore(price)


def neutralize(raw, mv, industry, pool):
    """对每个截面做等权 OLS，保留可识别的残差。"""
    result = pd.DataFrame(np.nan, index=raw.index, columns=raw.columns)
    valid = pool & np.isfinite(raw) & mv.gt(0) & np.isfinite(mv) & industry.notna()
    for date in raw.index:
        ids = valid.loc[date].to_numpy()
        size = np.log(mv.loc[date].to_numpy()[ids])
        groups, names = pd.factorize(industry.loc[date, ids])
        if len(size) <= len(names) + 1:
            continue
        # Frisch–Waugh–Lovell 定理。先对因子和规模做行业内去均值，
        # 再做一元回归，与含截距、行业虚拟变量、对数市值的 OLS 残差相同。
        counts = np.bincount(groups)
        def demean(x):
            return x - (np.bincount(groups, weights=x) / counts)[groups]
        x = demean(size)
        y = demean(raw.loc[date].to_numpy()[ids])
        variance = np.sum(x*x)
        beta = np.sum(x*y) / variance if variance > 1e-24 else 0.
        result.loc[date, ids] = y - x * beta
    return result


def monthly_scores(daily, pool, mv, industry, window=20):
    dates = mv.index
    scores = {}
    for name in ("all_support", "price", "trend_support"):
        avg = daily[name].rolling(window, min_periods=window).mean().loc[dates]
        scores[name] = neutralize(avg, mv, industry, pool.loc[dates])
    scores["composite"] = composite(scores["price"], scores["trend_support"])
    return scores
