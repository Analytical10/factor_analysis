"""横截面相关系数，每个交易日独立计算。"""
import numpy as np
import pandas as pd


def daily_ic(score, future, eligible):
    """先取共同有效样本，再对两个变量分别排名，平分时取平均秩。"""
    valid = score.notna() & future.notna()
    x, y = score.where(valid), future.where(valid)
    stats = pd.DataFrame(index=score.index)
    stats["n_pool"] = eligible.sum(axis=1)
    stats["n_factor"] = score.count(axis=1)
    stats["coverage"] = stats.n_factor / stats.n_pool.replace(0, np.nan)
    stats["n_pair"] = valid.sum(axis=1)
    # 常数列的相关性没有定义，避免浮点数舍入产生伪相关。
    varying = x.max(axis=1).gt(x.min(axis=1)) & y.max(axis=1).gt(y.min(axis=1))
    stats["ic"] = x.corrwith(y, axis=1).where(varying)
    stats["rank_ic"] = x.rank(axis=1).corrwith(y.rank(axis=1), axis=1).where(varying)
    return stats


def ic_summary(series):
    """只统计有定义的交易日，标准差使用样本口径。"""
    values = series.dropna()
    mean, std = values.mean(), values.std(ddof=1)
    return dict(days=len(values), mean=mean, std=std,
                ir=mean / std if std > 0 else np.nan,
                positive=(values > 0).mean())
