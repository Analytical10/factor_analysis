"""历史收益率波动。"""
def volatility(data, window=20):
    """过去 window 个日收益率的样本标准差，不年化，不跨过缺失值。"""
    if type(window) is not int or window < 2:
        raise ValueError("波动率窗口至少为 2")
    returns = data.close.pct_change(fill_method=None)
    score = returns.rolling(window, min_periods=window).std(ddof=1)
    score = score.where(data.eligible)
    score.attrs.update(name="volatility", window=window)
    return score
