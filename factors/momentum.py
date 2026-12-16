"""收盘价动量。"""
def momentum(data, window=20):
    """过去 window 个交易日的涨幅，只需首尾两天有有效价格。"""
    if type(window) is not int or window < 1:
        raise ValueError("window 必须是正整数")
    score = data.close / data.close.shift(window) - 1
    score = score.where(data.eligible)
    score.attrs.update(name="momentum", window=window)
    return score
