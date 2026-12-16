"""复制这个文件，修改函数名、公式和结果名称。"""
def my_factor(data, window=20):
    """只使用当日收盘前已知的信息，返回日期 × 股票矩阵。"""
    if type(window) is not int or window < 1:
        raise ValueError("window 必须是正整数")
    # 用自己的公式替换下一行。只允许向过去看，例如 data.close.shift(1)。
    score = data.close * float("nan")
    score = score.where(data.eligible)
    score.attrs.update(name="my_factor", window=window)
    return score
