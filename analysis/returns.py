"""未来价格只能用于事后评价。"""
def forward_return(open_price, period):
    """T 日打分，T+1 开盘至 T+1+period 开盘的简单收益。"""
    if type(period) is not int or period < 1:
        raise ValueError("预测期限必须为正整数")
    return open_price.shift(-1 - period) / open_price.shift(-1) - 1
