"""在 quant_env 中运行本文件，调整下方的日期、因子和分析参数即可。"""
from analysis import analyze_factor
from config import START_DATE, END_DATE, WINDOW, PERIODS, GROUPS
from data import load_data
from factors import momentum, volatility


def main():
    # 1. 起止日期包含在内。窗口预热期和未来收益都在这一段行情内取值。
    data = load_data(start_date=START_DATE, end_date=END_DATE)

    # 2. 将 momentum 改成 volatility 即可改用历史波动率。
    factor = momentum(data, window=WINDOW)

    # 3. 同一组因子分数可以同时评价多个预测期限。
    result = analyze_factor(factor=factor, data=data, periods=PERIODS, groups=GROUPS)
    result.summary()
    print("结果保存在", result.save())


if __name__ == "__main__":
    main()
