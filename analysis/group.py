"""先按当日因子分组，再加载各期限的未来收益。"""
import numpy as np
import pandas as pd


def assign_groups(score, groups=5):
    """按平均秩的分位点分组。同分同组，样本少于组数时不分组。"""
    if type(groups) is not int or groups < 2:
        raise ValueError("分组数量须为不小于 2 的整数")
    count = score.count(axis=1)
    rank = score.rank(axis=1, method="average")
    percentile = rank.sub(0.5).div(count.where(count >= groups), axis=0)
    return np.floor(percentile * groups) + 1


def group_returns(bucket, future, groups):
    """记录每组原始人数、有标签人数、等权收益，空组留空。"""
    table = pd.DataFrame(index=bucket.index)
    for i in range(1, groups + 1):
        name = f"Q{i}"
        members = bucket.eq(i)
        sample = future.where(members)
        table[name + "_size"] = members.sum(axis=1)
        table[name + "_n"] = sample.count(axis=1)
        table[name] = sample.mean(axis=1)
    table["spread"] = table[f"Q{groups}"] - table["Q1"]
    return table
