"""研报原值及相同口径的样本分段。"""
import numpy as np
import pandas as pd

from analysis.performance import performance
from .config import LAST_PAPER_MONTH, NAMES, RELEASE_DATE

METRICS = dict(ic="月度 IC", icir="年化 ICIR", rank_ic="月度 RankIC",
               rank_icir="年化 RankICIR", annual="年化收益", vol="年化波动",
               ir="信息比率", win="月度胜率", mdd="最大回撤")
PAPER = pd.DataFrame([
    [.040, 2.59, .061, 3.45, .1380, .0601, 2.29, .7724, .0590],
    [-.044, -2.58, -.067, -4.13, .1517, .0598, 2.54, .8130, .0771],
    [.057, 3.09, .075, 3.67, .1960, .0707, 2.77, .7642, .0715],
    [.060, 3.12, .082, 4.53, .2033, .0680, 2.99, .8293, .0757],
], index=list(NAMES), columns=list(METRICS))
# 研报图表 8，依次为 Q1、Q5、多空、波动、IR、胜率和回撤。
PAPER_YEAR = pd.DataFrame([
    [.1687, .2956, .1049, .0660, 1.59, .6667, .0301],
    [.1077, .2605, .1151, .0933, 1.23, .8333, .0757],
    [-.2505, -.1168, .1560, .0716, 2.18, .7500, .0313],
    [.0222, .1518, .1258, .0512, 2.46, .8333, .0166],
    [-.4514, -.3173, .2231, .1027, 2.17, .7500, .0195],
], index=range(2020, 2025), columns=["Q1", "Q5", "annual", "vol", "ir", "win", "mdd"])


def sample_masks(t):
    return dict(overlap=t.month <= LAST_PAPER_MONTH, extension=t.month > LAST_PAPER_MONTH,
                post_release=t.index > pd.Timestamp(RELEASE_DATE), full=t.month.notna())


def summaries(results):
    rows, years = {}, {}
    for name,t in results.items():
        for key,mask in sample_masks(t).items():
            rows[key, name] = performance(t.loc[mask], periods_per_year=12)
        for (year, segment), frame in t.groupby([t.buy.dt.year,
                                                np.where(t.month <= LAST_PAPER_MONTH, "overlap", "extension")],sort=False):
            years[name, year, segment] = performance(frame, periods_per_year=12)
    summary = pd.DataFrame(rows).T.rename_axis(["sample", "factor"])
    yearly = pd.DataFrame(years).T.rename_axis(["factor", "year", "sample"])
    return summary, yearly


def write_comparisons(folder, summary, years):
    """逐因子、逐年份分别对照研报和本地样本。"""
    overlap = summary.loc["overlap", PAPER.columns]
    comparison = {"paper": PAPER, "overlap": overlap, "difference": overlap - PAPER}
    pd.concat(comparison, names=["source", "factor"]).to_csv(folder / "comparison.csv")

    local = PAPER_YEAR.iloc[:0]
    if "overlap" in years.index.get_level_values("sample"):
        local = years.loc["composite"].xs("overlap", level="sample")[PAPER_YEAR.columns]
    comparison = {"paper": PAPER_YEAR, "local": local, "difference": local - PAPER_YEAR}
    pd.concat(comparison, names=["source", "year"]).to_csv(folder / "comparison_year.csv")
