"""串联评价步骤。分析结果保存在内存中，调用 save() 时才写盘。"""
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from config import GROUPS, PERIODS, RESULTS_DIR
from .group import assign_groups, group_returns
from .ic import daily_ic, ic_summary
from .returns import forward_return


def format_number(value, fmt=".4f"):
    """样本不足、常数因子和空组均显示为缺失，不能按零处理。"""
    return format(value, fmt) if pd.notna(value) else "无"


@dataclass
class AnalysisResult:
    """可直接操作各张 DataFrame，也可统一打印或保存。"""
    config: dict
    factor: pd.DataFrame
    bucket: pd.DataFrame
    ic: pd.DataFrame
    group_returns: pd.DataFrame

    def report(self):
        """摘要中的各组收益使用所有组均有标签的共同日期。"""
        c = self.config
        names = [f"Q{k}" for k in range(1, c["groups"] + 1)]
        base = self.ic.xs(c["periods"][0], level="period")
        active = base.loc[base.n_factor.gt(0)]
        lines = [
            f"因子 {c['name']} | 窗口 {c['window']} | {c['start']} 至 {c['end']}",
            f"交易日 {len(base)} | 股票代码并集 {self.factor.shape[1]} | 有分数的日期 {len(active)}",
            f"有分数日期的平均覆盖率 {format_number(active.coverage.mean(), '.2%')}",
            "当日收盘打分，次日开盘起算。各期为未扣费的区间收益，重叠区间不能逐日复利。",
        ]
        for period in c["periods"]:
            daily = self.ic.xs(period, level="period")
            table = self.group_returns.xs(period, level="period")
            complete = table[names + ["spread"]].dropna()
            lines.append(f"\n预测 {period} 日 | 有效股票日样本 {daily.n_pair.sum():,}")
            for key, title in [("ic", "IC"), ("rank_ic", "Rank IC")]:
                s = ic_summary(daily[key])
                lines.append(
                    f"{title}  有效 {s['days']} 天  均值 {format_number(s['mean'])}"
                    f"  标准差 {format_number(s['std'])}  ICIR {format_number(s['ir'])}"
                    f"  正值比例 {format_number(s['positive'], '.2%')}"
                )
            lines.append(f"分组可比 {len(complete)} 天  " + "  ".join(
                f"{k} {format_number(v, '.4%')}" for k, v in complete.mean().items()))
        return "\n".join(lines)

    def summary(self):
        """在终端输出可读摘要。"""
        print(self.report())

    def save(self, root=RESULTS_DIR):
        """每次保存创建独立目录，拒绝覆盖同名目录。"""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        label = f"{self.config['name']}_{self.config['window']}"
        safe = re.sub(r"[^\w.-]", "_", label)
        path = Path(root) / f"{safe}_{stamp}"
        path.mkdir(parents=True, exist_ok=False)
        (path / "config.json").write_text(
            json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        self.factor.to_parquet(path / "factor.parquet")
        self.ic.to_parquet(path / "ic.parquet")
        self.group_returns.to_parquet(path / "group_returns.parquet")
        (path / "summary.txt").write_text(self.report() + "\n", encoding="utf-8")
        return path


def analyze_factor(factor, data, periods=PERIODS, groups=GROUPS):
    """只分组一次，多个持有期共享相同的当日股票池和分组。"""
    periods = list(periods)
    if not periods or any(type(p) is not int or p < 1 for p in periods) or len(set(periods)) != len(periods):
        raise ValueError("periods 须为非空且不重复的正整数序列")
    if not factor.index.equals(data.close.index) or not factor.columns.equals(data.close.columns):
        raise ValueError("因子日期和股票代码须与行情矩阵完全对齐")
    score = factor.where(data.eligible & np.isfinite(factor))
    bucket = assign_groups(score, groups)
    stats, grouped = {}, {}
    for period in periods:
        future = forward_return(data.open, period)
        stats[period] = daily_ic(score, future, data.eligible)
        grouped[period] = group_returns(bucket, future, groups)
    config = dict(
        name=factor.attrs.get("name", "custom"), window=factor.attrs.get("window", "NA"),
        source=data.source, start=str(score.index[0].date()), end=str(score.index[-1].date()),
        periods=periods, groups=groups, universe="沪深北，当日非 ST、正成交量且复权收盘价有效",
        returns="复权开盘价 T+1 到 T+1+N，不填补缺价，未扣费",
    )
    return AnalysisResult(config, score, bucket,
                          pd.concat(stats, names=["period", "date"]),
                          pd.concat(grouped, names=["period", "date"]))
