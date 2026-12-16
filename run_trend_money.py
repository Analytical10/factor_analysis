"""在 quant_env 运行本文件。日线研究入口 main.py 保持不变。"""
import argparse
from datetime import datetime
from pathlib import Path
import json

import pandas as pd
import numpy as np
import pyarrow
import h5py

from config import RESULTS_DIR
from data.trend_minutes import build_cache, CACHE
from data.trend_market import wide, load_market
from factors.trend_money import monthly_scores, composite
from analysis.monthly import schedule, evaluate, summaries, curves, PAPER, PAPER_YEAR
from analysis.trend_report import report
from analysis.trend_checks import check_results, check_source


def run(root=Path("Z:/"), start="2020-01-02", end="2026-12-14", workers=4,
        output=RESULTS_DIR, cache=CACHE):
    close = wide(root, "stock_adj_close")
    days = close.loc[start:end].index
    cal = schedule(days)
    if len(cal) < 2:
        raise ValueError("至少需两个已完成的月末信号和各自的下一交易日")
    paths = build_cache(root / "min_data", days, cache=cache, workers=workers)
    print("正在对齐行业、ST、上市年龄、股本和开盘价", flush=True)
    daily,pool,op,mv,industry,audit = load_market(root,close,days,paths,cal.index)
    scores = monthly_scores(daily,pool,mv,industry)
    buckets, results = evaluate(scores,pool,op,cal)
    exposures = check_results(scores,mv,industry,pool,cal,results)
    source_checks = check_source(root,paths,days)
    summary, years = summaries(results)
    print(summary.round(4).to_string(),flush=True)
    # 仅作为日内信号诊断。研报综合分数必须先做 20 日平滑和中性化，再合成。
    daily["composite"] = composite(daily["price"].where(pool),daily["trend_support"].where(pool))
    folder = output / f"trend_money_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True,exist_ok=False)
    config = dict(source=str(root),start=str(days[0].date()),end=str(days[-1].date()),
                  days=len(days),k=5,quantile=.90,quantile_method="linear",window=20,
                  auction="09:25 量额合并入 09:30，保留后者收盘价，240 分钟含零成交",
                  shares="float_mv 万元 × 10000 / 未复权分钟末收盘价",
                  industry="jcdev_h5/zx_ind1.h5 的 s_YYYYMM 当日截面",
                  neutralization="等权 OLS，行业固定效应 + ln(total_mv)，不缩尾",
                  universe="沪深，日线首次有效收盘起满 60 个交易日，正成交，ST 有数据才剔除",
                  st_days=int(audit.st_known.sum()),direction={"price":-1,"others":1},
                  daily_composite="当日原始两项在池内共同样本的 z 分数之差，仅供诊断，不进入回测",
                  monthly_composite="先求两项20日完整均值，再分别中性化，取共同样本 z(净支撑量) − z(相对均价)",
                  groups=5,returns="月末信号后首个交易日开盘至下次月末后首个交易日开盘，复权，未扣费",
                  sample="买入月归属，重叠截至 2024-04，延伸自 2024-05，发布后以信号晚于 2024-05-28 为准",
                  annualization="几何年化，月样本标准差 × sqrt(12)，IR=年化收益/年化波动，月末净值回撤",
                  cache=str(cache),workers=workers,numpy=np.__version__,pandas=pd.__version__,
                  pyarrow=pyarrow.__version__,h5py=h5py.__version__)
    (folder/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame({"cache_file":[p.name for p in paths]},index=days).to_csv(folder/"cache_manifest.csv")
    audit.to_csv(folder/"quality.csv")
    exposures.to_csv(folder/"neutrality.csv",index=False)
    source_checks.to_csv(folder/"source_checks.csv",index=False)
    cal.to_csv(folder/"schedule.csv")
    pool.loc[cal.index].to_parquet(folder/"eligible.parquet")
    for name in daily:
        daily[name].to_parquet(folder/f"daily_{name}.parquet")
        scores[name].to_parquet(folder/f"factor_{name}.parquet")
        buckets[name].to_parquet(folder/f"bucket_{name}.parquet")
    pd.concat(results,names=["factor","signal"]).to_parquet(folder/"monthly.parquet")
    pd.concat({k:curves(t) for k,t in results.items()},names=["factor","signal"]).to_parquet(folder/"curves.parquet")
    summary.to_csv(folder/"summary.csv")
    years.to_csv(folder/"yearly.csv")
    overlap = summary.loc["overlap",PAPER.columns]
    pd.concat({"paper":PAPER,"overlap":overlap,"difference":overlap-PAPER},
              names=["source","factor"]).to_csv(folder/"comparison.csv")
    local_year = years.loc["composite"].xs("overlap",level="sample",drop_level=True) if "overlap" in years.index.get_level_values("sample") else PAPER_YEAR.iloc[:0]
    local_year = local_year[PAPER_YEAR.columns]
    pd.concat({"paper":PAPER_YEAR,"local":local_year,"difference":local_year-PAPER_YEAR},
              names=["source","year"]).to_csv(folder/"comparison_year.csv")
    report(folder,results,summary,years,audit)
    print("结果保存在", folder,flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("Z:/"))
    parser.add_argument("--start",default="2020-01-02")
    parser.add_argument("--end",default="2026-12-14")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path,default=RESULTS_DIR)
    run(**vars(parser.parse_args()))
