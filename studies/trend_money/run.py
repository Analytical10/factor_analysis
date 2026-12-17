"""从 run() 开始阅读。数据处理见 prepare.py，所有因子公式见 factors.py。"""
from datetime import datetime
import json

import pandas as pd

from analysis import analyze_factor
from analysis.performance import curves
from config import RESULTS_DIR
from .checks import check_results, check_source
from .config import CACHE, DIRECTIONS, END, GROUP_COUNT, ROOT, START, run_config
from .factors import composite, monthly_scores as compute_monthly_scores
from .prepare import prepare_data
from .reference import summaries, write_comparisons
from .report import report


def run(root=ROOT, start=START, end=END, workers=4, output=RESULTS_DIR, cache=CACHE):
    data = prepare_data(root, start, end, cache=cache, workers=workers)
    monthly_scores = compute_monthly_scores(
        data.daily_factors, data.eligible, data.market_cap, data.industry
    )
    buckets, results = evaluate(monthly_scores, data, data.calendar)

    exposures = check_results(monthly_scores, data.market_cap, data.industry, data.eligible, data.calendar, results)
    source_checks = check_source(root, data.paths, data.open.index)
    config = run_config(root, data.open.index, cache, workers, int(data.quality.st_known.sum()))
    folder = output / f"trend_money_{datetime.now():%Y%m%d_%H%M%S_%f}"
    save_results(folder, config, data, monthly_scores, buckets, results, exposures, source_checks)
    print("结果保存在", folder, flush=True)
    return folder


def evaluate(monthly_scores, market, calendar):
    """四个因子使用同一调仓日历。只对已平仓的月份统计收益。"""
    buckets, results = {}, {}
    for name, score in monthly_scores.items():
        result = analyze_factor(score, market, frequency="monthly", calendar=calendar,
                                groups=GROUP_COUNT, direction=DIRECTIONS[name])
        buckets[name] = result.bucket
        results[name] = result.settled()
    return buckets, results


def save_results(folder, config, data, monthly_scores, buckets, results, exposures, source_checks):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = pd.DataFrame({"cache_file": [p.name for p in data.paths]}, index=data.open.index)
    manifest.to_csv(folder / "cache_manifest.csv")
    data.quality.to_csv(folder / "quality.csv")
    exposures.to_csv(folder / "neutrality.csv", index=False)
    source_checks.to_csv(folder / "source_checks.csv", index=False)
    data.calendar.to_csv(folder / "schedule.csv")
    data.eligible.loc[data.calendar.index].to_parquet(folder / "eligible.parquet")

    # 日度综合值只供诊断，正式回测已使用月末综合分数。
    daily_factors = data.daily_factors.copy()
    daily_factors["composite"] = composite(
        daily_factors["price"].where(data.eligible), daily_factors["trend_support"].where(data.eligible)
    )
    for name in daily_factors:
        daily_factors[name].to_parquet(folder / f"daily_{name}.parquet")
        monthly_scores[name].to_parquet(folder / f"factor_{name}.parquet")
        buckets[name].to_parquet(folder / f"bucket_{name}.parquet")

    names = ["factor", "signal"]
    pd.concat(results, names=names).to_parquet(folder / "monthly.parquet")
    factor_curves = {key: curves(table) for key, table in results.items()}
    pd.concat(factor_curves, names=names).to_parquet(folder / "curves.parquet")
    summary, years = summaries(results)
    print(summary.round(4).to_string(), flush=True)
    summary.to_csv(folder / "summary.csv")
    years.to_csv(folder / "yearly.csv")
    write_comparisons(folder, summary, years)
    report(folder, results, summary, years, data.quality)
