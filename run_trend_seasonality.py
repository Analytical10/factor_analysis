"""对比原始趋势分钟和剔除开收盘时段后的净支撑量。"""
from datetime import datetime
import json
import numpy as np
import pandas as pd

from analysis import analyze_factor
from analysis.performance import curves, performance
from config import RESULTS_DIR
from data.market import float_shares, wide
from processing import neutralize, rolling_mean
from studies.trend_money.checks import check_results
from studies.trend_money.config import (
    ROOT, START, END, MARKETS, GROUPS, GROUP_COUNT, WINDOW, run_config,
)
from studies.trend_money.prepare import prepare_data
from studies.trend_money.reference import sample_masks
from studies.trend_money.seasonality import VERSIONS, EDGE, OUT, TOP, SECOND, GAP, WINS, build


def collect(files, data, float_mv):
    days, codes = data.open.index, data.open.columns
    matrices = {k: np.full(data.open.shape, np.nan) for k in [*VERSIONS, "close"]}
    diagnostics = []
    for date, file in zip(days, files, strict=True):
        frame = pd.read_parquet(file).set_index("symbol")
        ix = codes.get_indexer(frame.index)
        assert frame.index.is_unique and (ix >= 0).all() and file.name.startswith(f"{date:%Y%m%d}_")
        for key, buf in matrices.items():
            buf[days.get_loc(date), ix] = frame[key].to_numpy()
        for key in VERSIONS:
            n = frame[key + "_n"]
            assert n.gt(0).equals(frame[key].notna())
            diagnostics.append((date, key, n.count(), n.sum(), n.eq(0).sum()))
    diag = pd.DataFrame(diagnostics, columns=["date","version","valid","minutes","empty"])
    shares = float_shares(float_mv, pd.DataFrame(matrices.pop("close"), index=days, columns=codes))
    raw = {}
    for key, values in matrices.items():
        daily = pd.DataFrame(values, index=days, columns=codes) / shares
        if key == "V0":
            np.testing.assert_allclose(daily, data.daily_factors["trend_support"], rtol=1e-12, atol=1e-15)
        raw[key] = rolling_mean(daily, WINDOW).loc[data.calendar.index]
    return raw, diag


def evaluate(raw, data, common):
    calendar = data.calendar
    mv, ind = data.market_cap.loc[calendar.index], data.industry.loc[calendar.index]
    pool = data.eligible.loc[calendar.index].copy()
    if common:
        for x in raw.values():
            pool &= np.isfinite(x)
    scores, results, buckets = {}, {}, {}
    for key in VERSIONS:
        scores[key] = neutralize(raw[key], industry=ind, market_cap=mv, eligible=pool)
        # 用原始股票池作覆盖率分母。共同样本以外的分数在回归前已经置空。
        result = analyze_factor(scores[key], data, frequency="monthly", calendar=calendar,
                                groups=GROUP_COUNT, direction=1)
        results[key] = result.settled()
        buckets[key] = result.bucket
        assert results[key][[*GROUPS,"ic","rank_ic","spread"]].notna().all().all()
        if common:
            assert scores[key].notna().equals(scores["V0"].notna())
    checks = check_results(scores, mv, ind, pool, calendar, results)
    return results, scores, buckets, checks


def estimates(results):
    rows = {}
    for segment, mask in sample_masks(results["V0"]).items():
        ref = results["V0"].loc[mask]
        if ref.empty:
            continue
        baseline = performance(ref)
        for key, t in results.items():
            tab = t.loc[mask]
            row = performance(tab)
            row["first_month"], row["last_month"] = tab.month.iloc[0], tab.month.iloc[-1]
            row[GAP] = row[TOP] - row[SECOND]
            row[WINS] = int((tab[TOP] > tab[SECOND]).sum())
            row["increasing"] = bool((np.diff([row[k] for k in GROUPS]) > 0).all())
            row["avg_stocks"] = tab.n_factor.mean()
            for field in ["rank_ic","annual",TOP,"ir","mdd"]:
                row["delta_"+field] = row[field] - baseline[field]
            row["spread_wins"] = int((tab.spread > ref.spread).sum())
            rows[segment,key] = row
    return pd.DataFrame(rows).T.rename_axis(["period","version"]).infer_objects()


def paired_intervals(results):
    """按同一组月份配对，6 个月循环分块重抽，保留相邻月的相关性。"""
    ref = results["V0"]
    rng = np.random.default_rng(20261218)
    n = len(ref)
    starts = rng.integers(0, n, size=(5000, (n+5)//6))
    idx = ((starts[:,:,None]+np.arange(6))%n).reshape(len(starts),-1)[:,:n]
    rows = []
    for key in VERSIONS[1:]:
        for field in ["rank_ic","spread",TOP]:
            a, b = (x[field].to_numpy() for x in [results[key],ref])
            if field == "rank_ic":
                change = (a-b).mean()
                boot = (a-b)[idx].mean(1)
            else:
                def growth(x):
                    return np.expm1(np.log1p(x).mean(axis=-1)*12)
                change = growth(a)-growth(b)
                boot = growth(a[idx])-growth(b[idx])
            rows.append((key, field, change, *np.quantile(boot,[.025,.975])))
    return pd.DataFrame(rows, columns=["version","metric","delta","lo95","hi95"])


def save(folder, data, raw, diag, files):
    folder.mkdir(parents=True, exist_ok=False)
    config = run_config(ROOT, data.open.index, OUT, 8, int(data.quality.st_known.sum()))
    for key in ["daily_composite","monthly_composite","direction"]:
        config.pop(key)
    config.update(direction=f"{TOP} - Q1", edge_minutes=EDGE,
                  V0="前 5 日全时段成交量 P90，严格超过阈值才入选",
                  V1="保留原阈值，排除 09:25、09:30–09:39、14:50–14:59",
                  bootstrap="配对月份循环分块，块长 6，5000 次，种子 20261218，百分位区间")
    (folder/"config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8")
    pd.DataFrame({"cache_file":[p.name for p in files]},index=data.open.index).to_parquet(folder/"manifest.parquet")
    diag.to_parquet(folder/"minutes.parquet",index=False)
    data.calendar.to_parquet(folder/"schedule.parquet")
    pd.concat(raw,names=["version","signal"]).to_parquet(folder/"smoothed.parquet")
    for scope in ["native","common"]:
        results,scores,buckets,checks = evaluate(raw,data,scope=="common")
        summary = estimates(results)
        print(scope,summary.loc["full",["months","coverage","rank_ic","annual","ir","mdd",*GROUPS,GAP]].round(5).to_string(),flush=True)
        dst = folder/scope
        dst.mkdir()
        for name, pack in [("monthly",results),("scores",scores),("buckets",buckets),
                           ("curves",{k:curves(t) for k,t in results.items()})]:
            pd.concat(pack,names=["version","signal"]).to_parquet(dst/(name+".parquet"))
        summary.to_parquet(dst/"summary.parquet")
        paired_intervals(results).to_parquet(dst/"paired.parquet",index=False)
        checks.to_parquet(dst/"neutrality.parquet",index=False)
    from studies.trend_money.seasonality_report import report
    report(folder)


def run():
    data = prepare_data(ROOT,START,END)
    days, codes = data.open.index, data.open.columns
    files = build(days,data.paths)
    mv = wide(ROOT,"float_mv",MARKETS).loc[days].reindex(columns=codes)
    raw, diag = collect(files,data,mv)
    folder = RESULTS_DIR / f"trend_seasonality_{datetime.now():%Y%m%d_%H%M%S_%f}"
    print("保存至", folder, flush=True)
    save(folder,data,raw,diag,files)
    return folder


if __name__ == "__main__":
    run()

