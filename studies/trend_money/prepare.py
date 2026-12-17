"""数据准备入口。按交易日对齐分钟统计、行情、股票池与月末风险暴露。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import monthly_schedule
from data.cache import build_minute_cache
from data.market import float_shares, industries, listed_for, st_flags, wide
from .config import CACHE, LOOKBACK, MARKETS, MIN_LISTED_DAYS, ST_REQUIRED_FROM, WARMUP
from .factors import daily_factors as compute_daily_factors, minute_statistics


@dataclass
class StudyData:
    daily_factors: dict[str, pd.DataFrame]
    eligible: pd.DataFrame
    open: pd.DataFrame
    market_cap: pd.DataFrame
    industry: pd.DataFrame
    calendar: pd.DataFrame
    quality: pd.DataFrame
    paths: list[Path]

    # 旧研究脚本仍可通过原属性读取结果。
    @property
    def daily(self):
        return self.daily_factors

    @property
    def audit(self):
        return self.quality


def prepare_data(root, start, end, cache=CACHE, workers=4):
    """日线确定交易日和股票顺序。上市年龄使用区间开始前的完整收盘历史。"""
    adj_close = wide(root, "stock_adj_close", MARKETS)
    days = adj_close.loc[start:end].index
    codes = adj_close.columns
    calendar = monthly_schedule(days, warmup=WARMUP)
    if len(calendar) < 2:
        raise ValueError("至少需两个已完成的月末信号和各自的下一交易日")
    signal_dates = calendar.index

    def aligned(name):
        return wide(root, name, MARKETS).loc[days].reindex(columns=codes)

    # 分钟统计按日缓存。反推流通股本用未复权末价，持有期收益用复权开盘价。
    cache_paths = build_cache(root / "min_data", days, cache, workers)
    daily_features, quality = collect_daily(cache_paths, days, codes)
    shares = float_shares(aligned("float_mv"), daily_features["close"])
    daily_factors = compute_daily_factors(daily_features, shares)

    # 股票池只限制信号日的选股，未来是否可成交单独判断。
    is_st, st_known = st_flags(root / "stock_adj_price/data_by_date", days, codes,
                               required_from=ST_REQUIRED_FROM)
    amount = aligned("stock_amount") * 1000
    traded = amount.gt(0) & adj_close.loc[days].gt(0)
    listed_long_enough = listed_for(adj_close, days, MIN_LISTED_DAYS)
    eligible = traded & listed_long_enough & ~is_st & daily_features["volume"].gt(0)
    adj_open = aligned("stock_adj_open")
    adj_open = adj_open.where(traded & adj_open.gt(0) & np.isfinite(adj_open))

    # 行业和总市值仅用于月末截面回归。
    market_cap = aligned("total_mv").loc[signal_dates]
    industry = industries(root / "jcdev_h5/zx_ind1.h5", signal_dates, codes)
    quality["st_known"] = st_known
    quality["st_excluded"] = (is_st & daily_features["volume"].gt(0)).sum(axis=1)
    quality["pool"] = eligible.sum(axis=1)
    quality["missing_shares"] = (eligible & shares.isna()).sum(axis=1)
    quality["amount_checked"] = (daily_features["amount"].notna() & amount.notna()).sum(axis=1)
    quality["amount_diff_gt_1pct"] = ((daily_features["amount"] - amount).abs() > amount.abs() * .01).sum(axis=1)
    quality["industry_missing"] = (eligible.loc[signal_dates] & industry.isna()).sum(axis=1)
    quality["mv_missing"] = (eligible.loc[signal_dates] & ~market_cap.gt(0)).sum(axis=1)
    return StudyData(daily_factors=daily_factors, eligible=eligible, open=adj_open, market_cap=market_cap,
                     industry=industry, calendar=calendar, quality=quality, paths=cache_paths)


def build_cache(source, days, cache=CACHE, workers=4):
    # 历史窗口只用代码与成交量，不保留整日价额。
    return build_minute_cache(source, days, compute=minute_statistics, lookback=LOOKBACK,
                              history_item=lambda minute_data: (minute_data.codes, minute_data.volume),
                              cache=cache, workers=workers)


def collect_daily(paths, days, codes):
    """把每天按股票存放的缓存展开为日期 × 股票矩阵，同时统计缺失情况。"""
    fields = ["price", "all_net", "trend_net", "close", "volume", "amount"]
    matrices = {k: np.full((len(days), len(codes)), np.nan) for k in fields}
    quality_rows = []
    for i, path in enumerate(paths):
        frame = pd.read_parquet(path)
        if frame.empty:
            raise ValueError(f"{path} 无合格分钟记录")
        positions = codes.get_indexer(frame.index)
        valid = positions >= 0
        for field in fields:
            matrices[field][i, positions[valid]] = frame[field].to_numpy()[valid]
        quality_rows.append(dict(
            valid_bars=len(frame), bad_bars=int(frame.excluded_rows.iloc[0]),
            unmatched=int((~valid).sum()), thresholds=frame.threshold.count(),
            no_trend=int((frame.threshold.notna() & frame.trend_minutes.eq(0)).sum()),
        ))
    return ({k: pd.DataFrame(v, index=days, columns=codes) for k, v in matrices.items()},
            pd.DataFrame(quality_rows, index=days))
