"""日线宽表、中信行业和逐日 ST。历史行业按月份键、当日交易日期精确取值。"""
from pathlib import Path
from io import BytesIO

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def wide(root, name):
    # 共享盘上逐列随机读数千列开销较大，整份宽表顺序读入后再解码。
    path = root / "local_huge_table" / f"{name}.parquet"
    df = pd.read_parquet(BytesIO(path.read_bytes()))
    df.index = pd.DatetimeIndex(df.index, name="date")
    if not df.index.is_monotonic_increasing or not df.index.is_unique or not df.columns.is_unique:
        raise ValueError(f"{name} 日期或代码轴异常")
    df.columns.name = "symbol"
    # 退市或全空列可能被 Arrow 恢复为 object，统一转数值后才做有限性检查。
    return df.loc[:, df.columns.str.endswith((".SH", ".SZ"))].astype("float64")


def industries(path, dates, codes):
    values = []
    with h5py.File(path, "r") as file:
        for date in dates:
            group = file[f"s_{date:%Y%m}"]
            dates_in_file = pd.to_datetime(group["axis1"][:], unit="ns")
            i = dates_in_file.get_loc(date)
            stocks = group["block0_items"].asstr()[:]
            row = pd.Series(group["block0_values"][i], index=stocks)
            values.append(row.reindex(codes).to_numpy())
    df = pd.DataFrame(values, index=dates, columns=codes)
    return df.where(df > 0)


def st_flags(folder, days, codes):
    flags = pd.DataFrame(False, index=days, columns=codes)
    known = pd.Series(False, index=days)
    for d in days:
        path = folder / f"{d:%Y-%m-%d}.parquet"
        if not path.is_file():
            if d.year >= 2026:
                raise FileNotFoundError(path)
            continue
        fields = ["S_INFO_WINDCODE", "is_ST", "TRADE_DT"]
        frame = pq.ParquetFile(path).read(columns=fields).to_pandas(ignore_metadata=True)
        if not pd.to_datetime(frame.TRADE_DT).eq(d).all():
            raise ValueError(f"{path} ST 交易日错误")
        status = frame.set_index("S_INFO_WINDCODE").is_ST.reindex(codes)
        flags.loc[d] = status.astype("boolean").fillna(True).to_numpy(dtype=bool)
        known.loc[d] = True
    return flags, known


def listed_60(close, days):
    """上市首个有报价的交易日记为第 1 日。后续停牌不重置上市年龄。"""
    seen = close.gt(0).cummax().shift(59, fill_value=False)
    return seen.loc[days]


def collect_daily(paths, days, codes):
    fields = ["price", "all_net", "trend_net", "close", "volume", "amount"]
    matrices = {k: np.full((len(days), len(codes)), np.nan) for k in fields}
    audit = []
    for i, path in enumerate(paths):
        frame = pd.read_parquet(path)
        if frame.empty:
            raise ValueError(f"{path} 无合格分钟记录")
        pos = codes.get_indexer(frame.index)
        valid = pos >= 0
        for field in fields:
            matrices[field][i, pos[valid]] = frame[field].to_numpy()[valid]
        audit.append(dict(valid_bars=len(frame), bad_bars=int(frame.excluded_rows.iloc[0]),
                          unmatched=int((~valid).sum()), thresholds=frame.threshold.count(),
                          no_trend=int((frame.threshold.notna() & frame.trend_minutes.eq(0)).sum())))
    return ({k: pd.DataFrame(v, index=days, columns=codes) for k,v in matrices.items()},
            pd.DataFrame(audit, index=days))


def float_shares(mv, raw_close):
    """流通市值单位为万元，未复权价格单位为元/股。"""
    shares = mv * 10000 / raw_close
    return shares.where((shares > 0) & np.isfinite(shares) & (raw_close > 0))


def load_market(root, close, days, paths, signals):
    codes = close.columns
    def aligned(name):
        return wide(root, name).loc[days].reindex(columns=codes)
    bars, audit = collect_daily(paths, days, codes)
    shares = float_shares(aligned("float_mv"), bars["close"])
    daily = dict(all_support=bars["all_net"] / shares, price=bars["price"],
                 trend_support=bars["trend_net"] / shares)
    flags, known = st_flags(root / "stock_adj_price/data_by_date", days, codes)
    amount = aligned("stock_amount") * 1000
    traded = amount.gt(0) & close.loc[days].gt(0)
    pool = traded & listed_60(close, days) & ~flags & bars["volume"].gt(0)
    op = aligned("stock_adj_open")
    op = op.where(traded & op.gt(0) & np.isfinite(op))
    mv = aligned("total_mv").loc[signals]
    industry = industries(root / "jcdev_h5/zx_ind1.h5", signals, codes)
    audit["st_known"] = known
    audit["st_excluded"] = (flags & bars["volume"].gt(0)).sum(axis=1)
    audit["pool"] = pool.sum(axis=1)
    audit["missing_shares"] = (pool & shares.isna()).sum(axis=1)
    audit["amount_checked"] = (bars["amount"].notna() & amount.notna()).sum(axis=1)
    audit["amount_diff_gt_1pct"] = ((bars["amount"]-amount).abs() > amount.abs()*.01).sum(axis=1)
    audit["industry_missing"] = (pool.loc[signals] & industry.isna()).sum(axis=1)
    audit["mv_missing"] = (pool.loc[signals] & ~mv.gt(0)).sum(axis=1)
    return daily, pool, op, mv, industry, audit
