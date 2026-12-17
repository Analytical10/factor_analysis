"""日线宽表、行业、股本与股票池筛选条件。"""
from io import BytesIO

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def wide(root, name, suffixes=(".SH", ".SZ")):
    # 共享盘上逐列随机读数千列开销较大，整份宽表顺序读入后再解码。
    path = root / "local_huge_table" / f"{name}.parquet"
    df = pd.read_parquet(BytesIO(path.read_bytes()))
    df.index = pd.DatetimeIndex(df.index, name="date")
    if not df.index.is_monotonic_increasing or not df.index.is_unique or not df.columns.is_unique:
        raise ValueError(f"{name} 日期或代码轴异常")
    df.columns.name = "symbol"
    # 退市或全空列可能被 Arrow 恢复为 object，统一转数值后才做有限性检查。
    return df.loc[:, df.columns.str.endswith(suffixes)].astype("float64")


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


def st_flags(folder, days, codes, *, required_from=None):
    flags = pd.DataFrame(False, index=days, columns=codes)
    known = pd.Series(False, index=days)
    for d in days:
        path = folder / f"{d:%Y-%m-%d}.parquet"
        if not path.is_file():
            if required_from is not None and d >= pd.Timestamp(required_from):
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


def float_shares(mv, raw_close):
    """流通市值单位为万元，未复权价格单位为元/股。"""
    shares = mv * 10000 / raw_close
    return shares.where((shares > 0) & np.isfinite(shares) & (raw_close > 0))


def listed_for(close, days, min_days):
    """上市首个有效收盘日记为第 1 日，停牌不重置年龄。"""
    if type(min_days) is not int or min_days < 1:
        raise ValueError("min_days 必须是正整数")
    return close.gt(0).cummax().shift(min_days - 1, fill_value=False).loc[days]
