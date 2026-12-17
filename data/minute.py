"""逐日分钟行情清洗，矩阵按股票 × 分钟排列。"""
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TIMES = np.r_[565, 570:690, 780:900]


class MinuteData(NamedTuple):
    """单个交易日的行情。三个矩阵的行与 codes 对齐，列为 240 个交易分钟。"""

    codes: pd.Index
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    skipped: int


def merge_bars(ts, symbols, close, volume, amount, date) -> MinuteData:
    """验证逐股时段和日期。乱序数据重新排序，缺失或重复时间戳整股当日剔除。"""
    start = np.datetime64(date, 'm')
    minutes = (ts.astype('datetime64[m]') - start).astype(np.int64)
    if (minutes < 0).any() or (minutes >= 1440).any():
        raise ValueError(f"{date} 分钟日期与文件名不符")
    symbol_ids, codes = symbols
    row_counts = np.bincount(symbol_ids, minlength=len(codes))
    complete = row_counts == len(TIMES)
    in_order = complete.all() and (symbol_ids[1:] >= symbol_ids[:-1]).all()
    if not in_order or not (minutes.reshape(-1, 241) == TIMES).all():
        row_order = np.flatnonzero(complete[symbol_ids])
        row_order = row_order[np.lexsort((minutes[row_order], symbol_ids[row_order]))]
        minutes, close, volume, amount = (values[row_order] for values in (minutes, close, volume, amount))
    codes = codes[complete]
    valid = (minutes.reshape(-1, 241) == TIMES).all(axis=1)
    close, volume, amount = (values.reshape(-1, 241) for values in (close, volume, amount))
    valid &= (np.isfinite(close[:, 1:]) & (close[:, 1:] > 0)).all(axis=1)
    for values in (volume, amount):
        valid &= (np.isfinite(values) & (values >= 0)).all(axis=1) & (values.sum(axis=1) > 0)
    volume, amount = (values[valid].astype(float, copy=False) for values in (volume, amount))
    for values in (volume, amount):
        values[:, 1] += values[:, 0]
    return MinuteData(
        codes=codes[valid],
        close=close[valid, 1:].astype(float, copy=False),
        volume=volume[:, 1:],
        amount=amount[:, 1:],
        skipped=len(row_counts) - int(valid.sum()),
    )


def read_minutes(path) -> MinuteData:
    with pq.ParquetFile(path, pre_buffer=True) as file:
        table = file.read(columns=["ts", "symbol", "Close", "Volume", "Turnover"])
    symbols = table["symbol"].combine_chunks().dictionary_encode()
    codes = pd.Index(symbols.dictionary.to_pylist(), name="symbol")
    if symbols.null_count or not codes.is_unique:
        raise ValueError(f"{path} 股票代码异常")
    return merge_bars(table["ts"].to_numpy(), (symbols.indices.to_numpy(), codes),
                      *(table[field].to_numpy() for field in ("Close", "Volume", "Turnover")),
                      pd.Timestamp(path.stem).date())


def align_history(history, codes):
    """按当天股票顺序重排历史矩阵，历史缺股留空。"""
    for past_codes, values in history:
        positions = past_codes.get_indexer(codes)
        valid = positions >= 0
        aligned = np.full((len(codes), values.shape[1]), np.nan)
        aligned[valid] = values[positions[valid]]
        yield aligned
