"""沿用原始趋势分钟阈值，比较剔除开收盘时段前后的净支撑量。"""
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pandas as pd

from data.minute import read_minutes
from .config import CACHE, GROUPS, ROOT
from .factors import support

EDGE = 10
VERSIONS = ["V0", "V1"]
OUT = CACHE.parent / f"trend_seasonality_edge{EDGE}_v1"
TOP, SECOND = GROUPS[-1], GROUPS[-2]
GAP = f"{TOP}_{SECOND}".lower()
WINS = f"{TOP}_wins".lower()


def calculate(stats, vol, close):
    """V0 直接用原始缓存。V1 仅改变当日入选分钟，重算均价及净量。"""
    valid = stats.threshold.notna()
    selected = vol > stats.threshold.to_numpy()[:, None]
    np.testing.assert_array_equal(selected.sum(axis=1), stats.trend_minutes)
    selected[:, :EDGE + 1] = False  # 独立的 09:25 和开盘后十分钟
    selected[:, -EDGE:] = False
    return pd.DataFrame({
        "close": stats.close,
        "V0": stats.trend_net,
        "V0_n": stats.trend_minutes.where(valid),
        "V1": support(close, vol, selected),
        "V1_n": np.where(valid, selected.sum(axis=1), np.nan),
    }, index=stats.index)


def build(days, paths, workers=8):
    """原始缓存名已标记当日及前五日的数据版本，只补算缺失的交易日。"""
    OUT.mkdir(exist_ok=True, parents=True)
    files = [OUT / path.name for path in paths]
    missing = [(day, src, dst) for day, src, dst in zip(days, paths, files, strict=True)
               if not dst.exists()]

    def process(job):
        day, src, dst = job
        stats = pd.read_parquet(src, columns=["threshold", "trend_net", "close", "trend_minutes"])
        bars = read_minutes(ROOT / "min_data" / f"{day:%Y%m%d}.parquet")
        ix = bars.codes.get_indexer(stats.index)
        assert stats.index.is_unique and (ix >= 0).all()
        np.testing.assert_array_equal(stats.close, bars.close[ix, -1])
        result = calculate(stats, bars.volume[ix], bars.close[ix])
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        try:
            result.rename_axis("symbol").reset_index().to_parquet(tmp, index=False)
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(process, missing), 1):
            if i % 50 == 0 or i == len(missing):
                print(f"开收盘对照 {i}/{len(missing)} 日", flush=True)
    return files

