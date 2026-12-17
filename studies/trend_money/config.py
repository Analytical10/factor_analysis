"""趋势资金研究口径，修改分钟算法后须升级缓存版本。"""
from pathlib import Path

ROOT = Path("Z:/")
START = "2020-01-02"
END = "2026-12-14"
CACHE = Path(__file__).resolve().parents[2] / ".trend_cache" / "v1"
LOOKBACK = 5
QUANTILE = 0.90
WINDOW = 20
WARMUP = LOOKBACK + WINDOW
MIN_LISTED_DAYS = 60
ST_REQUIRED_FROM = "2026-01-01"
MARKETS = (".SH", ".SZ")
LAST_PAPER_MONTH = "2024-04"
RELEASE_DATE = "2024-05-28"
GROUP_COUNT = 5
GROUPS = [f"Q{i}" for i in range(1, GROUP_COUNT + 1)]
DIRECTIONS = dict(all_support=1, price=-1, trend_support=1, composite=1)
NAMES = dict(all_support="全分钟净支撑量", price="趋势资金相对均价",
             trend_support="趋势资金净支撑量", composite="综合因子")


def run_config(root, days, cache, workers, st_days):
    """记录本次研究口径以及参与读写和计算的库版本。"""
    import h5py
    import numpy as np
    import pandas as pd
    import pyarrow

    return dict(source=str(root), start=str(days[0].date()), end=str(days[-1].date()),
                days=len(days), k=LOOKBACK, quantile=QUANTILE, quantile_method="linear", window=WINDOW,
                auction="09:25 量额合并入 09:30，保留后者收盘价，240 分钟含零成交",
                shares="float_mv 万元 × 10000 / 未复权分钟末收盘价",
                industry="jcdev_h5/zx_ind1.h5 的 s_YYYYMM 当日截面",
                neutralization="等权 OLS，行业固定效应 + ln(total_mv)，不缩尾",
                universe=f"沪深，日线首次有效收盘起满 {MIN_LISTED_DAYS} 个交易日，正成交，ST 有数据才剔除",
                st_days=st_days, direction={"price": DIRECTIONS["price"], "others": 1},
                daily_composite="当日原始两项在池内共同样本的 z 分数之差，仅供诊断，不进入回测",
                monthly_composite=f"先求两项{WINDOW}日完整均值，再分别中性化，取共同样本 z(净支撑量) − z(相对均价)",
                groups=GROUP_COUNT, returns="月末信号后首个交易日开盘至下次月末后首个交易日开盘，复权，未扣费",
                sample="买入月归属，重叠截至 2024-04，延伸自 2024-05，发布后以信号晚于 2024-05-28 为准",
                annualization="几何年化，月样本标准差 × sqrt(12)，IR=年化收益/年化波动，月末净值回撤",
                cache=str(cache), workers=workers, numpy=np.__version__, pandas=pd.__version__,
                pyarrow=pyarrow.__version__,h5py=h5py.__version__)
