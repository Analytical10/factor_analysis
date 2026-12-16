"""按日读取复权行情。所有矩阵共用同一条交易日轴，禁止填补缺价。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import DATA_DIR, END_DATE, START_DATE

FIELDS = {
    "TRADE_DT": "date", "S_INFO_WINDCODE": "symbol",
    "S_DQ_ADJOPEN": "open", "S_DQ_ADJHIGH": "high",
    "S_DQ_ADJLOW": "low", "S_DQ_ADJCLOSE": "close",
    "S_DQ_VOLUME": "volume", "S_DQ_AMOUNT": "amount", "is_ST": "is_st",
}


@dataclass
class MarketData:
    """每张表的行是交易日，列是带市场后缀的股票代码。"""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    amount: pd.DataFrame
    is_st: pd.DataFrame
    eligible: pd.DataFrame
    source: str


def read_day(path):
    """只读所需列，保留以物理索引形式存储的股票代码。"""
    with pq.ParquetFile(path) as file:
        missing = set(FIELDS) - set(file.schema_arrow.names)
        if missing:
            raise ValueError(f"{path.name} 缺字段 {sorted(missing)}")
        table = file.read(columns=list(FIELDS))
    df = table.to_pandas(ignore_metadata=True).rename(columns=FIELDS)
    df["date"] = pd.to_datetime(df.date.astype(str), errors="raise")
    if df.empty or not df.date.eq(pd.Timestamp(path.stem)).all():
        raise ValueError(f"{path.name} 文件为空或交易日与文件名不一致")
    df["symbol"] = df.symbol.astype("string").str.strip()
    if df.symbol.isna().any() or df.symbol.eq("").any() or df.symbol.duplicated().any():
        raise ValueError(f"{path.name} 股票代码缺失或重复")
    # 与 pandas 从 Parquet 恢复列名使用的字符串类型一致，不转换为数字。
    df["symbol"] = df.symbol.astype(str)
    return df


def load_data(start_date=START_DATE, end_date=END_DATE, data_dir=DATA_DIR):
    """含首尾日期。文件日期的有序并集作为日历，不额外补周末或节假日。"""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"找不到行情目录 {root}，请检查共享盘或 config.py")
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start > end:
        raise ValueError("起始日期晚于结束日期")
    files = [p for p in sorted(root.glob("????-??-??.parquet"))
             if start <= pd.Timestamp(p.stem) <= end]
    if not files:
        raise ValueError(f"{root} 在所选日期范围内没有日线文件")

    raw = pd.concat([read_day(p) for p in files], ignore_index=True)
    rows = raw.set_index(["date", "symbol"])
    # 先按所有日期对齐，再剔除不属于目标市场的列，保留全市场缺价的日期。
    symbols = rows.index.get_level_values("symbol").unique()
    codes = symbols[symbols.str.endswith((".SH", ".SZ", ".BJ"))].sort_values()
    if len(codes) == 0:
        raise ValueError("没有沪深北股票，请检查股票代码后缀")

    def wide(field):
        """原始空值和无穷大一律视作缺失。"""
        x = pd.to_numeric(rows[field], errors="raise").astype(float)
        return x.where(np.isfinite(x)).unstack("symbol").reindex(columns=codes)

    volume = wide("volume")
    traded = volume.gt(0)
    st = rows["is_st"].astype("boolean").unstack("symbol").reindex(columns=codes)

    def price(field):
        # 停牌日可能沿用旧报价。禁用其价格，避免误当作可成交的开盘价。
        x = wide(field)
        return x.where(traded & x.gt(0))

    close = price("close")
    # ST 只限制打分日的入池资格，未来变为 ST 不改变今天的分组和价格标签。
    eligible = traded & close.notna() & st.eq(False).fillna(False).astype(bool)
    return MarketData(
        open=price("open"), high=price("high"), low=price("low"), close=close,
        volume=volume, amount=wide("amount"), is_st=st, eligible=eligible,
        source=str(root.resolve()),
    )
