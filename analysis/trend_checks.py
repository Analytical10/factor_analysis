"""复核真实样本和研究结果。独立按股票、按时刻重算，检查缓存的方向和单位。"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .monthly import GROUPS


def check_results(scores, mv, industry, pool, calendar, results):
    settled = calendar.dropna(subset=["sell"])
    assert (calendar.buy > calendar.index).all() and (settled.sell > settled.buy).all()
    assert (settled.sell.to_numpy() == calendar.buy.iloc[1:].to_numpy()).all()
    checks = []
    for name,table in results.items():
        assert table.index.equals(settled.index)
        for q in GROUPS:
            assert table[q+"_n"].le(table[q+"_size"]).all()
        np.testing.assert_array_equal(table[[q+"_size" for q in GROUPS]].sum(axis=1),table.n_factor)
        np.testing.assert_array_equal(table[[q+"_n" for q in GROUPS]].sum(axis=1),table.n_pair)
        assert not (scores[name].notna() & ~pool.loc[calendar.index]).any().any()
        if name == "composite":
            continue  # 共同样本合成可能改变两项各自回归时的有效股票集合。
        for date, y in scores[name].iterrows():
            y = y.dropna()
            if y.empty:
                continue
            x = np.log(mv.loc[date,y.index])
            groups = industry.loc[date,y.index]
            exposure = y.groupby(groups).mean().abs().max()
            corr = np.abs(((x-x.mean())*y).mean()) / max(x.std()*y.std(),1e-20)
            if exposure > 1e-9 or corr > 1e-8:
                raise ValueError(f"{date} {name} 中性化复核失败")
            checks.append(dict(signal=date,factor=name,n=len(y),max_industry_mean=exposure,abs_size_corr=corr))
    return pd.DataFrame(checks)


def check_source(root, paths, days):
    """从不同年份抽样。日成交量只在提供原始日线的日期检查。"""
    codes = ["000001.SZ","600519.SH","300750.SZ"]
    sample = pd.to_datetime(["20200102","20211231","20221230","20240430","20250630","20261214"])
    sample = sample.intersection(days)
    if not len(sample):
        sample = days[-1:]
    def read(name):
        frame = pd.read_parquet(root/"local_huge_table"/(name+".parquet"),columns=codes)
        frame.index = pd.to_datetime(frame.index)
        return frame
    float_mv, total_mv, amount = (read(k) for k in ("float_mv","total_mv","stock_amount"))
    checks = []
    for date in sample:
        i = days.get_loc(date)
        cached = pd.read_parquet(paths[i])
        raw = root/"stock_eod_price/data_by_date"/f"{date:%Y-%m-%d}.parquet"
        eod = pd.read_parquet(raw) if raw.is_file() else None
        path = root/"min_data"/f"{date:%Y%m%d}.parquet"
        cols = ["symbol","ts","Volume","Turnover","Close"]
        frame = pq.ParquetFile(path).read(columns=cols).to_pandas(ignore_metadata=True)
        frame = frame[frame.symbol.isin(codes)].sort_values("ts")
        for code,stock in frame.groupby("symbol"):
            if code not in cached.index:
                continue
            item = cached.loc[code]
            vol, amt = stock.Volume.sum(), stock.Turnover.sum()
            price = stock.Close.iloc[-1]
            np.testing.assert_allclose([item.volume,item.amount,item.close],[vol,amt,price],rtol=1e-10)
            shares = float_mv.loc[date,code]*10000/price
            if not 0 < shares <= total_mv.loc[date,code]*10000/price*1.001:
                raise ValueError(f"{date} {code} 股本或市值单位异常")
            row = dict(date=date,symbol=code,volume=vol,amount=amt,close=price,float_shares=shares,
                       amount_diff_yuan=amt-amount.loc[date,code]*1000,
                       volume_diff_shares=np.nan,close_diff=np.nan)
            if eod is not None:
                row.update(volume_diff_shares=vol-eod.loc[code,"S_DQ_VOLUME"]*100,
                           close_diff=price-eod.loc[code,"S_DQ_CLOSE"])
            checks.append(row)
    return pd.DataFrame(checks)
