"""按交易日读取共享盘分钟行情，只向本地缓存目录写入可恢复的日度统计。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from factors.trend_money import intraday, threshold

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".trend_cache" / "v1"
TIMES = np.r_[565, 570:690, 780:900]


def merge_bars(ts, symbols, close, volume, amount, date):
    """验证逐股时段和日期。乱序数据重新排序，缺失或重复时间戳整股当日剔除。"""
    start = np.datetime64(date, 'm')
    minutes = (ts.astype('datetime64[m]') - start).astype(np.int64)
    if (minutes < 0).any() or (minutes >= 1440).any():
        raise ValueError(f"{date} 分钟日期与文件名不符")
    codes, labels = symbols
    counts = np.bincount(codes, minlength=len(labels))
    good = counts == len(TIMES)
    ordered = good.all() and (codes[1:] >= codes[:-1]).all()
    if not ordered or not (minutes.reshape(-1, 241) == TIMES).all():
        idx = np.flatnonzero(good[codes])
        idx = idx[np.lexsort((minutes[idx], codes[idx]))]
        minutes, close, volume, amount = (x[idx] for x in (minutes, close, volume, amount))
    labels = labels[good]
    ok = (minutes.reshape(-1, 241) == TIMES).all(axis=1)
    c, v, a = (x.reshape(-1, 241) for x in (close, volume, amount))
    ok &= (np.isfinite(c[:, 1:]) & (c[:, 1:] > 0)).all(axis=1)
    for x in (v, a):
        ok &= (np.isfinite(x) & (x >= 0)).all(axis=1) & (x.sum(axis=1) > 0)
    v, a = (x[ok].astype(float, copy=False) for x in (v, a))
    for x in (v, a):
        x[:, 1] += x[:, 0]
    return labels[ok], c[ok, 1:].astype(float, copy=False), v[:, 1:], a[:, 1:], len(counts)-int(ok.sum())


def read_minutes(path):
    with pq.ParquetFile(path, pre_buffer=True) as f:
        t = f.read(columns=["ts", "symbol", "Close", "Volume", "Turnover"])
    sym = t["symbol"].combine_chunks().dictionary_encode()
    labels = pd.Index(sym.dictionary.to_pylist(), name="symbol")
    if sym.null_count or not labels.is_unique:
        raise ValueError(f"{path} 股票代码异常")
    return merge_bars(t["ts"].to_numpy(), (sym.indices.to_numpy(), labels),
                      *(t[k].to_numpy() for k in ("Close", "Volume", "Turnover")),
                      pd.Timestamp(path.stem).date())


def build_cache(source, days, cache=CACHE, workers=4):
    """签名包含前五日和当日的大小与修改时间。重跑只补缺失或已变化的日期。"""
    cache.mkdir(parents=True, exist_ok=True)
    files = [source / f"{d:%Y%m%d}.parquet" for d in days]
    stats = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in source.glob("????????.parquet")}
    signatures = [(str(p), *stats[p.name]) for p in files]
    outputs = []
    for i,p in enumerate(files):
        key = hashlib.sha256(repr(signatures[max(0,i-5):i+1]).encode()).hexdigest()[:16]
        outputs.append(cache / f"{p.stem}_{key}.parquet")
    missing = [i for i,p in enumerate(outputs) if not p.exists()]
    needed = sorted({j for i in missing for j in range(max(0,i-5),i+1)})
    print(f"分钟统计 {len(files)} 日，待算 {len(missing)} 日", flush=True)
    if not needed:
        return outputs
    started = time.monotonic()
    history = deque(maxlen=5)
    def process(job):
        i, day, prev = job
        labels, c, v, a, skipped = day
        if i >= 5:
            aligned = []
            for codes, values in prev:
                pos = codes.get_indexer(labels)
                m = np.full_like(v, np.nan)
                m[pos >= 0] = values[pos[pos >= 0]]
                aligned.append(m)
            cutoff = threshold(aligned)
        else:
            cutoff = np.full(len(labels), np.nan)
        out = intraday(c, v, a, cutoff)
        out.index = labels
        out["excluded_rows"] = skipped
        dest = outputs[i]
        temp = dest.with_suffix(f".{os.getpid()}.tmp")
        out.to_parquet(temp)
        temp.replace(dest)
        return i, len(out), skipped

    pa.set_cpu_count(min(8, os.cpu_count() or 1))
    with ThreadPoolExecutor(workers) as io, ThreadPoolExecutor(workers) as cpu:
        pending, tasks = {}, deque()
        missing = set(missing)
        done = 0
        def report(future):
            nonlocal done
            i,n,skipped = future.result()
            done += 1
            if done in (1, 6) or done % 40 == 0 or done == len(missing):
                print(f"{done}/{len(missing)} {files[i].stem} 有效 {n} 排除 {skipped} "
                      f"耗时 {time.monotonic()-started:.1f}s", flush=True)
        for k,i in enumerate(needed):
            for j in needed[k:k+workers]:
                if j not in pending:
                    pending[j] = io.submit(read_minutes, files[j])
            day = pending.pop(i).result()
            if i in missing:
                tasks.append(cpu.submit(process, (i, day, list(history))))
            history.append((day[0], day[2]))
            if len(tasks) >= workers:
                report(tasks.popleft())
        for task in tasks:
            report(task)
    return outputs


if __name__ == "__main__":
    dates = pd.read_parquet("Z:/local_huge_table/stock_adj_open.parquet",
                            columns=["000001.SZ"]).index
    build_cache(Path("Z:/min_data"), pd.DatetimeIndex(dates)[pd.DatetimeIndex(dates) >= "2020-01-02"])
