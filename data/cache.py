"""按日期缓存分钟统计，调用方负责为不同算法选择独立的版本目录。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import time

from .minute import read_minutes


def build_minute_cache(source, days, *, compute, lookback, cache, workers=4, history_item=None):
    """compute(minute_data, history) 返回当日表，history 只包含此前交易日。

    history_item 可将历史日投影为需要的字段，默认保留整个交易日。
    源文件路径、大小和修改时间共同决定缓存键。
    """
    if type(lookback) is not int or lookback < 0 or type(workers) is not int or workers < 1:
        raise ValueError("lookback 必须为非负整数，workers 必须为正整数")
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("交易日必须唯一且递增")
    cache.mkdir(parents=True, exist_ok=True)
    files = [source / f"{d:%Y%m%d}.parquet" for d in days]
    stats = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in source.glob("????????.parquet")}
    for path in files:
        if path.name not in stats:
            raise FileNotFoundError(path)
    signatures = [(str(p), *stats[p.name]) for p in files]
    outputs = []
    for i, p in enumerate(files):
        key = hashlib.sha256(repr(signatures[max(0, i - lookback):i + 1]).encode()).hexdigest()[:16]
        outputs.append(cache / f"{p.stem}_{key}.parquet")
    missing = [i for i, p in enumerate(outputs) if not p.exists()]
    needed = sorted({j for i in missing for j in range(max(0, i - lookback), i + 1)})
    print(f"分钟统计 {len(files)} 日，待算 {len(missing)} 日", flush=True)
    if not needed:
        return outputs
    started = time.monotonic()
    history = deque(maxlen=lookback)

    def process(job):
        i, minute_data, past_data = job
        daily_stats = compute(minute_data, past_data)
        dest = outputs[i]
        temp = dest.with_suffix(f".{os.getpid()}.tmp")
        try:
            daily_stats.to_parquet(temp)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
        return i, len(daily_stats)

    with ThreadPoolExecutor(workers) as io, ThreadPoolExecutor(workers) as cpu:
        pending, tasks = {}, deque()
        missing = set(missing)
        done = 0

        def report(future):
            nonlocal done
            i, n = future.result()
            done += 1
            if done in (1, lookback + 1) or done % 40 == 0 or done == len(missing):
                print(f"{done}/{len(missing)} {files[i].stem} 有效 {n} "
                      f"耗时 {time.monotonic()-started:.1f}s", flush=True)

        for k, i in enumerate(needed):
            for j in needed[k:k+workers]:
                if j not in pending:
                    pending[j] = io.submit(read_minutes, files[j])
            minute_data = pending.pop(i).result()
            if i in missing:
                tasks.append(cpu.submit(process, (i, minute_data, tuple(history))))
            if lookback:
                history.append(minute_data if history_item is None else history_item(minute_data))
            if len(tasks) >= workers:
                report(tasks.popleft())
        for task in tasks:
            report(task)
    return outputs
