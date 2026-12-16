"""运行 python view_min_data.py，可选在命令末尾指定另一个 Parquet 文件路径。"""

import sys
from pathlib import Path

import pandas as pd


SOURCE = Path(r"Z:\min_data\20261214.parquet")
PAGE_SIZE = 20


def browse(path):
    data = pd.read_parquet(path, engine="pyarrow")
    print(f"{path} 共 {len(data):,} 行、{len(data.columns)} 列，股票代码数 {data['symbol'].nunique():,}。")
    if data.empty:
        return
    view, label, page = data, "全部股票", 1
    while True:
        pages = (len(view) + PAGE_SIZE - 1) // PAGE_SIZE
        start = (page - 1) * PAGE_SIZE
        end = min(start + PAGE_SIZE, len(view))
        print(f"\n{label}  第 {page:,}/{pages:,} 页  第 {start+1:,}–{end:,} 行，共 {len(view):,} 行")
        print(view.iloc[start:end].to_string(index=False, max_cols=None, float_format=str))
        print("回车下一页 | p 上一页 | 数字跳页 | 股票代码筛选（如 000001.SZ）| a 全部 | q 退出")
        try:
            cmd = input("> ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd == "Q":
            break
        if cmd in ("", "N"):
            page = min(pages, page + 1)
        elif cmd == "P":
            page = max(1, page - 1)
        elif cmd == "A":
            view, label, page = data, "全部股票", 1
        elif cmd.isdecimal():
            if 1 <= int(cmd) <= pages:
                page = int(cmd)
            else:
                print(f"请输入 1 到 {pages} 之间的页码。筛选股票时请带上 .SZ 或 .SH。")
        else:
            selected = data.loc[data["symbol"] == cmd]
            if selected.empty:
                print("未找到该代码，请确认市场后缀，例如 000001.SZ。")
            else:
                view, label, page = selected, cmd, 1


if __name__ == "__main__":
    browse(Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE)
