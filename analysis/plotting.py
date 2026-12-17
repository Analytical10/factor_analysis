"""非重叠月度回测曲线。"""
from pathlib import Path
import os
import sys

# 直接调用 Miniforge 解释器时不会执行 conda activate，绘图依赖的 MKL 需要此路径。
_bin = Path(sys.prefix) / "Library" / "bin"
if os.name == "nt" and _bin.is_dir():
    os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .performance import curves, group_columns


def plot_monthly(t, path, *, direction=1, boundary=None):
    """绘制月度分组、方向调整后的多空净值、累计 IC 和回撤。"""
    if t.empty:
        raise ValueError("需要至少一个已平仓月份才能绘图")
    groups = group_columns(t)
    spread_label = f"{groups[0]} − {groups[-1]}" if direction == -1 else f"{groups[-1]} − {groups[0]}"
    group_title = "五组净值" if len(groups) == 5 else "分组净值"
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Microsoft YaHei","SimHei","Noto Sans CJK SC","SimSun"] if f in available), "DejaVu Sans")
    with plt.rc_context({"font.family":font,"axes.unicode_minus":False,"font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#d3dfe3",
                         "axes.titleweight":"bold","axes.titlecolor":"#14344b","ytick.color":"#526679",
                         "xtick.color":"#526679"}):
        fig, axes = plt.subplots(2,2,figsize=(12,5.9),layout="constrained")
        c = curves(t)
        x = np.arange(len(t)+1)
        series = [groups,["spread"],["cum_ic","cum_rank_ic"],["drawdown"]]
        colors = [["#b25037","#dc9d59","#899aa9","#43929a","#153e6c"] if len(groups) == 5 else plt.cm.viridis(np.linspace(.1, .9, len(groups))),
                  ["#006e69"],["#244878","#0c9881"],["#b25037"]]
        titles = [f"{group_title}  ·  {groups[0]} 低分，{groups[-1]} 高分","多空净值  ·  "+spread_label,
                  "累计 IC  ·  保留原始方向","多空回撤  ·  月频"]
        ticks = np.unique(np.linspace(1,len(t),min(6,len(t)),dtype=int))
        for j,ax in enumerate(axes.flat):
            ax.set_title(titles[j],loc="left",pad=11)
            ax.grid(axis="y",color="#e4eaee",lw=.7)
            ax.set_axisbelow(True)
            ax.set_xlim(0,len(t))
            ax.set_xticks(ticks,t.month.iloc[ticks-1],fontsize=8)
            for key,color in zip(series[j],colors[j]):
                y = np.r_[1 if j < 2 else 0, c[key].values]
                if j == 3:
                    ax.fill_between(x,y,0,color=color,alpha=.16)
                    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=1))
                ax.plot(x,y,color=color,lw=1.65,label={"cum_ic":"IC","cum_rank_ic":"RankIC"}.get(key,key))
            if j in (0,2):
                ax.legend(frameon=False,ncol=len(series[j]),fontsize=8,loc="upper left" if direction != -1 or j==0 else "lower left")
            if boundary is not None and 0 < boundary < len(t):
                ax.axvline(boundary,color="#77899a",lw=1,ls="--")
        fig.savefig(path,dpi=150,facecolor="white")
        plt.close(fig)
